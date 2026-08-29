"""
Prediction endpoint (live-geocoding version).

Given a property's exact coordinates (picked via Google Places Autocomplete +
a map on the frontend) plus its attributes, this:
  1. Reverse-geocodes the coordinates to confirm the point falls within the
     Klang Valley (Kuala Lumpur or Selangor) - the only region the model
     was trained on.
  2. Live-queries Google Places Nearby Search (in parallel) for the nearest
     mall, transit station, school, hospital and convenience store, and
     computes straight-line (haversine) distances to each - returning up to
     TOP_N_RESULTS ranked candidates per category for display. Mall and
     hospital searches additionally paginate through all result pages to get
     an uncapped count of nearby places (mall_count / hospital_count features).
  3. Builds the exact 44-column feature vector the v4 XGBoost model expects
     (using only the single nearest result per category, unaffected by the
     top-N display list), scales the numeric columns, and predicts the
     monthly rent.
  4. Logs the request to the predictions table and returns the prediction
     (as a point estimate + range) along with the named amenities found.
"""

import json
import os
import re
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from math import atan2, cos, radians, sin, sqrt
from pathlib import Path
from typing import Optional

import googlemaps
import joblib
import pandas as pd
import shap
from dotenv import load_dotenv
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import text
from sqlalchemy.orm import Session

from ..database import get_db

router = APIRouter()

# --- Load the trained v4 model artifacts once, at import time (not per-request) ---
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
model = joblib.load(MODELS_DIR / "xgboost_rental_model_v4.pkl")
scaler = joblib.load(MODELS_DIR / "scaler_v4.pkl")
feature_columns = joblib.load(MODELS_DIR / "feature_columns_v4.pkl")

# SHAP TreeExplainer for the loaded model, built once at import time (building
# the explainer is the relatively expensive part; computing shap_values() for
# a single request's row afterwards is cheap). Used only to explain individual
# predictions after the fact - see explain_prediction() - never to compute
# predicted_rent itself.
explainer = shap.TreeExplainer(model)

# --- Load the Google Maps client once, at import time ---
load_dotenv()
GOOGLE_MAPS_API_KEY = os.getenv("GOOGLE_MAPS_API_KEY")
if not GOOGLE_MAPS_API_KEY:
    raise RuntimeError("GOOGLE_MAPS_API_KEY is not set in .env")
gmaps = googlemaps.Client(key=GOOGLE_MAPS_API_KEY)

# Test-set RMSE for the v4 model. Used to turn the point prediction into a
# range. Update this if the model is retrained and RMSE changes.
MODEL_RMSE = 215.23

# Nearby Search radii, matching the Colab enrichment pipeline: try 5km first,
# and for the handful of locations with nothing nearby, retry at 20km.
DEFAULT_SEARCH_RADIUS_M = 5000
WIDE_SEARCH_RADIUS_M = 20000

# Used to fill in completion_year when the caller doesn't provide one.
DEFAULT_COMPLETION_YEAR = 2015

# The training data's actual completion_year minimum (ml_pipeline/data/
# final_enriched_rental_data.csv) - not a guessed round number.
COMPLETION_YEAR_MIN = 1977

# Realistic bounds for property attributes, rejecting nonsense input
# server-side even if the frontend is bypassed (defense-in-depth, same
# pattern as completion_year). size_sqft is buffered slightly beyond the
# training data's actual cleaned range (320-1433 sqft) so genuinely real
# properties just outside that exact range aren't blocked. Mirrored in
# frontend/src/components/PredictionForm.jsx.
ROOMS_MIN, ROOMS_MAX = 0, 10
BATHROOM_MIN, BATHROOM_MAX = 1, 10
PARKING_MIN, PARKING_MAX = 0, 10
SIZE_SQFT_MIN, SIZE_SQFT_MAX = 300, 1500

# The exact categories seen during training, used to validate user input and
# to build one-hot columns the same way pandas get_dummies(drop_first=True) did.
# NOTE: "Others" is a valid training category but is deliberately excluded
# here since it carries no useful signal as a user-facing choice.
KNOWN_PROPERTY_TYPES = [
    "Apartment", "Condominium", "Duplex", "Flat",
    "Service Residence", "Soho", "Studio", "Townhouse Condo",
]
KNOWN_FURNISHED = ["Fully Furnished", "Not Furnished", "Partially Furnished"]

# Columns that were scaled during training (in the order the scaler expects them)
NUMERIC_COLUMNS = list(scaler.feature_names_in_)

# Google sometimes tags a place "shopping_mall" even when it's genuinely a
# residential/serviced-apartment building with a retail podium (confirmed via
# a real example: "Alfa Bangsar" carries types ["shopping_mall", "lodging", ...]).
# Candidates carrying any of these types are excluded when picking the
# nearest mall, since they're not a genuine retail destination.
MALL_EXCLUDED_TYPES = {"lodging", "real_estate_agency"}

# Minimum rating/review-count for a "shopping_mall"-tagged place to be trusted
# as the nearest mall. Grounded in real data pulled from two Klang Valley
# locations (60 results each): every confirmed genuine mall had >=36 reviews
# and >=3.7 rating, while every confirmed mis-tagged entry (a single shop, a
# parking bay, an unrelated business) had <=8 reviews and/or a rating <=2.8,
# or no rating data at all. 20 / 3.0 sit cleanly in that observed gap.
MALL_MIN_REVIEWS = 20
MALL_MIN_RATING = 3.0

# Google sometimes tags a place "school" even when it's a church/place of
# worship that merely runs some classes (confirmed via a real example:
# "Central Christian Church of Malaysia (Admin Office)" carries types
# ["church", "school", "place_of_worship", ...]). No rating/review threshold
# is applied to schools: as of April 30 2025, Google Maps globally removed
# ratings/reviews for general-education schools, so genuine schools always
# show rating=None/reviews=None - a review-based filter would exclude every
# real school while leaving this mis-tagged church untouched.
SCHOOL_EXCLUDED_TYPES = {"church", "place_of_worship"}


# Malaysian business-entity markers ("Sdn Bhd" = private limited company,
# "PLT" = limited liability partnership, "Trading"/"Enterprise" = common
# small-business suffixes, "Stokis" = Malay for "distributor/stockist").
# Confirmed on real data: every mis-tagged small business found in this
# investigation carries one of these in its name (e.g. "DA ONE SOLUTION
# PLT", "Harimau Mart Sdn Bhd", "Heng Fook Trading", "Stokis Shom Sahajidah
# Hai-O B48"), while none of the ~20 confirmed genuine malls collected across
# this session (SetiaWalk, Lot 10, Ombak KLCC, Brabantia Bangsar Shopping
# Centre, Sunway 163 Mall, 1 Mont Kiara, Plaza Imbi, Tokyo Street, ...) carry
# any of them. Two review/rating-based signals were tried first and both
# disproven by real data before landing on this one: review count overlaps
# badly (a confirmed fishing-tackle shop had 241 reviews vs. genuine small
# mall Ombak KLCC's 36), and a secondary "store" type only covered 1 of 6
# known false positives.
MALL_BUSINESS_ENTITY_PATTERN = re.compile(
    r"(\bsdn\.?\s*bhd\.?\b|\bplt\b|\btrading\b|\benterprise\b|^stokis\b)", re.IGNORECASE
)


def _mall_is_deprioritized(place: dict) -> bool:
    """
    True if a "shopping_mall"-tagged place looks like a specific small
    business rather than a genuine mall building, via either of two signals:

    1. Its own PRIMARY (first) type isn't shopping_mall itself - i.e. a
       specific business located inside/near a mall whose own category
       outranks the mall tag (e.g. a shoe store tagged ["shoe_store",
       "shopping_mall", ...]). Verified safe on real data across 7 Klang
       Valley locations: shopping_mall was the primary type for every single
       confirmed genuine mall found, with zero exceptions.
    2. Its name carries a Malaysian business-entity marker (see
       MALL_BUSINESS_ENTITY_PATTERN) - added because most mis-tagged small
       businesses keep shopping_mall as their primary type too, so signal 1
       alone misses most of them.

    Neither signal is complete alone, and even combined some false positives
    remain undetectable from Google's structured data (e.g. a well-reviewed
    fishing tackle shop with no distinguishing type or name convention at
    all versus a genuine small mall) - a known, accepted gap, not an
    oversight. This is deliberately a soft deprioritization, not a hard
    exclude, for exactly that reason.
    """
    types = place.get("types") or []
    name = place.get("name", "")
    primary_type_mismatch = bool(types) and types[0] != "shopping_mall"
    business_entity_name = bool(MALL_BUSINESS_ENTITY_PATTERN.search(name))
    return primary_type_mismatch or business_entity_name


# Matches names starting with "Dr" / "Dr." followed by a space - the naming
# convention observed on every confirmed individual-practitioner listing
# (e.g. "Dr. Adrian Mark Masnammany | Rheumatologist", "Dr Satwant ENT
# SPECIALIST KPMC Puchong", "Dr Cha Kar Huei - General, Laparoscopic,
# Bariatric Surgeon"). Deliberately narrow: broader "[Name] [Specialty]"
# patterns without a "Dr" title (e.g. "George Plastic & Cosmetic Surgery",
# "Andrea Bariatric Surgery") are NOT matched, since a looser regex risks
# false-positiving on legitimate brand names - a known, accepted gap, not an
# oversight (a false positive here is worse than the original bug).
#
# This was originally combined with an "and 'doctor' in types" requirement,
# but that was dropped: two independent confirmed individual practitioners
# ("Dr Satwant ENT SPECIALIST", "Dr Cha Kar Huei - ... Bariatric Surgeon")
# both completely lack the "doctor" type - Google's data doesn't reliably tag
# it even for unambiguous solo practices. The type requirement was also never
# shown to prevent an actual false positive: cross-checked against every
# hospital/clinic name collected across this investigation (61 genuine
# names, including "KPJ Klang Specialist Hospital" and "KLINIK UTAMA TELUK
# PULAI 24 JAM", both of which DO carry "doctor" in their types), not one
# starts with "Dr " - so the name pattern alone was already the thing doing
# all the discriminating work, and requiring "doctor" too only ever cost
# true positives, never bought any real protection.
DOCTOR_NAME_PATTERN = re.compile(r"^dr\.?\s", re.IGNORECASE)


def _hospital_is_deprioritized(place: dict) -> bool:
    """
    True if a "hospital"-tagged place looks like an individual practitioner's
    practice rather than an actual hospital or standalone clinic, based on
    the Dr-prefixed name pattern alone (see DOCTOR_NAME_PATTERN for why type
    is not also required). Primary-type-position is NOT used here at all
    (unlike mall) since it's unreliable for hospital - a confirmed genuine
    medical center ("Beverly Wilshire Medical Centre") had "hair_care" as
    its primary type.
    """
    name = place.get("name", "")
    return bool(DOCTOR_NAME_PATTERN.match(name))


# Nearby Search place types to query, keyed by the label used in the response
# and mapped to the distance feature column the model expects. "count_feature_col"
# is set only for categories where the v4 model also needs an uncapped count of
# nearby places (mall, hospital); the rest only need the nearest distance.
# "excluded_types"/"min_rating"/"min_reviews" hard-exclude mis-tagged
# candidates; "is_deprioritized" soft-ranks a candidate below any non-matching
# one (still used as a fallback if nothing else qualifies - see _ranked_places).
AMENITY_SPECS = [
    {
        "key": "mall", "place_type": "shopping_mall", "feature_col": "dist_to_mall_km",
        "count_feature_col": "mall_count", "excluded_types": MALL_EXCLUDED_TYPES,
        "min_rating": MALL_MIN_RATING, "min_reviews": MALL_MIN_REVIEWS,
        "is_deprioritized": _mall_is_deprioritized,
    },
    {
        "key": "transit", "place_type": "transit_station", "feature_col": "dist_to_transit_km",
        "count_feature_col": None, "excluded_types": None, "min_rating": None, "min_reviews": None,
        "is_deprioritized": None,
    },
    {
        "key": "school", "place_type": "school", "feature_col": "dist_to_school_km",
        "count_feature_col": None, "excluded_types": SCHOOL_EXCLUDED_TYPES, "min_rating": None, "min_reviews": None,
        "is_deprioritized": None,
    },
    {
        "key": "hospital", "place_type": "hospital", "feature_col": "dist_to_hospital_km",
        "count_feature_col": "hospital_count", "excluded_types": None, "min_rating": None, "min_reviews": None,
        "is_deprioritized": _hospital_is_deprioritized,
    },
    {
        "key": "convenience", "place_type": "convenience_store", "feature_col": "dist_to_convenience_km",
        "count_feature_col": None, "excluded_types": None, "min_rating": None, "min_reviews": None,
        "is_deprioritized": None,
    },
]


class PredictionRequest(BaseModel):
    address: str
    latitude: float
    longitude: float
    property_type: str
    rooms: int = Field(ge=ROOMS_MIN, le=ROOMS_MAX)
    bathroom: int = Field(ge=BATHROOM_MIN, le=BATHROOM_MAX)
    parking: int = Field(ge=PARKING_MIN, le=PARKING_MAX)
    size_sqft: float = Field(ge=SIZE_SQFT_MIN, le=SIZE_SQFT_MAX)
    furnished: str
    completion_year: Optional[int] = Field(default=None, ge=COMPLETION_YEAR_MIN)

    # 19 facility flags, each defaulting to False if the caller omits it
    has_security: bool = False
    has_parking: bool = False
    has_playground: bool = False
    has_swimming_pool: bool = False
    has_gymnasium: bool = False
    has_lift: bool = False
    has_minimart: bool = False
    has_barbeque_area: bool = False
    has_jogging_track: bool = False
    has_multipurpose_hall: bool = False
    has_sauna: bool = False
    has_tennis_court: bool = False
    has_squash_court: bool = False
    has_club_house: bool = False
    has_cooking_allowed: bool = False
    has_air_cond: bool = False
    has_near_ktm_lrt: bool = False
    has_washing_machine: bool = False
    has_internet: bool = False

    @field_validator("property_type")
    @classmethod
    def validate_property_type(cls, value: str) -> str:
        if value not in KNOWN_PROPERTY_TYPES:
            raise ValueError(f"property_type must be one of {KNOWN_PROPERTY_TYPES}")
        return value

    @field_validator("furnished")
    @classmethod
    def validate_furnished(cls, value: str) -> str:
        if value not in KNOWN_FURNISHED:
            raise ValueError(f"furnished must be one of {KNOWN_FURNISHED}")
        return value

    @field_validator("completion_year")
    @classmethod
    def validate_completion_year(cls, value: Optional[int]) -> Optional[int]:
        current_year = datetime.now().year
        if value is not None and value > current_year:
            raise ValueError(f"completion_year cannot be later than {current_year}")
        return value


def haversine_km(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    """Straight-line distance in km between two lat/lng points."""
    R = 6371  # Earth radius in km
    dlat = radians(lat2 - lat1)
    dlng = radians(lng2 - lng1)
    a = sin(dlat / 2) ** 2 + cos(radians(lat1)) * cos(radians(lat2)) * sin(dlng / 2) ** 2
    return R * 2 * atan2(sqrt(a), sqrt(1 - a))


def determine_region(latitude: float, longitude: float) -> str:
    """
    Reverse-geocode the coordinates and confirm they fall within Selangor or
    Kuala Lumpur. Raises a 400 error if the point is outside the Klang Valley,
    or if no address could be resolved at all.
    """
    try:
        geocode_results = gmaps.reverse_geocode((latitude, longitude))
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Google Geocoding API error: {e}")

    if not geocode_results:
        raise HTTPException(
            status_code=400,
            detail="Could not resolve an address for the given coordinates.",
        )

    # Scan every result's address_components for the state/federal-territory
    # level entry (administrative_area_level_1).
    for result in geocode_results:
        for component in result.get("address_components", []):
            if "administrative_area_level_1" in component.get("types", []):
                admin_area = component["long_name"]
                if "Kuala Lumpur" in admin_area:
                    return "Kuala Lumpur"
                if "Selangor" in admin_area:
                    return "Selangor"

    raise HTTPException(
        status_code=400,
        detail=(
            "Predictions are currently only supported within the Klang Valley "
            "(Kuala Lumpur and Selangor) region."
        ),
    )


# How many ranked results to keep per category for display. The frontend
# shows all of these so that, if the #1 match is an imperfect sub-location
# (a specific shop inside a mall, an individual doctor's practice), the user
# can see the next couple of more-obviously-correct options alongside it
# rather than the app needing a perfect filter.
TOP_N_RESULTS = 3


def _ranked_places(
    latitude: float,
    longitude: float,
    places: list,
    excluded_types: Optional[set] = None,
    min_rating: Optional[float] = None,
    min_reviews: Optional[int] = None,
    is_deprioritized=None,
    limit: int = TOP_N_RESULTS,
) -> list:
    """
    Google's Nearby Search results are sorted by relevance/prominence, NOT
    distance - so the true nearest places can only be found by computing the
    haversine distance to every candidate. Never trust results[0..n] order as
    "nearest". Returns up to `limit` (place, distance_km) tuples, closest/best
    first; empty list if every candidate was filtered out.

    excluded_types skips candidates that are mis-tagged for this category
    (e.g. a "shopping_mall"-tagged place that's actually a "lodging" building).
    min_rating/min_reviews skip candidates with too little rating data to be
    trusted as a genuine destination (a place with no rating, or a rating/
    review count below the threshold, is treated as unreliable regardless of
    what type Google tagged it with).

    is_deprioritized(place) -> bool marks candidates that should rank BELOW
    every non-matching candidate (e.g. an individual doctor's practice ranking
    below an actual hospital) without being excluded outright: they still fill
    remaining slots if fewer than `limit` non-deprioritized candidates exist.
    """

    def eligible(place: dict) -> bool:
        if excluded_types and excluded_types.intersection(place.get("types", [])):
            return False
        if min_rating is not None or min_reviews is not None:
            rating = place.get("rating")
            reviews = place.get("user_ratings_total")
            if rating is None or reviews is None:
                return False
            if min_rating is not None and rating < min_rating:
                return False
            if min_reviews is not None and reviews < min_reviews:
                return False
        return True

    scored = []
    for place in places:
        if not eligible(place):
            continue
        place_location = place["geometry"]["location"]
        distance_km = haversine_km(latitude, longitude, place_location["lat"], place_location["lng"])
        deprioritized = bool(is_deprioritized and is_deprioritized(place))
        scored.append((deprioritized, distance_km, place))

    # Sort by (deprioritized, distance): non-deprioritized candidates always
    # rank before deprioritized ones, distance breaks ties within each tier.
    scored.sort(key=lambda item: (item[0], item[1]))

    return [(place, distance_km) for _, distance_km, place in scored[:limit]]


def find_nearest_amenity(
    latitude: float,
    longitude: float,
    place_type: str,
    radius: int,
    excluded_types: Optional[set] = None,
    min_rating: Optional[float] = None,
    min_reviews: Optional[int] = None,
    is_deprioritized=None,
) -> Optional[dict]:
    """Nearby Search for the closest places of a given type. None if nothing is within `radius`."""
    try:
        results = gmaps.places_nearby(location=(latitude, longitude), radius=radius, type=place_type)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Google Places API error for {place_type}: {e}")

    places = results.get("results", [])
    if not places:
        return None

    ranked = _ranked_places(latitude, longitude, places, excluded_types, min_rating, min_reviews, is_deprioritized)
    if not ranked:
        # Every candidate was filtered out by excluded_types - treat the same
        # as "nothing found" so the caller retries at the wider radius.
        return None
    return {
        "results": [
            {"name": place.get("name", "Unknown"), "distance_km": round(distance_km, 2)}
            for place, distance_km in ranked
        ]
    }


# Nearby Search returns at most 3 pages (60 results) before it stops issuing
# next_page_token - this is a hard cap enforced by Google, not a guess.
MAX_NEARBY_SEARCH_PAGES = 3


def find_nearest_and_count(
    latitude: float,
    longitude: float,
    place_type: str,
    radius: int,
    excluded_types: Optional[set] = None,
    min_rating: Optional[float] = None,
    min_reviews: Optional[int] = None,
    is_deprioritized=None,
) -> Optional[dict]:
    """
    Like find_nearest_amenity, but also paginates through every result page
    to return an uncapped total count of places of this type within `radius`.
    None if nothing is within `radius` (or nothing survives the filters).
    Note: `count` always reflects every raw result Google returned, regardless
    of excluded_types/min_rating/min_reviews/is_deprioritized - only the
    ranked "results" list is affected by those.

    Every page is fetched first, then results are ranked once from the full
    combined set (rather than merging a running best page-by-page) so that
    is_deprioritized's preference for non-deprioritized candidates - and the
    top-N selection itself - is applied globally across all pages, not just
    within whichever page happens to be checked first.
    """
    try:
        results = gmaps.places_nearby(location=(latitude, longitude), radius=radius, type=place_type)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Google Places API error for {place_type}: {e}")

    places = results.get("results", [])
    if not places:
        return None

    all_places = list(places)
    count = len(places)
    next_page_token = results.get("next_page_token")
    pages_fetched = 1
    while next_page_token and pages_fetched < MAX_NEARBY_SEARCH_PAGES:
        # Google requires a short delay before a page token becomes valid;
        # requesting it too soon returns an INVALID_REQUEST with no results.
        time.sleep(2)
        try:
            results = gmaps.places_nearby(page_token=next_page_token)
        except Exception as e:
            raise HTTPException(status_code=502, detail=f"Google Places API error for {place_type}: {e}")
        page_places = results.get("results", [])
        count += len(page_places)
        all_places.extend(page_places)
        next_page_token = results.get("next_page_token")
        pages_fetched += 1

    ranked = _ranked_places(latitude, longitude, all_places, excluded_types, min_rating, min_reviews, is_deprioritized)
    if not ranked:
        # Every candidate across every fetched page was filtered out -
        # treat the same as "nothing found".
        return None

    return {
        "results": [
            {"name": place.get("name", "Unknown"), "distance_km": round(distance_km, 2)}
            for place, distance_km in ranked
        ],
        "count": count,
    }


def _lookup_amenity(spec: dict, latitude: float, longitude: float, radius: int) -> Optional[dict]:
    """Dispatch to the counting lookup for mall/hospital, or the plain nearest-only lookup otherwise."""
    excluded_types = spec.get("excluded_types")
    min_rating = spec.get("min_rating")
    min_reviews = spec.get("min_reviews")
    is_deprioritized = spec.get("is_deprioritized")
    if spec["count_feature_col"]:
        return find_nearest_and_count(
            latitude, longitude, spec["place_type"], radius, excluded_types, min_rating, min_reviews, is_deprioritized
        )
    return find_nearest_amenity(
        latitude, longitude, spec["place_type"], radius, excluded_types, min_rating, min_reviews, is_deprioritized
    )


def get_amenities(latitude: float, longitude: float) -> dict:
    """
    Find the nearest mall, transit station, school, hospital and convenience
    store, all queried in parallel (mall/hospital also collect an uncapped
    count via pagination). Any category with nothing within
    DEFAULT_SEARCH_RADIUS_M is retried (also in parallel) at the wider
    WIDE_SEARCH_RADIUS_M.
    """
    with ThreadPoolExecutor(max_workers=len(AMENITY_SPECS)) as executor:
        futures = {
            executor.submit(_lookup_amenity, spec, latitude, longitude, DEFAULT_SEARCH_RADIUS_M): spec
            for spec in AMENITY_SPECS
        }
        found = {}
        missing = []
        for future, spec in futures.items():
            outcome = future.result()
            if outcome is None:
                missing.append(spec)
            else:
                found[spec["key"]] = outcome

    if missing:
        with ThreadPoolExecutor(max_workers=len(missing)) as executor:
            futures = {
                executor.submit(_lookup_amenity, spec, latitude, longitude, WIDE_SEARCH_RADIUS_M): spec
                for spec in missing
            }
            for future, spec in futures.items():
                outcome = future.result()
                if outcome is None:
                    raise HTTPException(
                        status_code=502,
                        detail=(
                            f"Could not find a {spec['place_type'].replace('_', ' ')} "
                            f"within {WIDE_SEARCH_RADIUS_M // 1000}km of this location."
                        ),
                    )
                found[spec["key"]] = outcome

    return found


def build_feature_row(request: PredictionRequest, region: str, amenities: dict) -> pd.DataFrame:
    """Assemble a single-row DataFrame matching feature_columns_v4.pkl exactly."""

    # The model only ever used the single nearest distance per category, even
    # now that "results" holds up to TOP_N_RESULTS for display - results[0]
    # is always that nearest one (see _ranked_places' sort order), so the
    # feature vector / prediction itself is unaffected by the display change.
    raw_numeric = {
        "completion_year": request.completion_year if request.completion_year is not None else DEFAULT_COMPLETION_YEAR,
        "rooms": request.rooms,
        "parking": request.parking,
        "bathroom": request.bathroom,
        "size": request.size_sqft,
        "latitude": request.latitude,
        "longitude": request.longitude,
        "dist_to_mall_km": amenities["mall"]["results"][0]["distance_km"],
        "dist_to_transit_km": amenities["transit"]["results"][0]["distance_km"],
        "dist_to_school_km": amenities["school"]["results"][0]["distance_km"],
        "dist_to_hospital_km": amenities["hospital"]["results"][0]["distance_km"],
        "dist_to_convenience_km": amenities["convenience"]["results"][0]["distance_km"],
        "mall_count": amenities["mall"]["count"],
        "hospital_count": amenities["hospital"]["count"],
    }

    # Scale the numeric columns using the exact column order the scaler expects
    numeric_df = pd.DataFrame([[raw_numeric[col] for col in NUMERIC_COLUMNS]], columns=NUMERIC_COLUMNS)
    scaled_values = scaler.transform(numeric_df)[0]
    scaled_numeric = dict(zip(NUMERIC_COLUMNS, scaled_values))

    # Raw binary facility flags, keyed by their feature_columns_v4 names.
    # "has_air-cond" uses a hyphen in the trained feature set, which isn't a
    # valid Python identifier, hence the has_air_cond -> has_air-cond mapping.
    facility_values = {
        "has_security": request.has_security,
        "has_parking": request.has_parking,
        "has_playground": request.has_playground,
        "has_swimming_pool": request.has_swimming_pool,
        "has_gymnasium": request.has_gymnasium,
        "has_lift": request.has_lift,
        "has_minimart": request.has_minimart,
        "has_barbeque_area": request.has_barbeque_area,
        "has_jogging_track": request.has_jogging_track,
        "has_multipurpose_hall": request.has_multipurpose_hall,
        "has_sauna": request.has_sauna,
        "has_tennis_court": request.has_tennis_court,
        "has_squash_court": request.has_squash_court,
        "has_club_house": request.has_club_house,
        "has_cooking_allowed": request.has_cooking_allowed,
        "has_air-cond": request.has_air_cond,
        "has_near_ktm_lrt": request.has_near_ktm_lrt,
        "has_washing_machine": request.has_washing_machine,
        "has_internet": request.has_internet,
    }

    # Assemble the final row in the exact order/names of feature_columns_v4.pkl.
    # One-hot columns follow pandas get_dummies(drop_first=True): the user's
    # chosen category gets a 1 in its own dummy column (if it has one), every
    # other dummy column for that same feature gets a 0, and the dropped
    # baseline category (Apartment / Fully Furnished / Kuala Lumpur) naturally
    # ends up as all-zeros.
    row = {}
    for col in feature_columns:
        if col in scaled_numeric:
            row[col] = scaled_numeric[col]
        elif col in facility_values:
            row[col] = int(facility_values[col])
        elif col == f"property_type_{request.property_type}":
            row[col] = 1
        elif col.startswith("property_type_"):
            row[col] = 0
        elif col == f"furnished_{request.furnished}":
            row[col] = 1
        elif col.startswith("furnished_"):
            row[col] = 0
        elif col == f"region_{region}":
            row[col] = 1
        elif col.startswith("region_"):
            row[col] = 0
        else:
            raise HTTPException(status_code=500, detail=f"Unrecognized feature column: {col}")

    return pd.DataFrame([row], columns=feature_columns)


# Human-readable labels for every column in feature_columns_v4.pkl, used only
# to translate raw SHAP output into something a non-technical user can read
# in the "explanation" field. Purely a display mapping - has no effect on the
# feature vector or the prediction itself.
FEATURE_LABELS = {
    "completion_year": "Completion year",
    "rooms": "Number of bedrooms",
    "parking": "Number of parking spaces",
    "bathroom": "Number of bathrooms",
    "size": "Property size (sqft)",
    "latitude": "Latitude (location)",
    "longitude": "Longitude (location)",
    "has_security": "Security",
    "has_parking": "Parking facility",
    "has_playground": "Playground",
    "has_swimming_pool": "Swimming pool",
    "has_gymnasium": "Gymnasium",
    "has_lift": "Lift",
    "has_minimart": "Minimart",
    "has_barbeque_area": "Barbeque area",
    "has_jogging_track": "Jogging track",
    "has_multipurpose_hall": "Multipurpose hall",
    "has_sauna": "Sauna",
    "has_tennis_court": "Tennis court",
    "has_squash_court": "Squash court",
    "has_club_house": "Club house",
    "has_cooking_allowed": "Cooking allowed",
    "has_air-cond": "Air conditioning",
    "has_near_ktm_lrt": "Near KTM/LRT station",
    "has_washing_machine": "Washing machine",
    "has_internet": "Internet access",
    "dist_to_transit_km": "Distance to nearest transit station",
    "dist_to_school_km": "Distance to nearest school",
    "dist_to_convenience_km": "Distance to nearest convenience store",
    "dist_to_mall_km": "Distance to nearest mall",
    "mall_count": "Number of malls nearby",
    "dist_to_hospital_km": "Distance to nearest hospital",
    "hospital_count": "Number of hospitals/clinics nearby",
    "property_type_Condominium": "Property type: Condominium",
    "property_type_Duplex": "Property type: Duplex",
    "property_type_Flat": "Property type: Flat",
    "property_type_Others": "Property type: Others",
    "property_type_Service Residence": "Property type: Service Residence",
    "property_type_Soho": "Property type: Soho",
    "property_type_Studio": "Property type: Studio",
    "property_type_Townhouse Condo": "Property type: Townhouse Condo",
    "furnished_Not Furnished": "Furnishing status: Not Furnished",
    "furnished_Partially Furnished": "Furnishing status: Partially Furnished",
    "region_Selangor": "Region: Selangor",
}

# How many top features (by absolute SHAP value) to return per prediction.
EXPLANATION_TOP_N = 5

# One-hot column groups (property_type_*, furnished_*, region_*): each column
# in a group is only meaningful when it's the ONE category actually selected
# for this request (value == 1). The other columns in the same group are 0 -
# "this wasn't a Studio", "this isn't in Selangor" - and showing their SHAP
# contribution in the explanation reads as if that unselected category were
# relevant to this specific property, which is misleading. See
# explain_prediction() for how this is enforced (including the case where the
# user picked the dropped drop_first=True baseline - Apartment / Fully
# Furnished / Kuala Lumpur - which has no column at all, so every column in
# that group is 0 and the entire group is excluded).
ONE_HOT_PREFIXES = ("property_type_", "furnished_", "region_")


def explain_prediction(feature_row: pd.DataFrame) -> dict:
    """
    Computes SHAP values for this specific request's feature vector (the same
    one already used for the prediction) and returns:
      - base_value: the model's average/baseline prediction (explainer.
        expected_value), the reference point every SHAP value is relative to.
      - top_features: the top EXPLANATION_TOP_N most influential features by
        absolute SHAP value (after excluding non-selected one-hot categories,
        see ONE_HOT_PREFIXES), each with a human-readable label, the signed
        SHAP value (rounded to 2dp), and whether it pushed the predicted rent
        up or down.
    """
    shap_values = explainer.shap_values(feature_row)[0]
    row_values = feature_row.iloc[0]

    contributions = []
    for col, value in zip(feature_columns, shap_values):
        if col.startswith(ONE_HOT_PREFIXES) and row_values[col] != 1:
            continue
        contributions.append({"column": col, "shap_value": float(value)})

    contributions.sort(key=lambda item: abs(item["shap_value"]), reverse=True)

    return {
        "base_value": round(float(explainer.expected_value), 2),
        "top_features": [
            {
                "feature": FEATURE_LABELS.get(item["column"], item["column"]),
                "shap_value": round(item["shap_value"], 2),
                "effect": "increased" if item["shap_value"] > 0 else "decreased",
            }
            for item in contributions[:EXPLANATION_TOP_N]
        ],
    }


@router.post("/predict")
def predict_rent(request: PredictionRequest, db: Session = Depends(get_db)):
    # 1. Confirm the point is within the supported region
    region = determine_region(request.latitude, request.longitude)

    # 2. Live-fetch the nearest amenities (parallel Nearby Search calls)
    amenities = get_amenities(request.latitude, request.longitude)

    # 3. Build the feature vector and run the prediction
    feature_row = build_feature_row(request, region, amenities)
    predicted_rent = float(model.predict(feature_row)[0])
    predicted_rent_low = predicted_rent - MODEL_RMSE
    predicted_rent_high = predicted_rent + MODEL_RMSE

    # 3b. Explain this specific prediction via SHAP - purely additive, run
    # after the prediction above and computed from that same feature_row, so
    # it can never influence predicted_rent/predicted_rent_low/predicted_rent_high.
    explanation = explain_prediction(feature_row)

    # 4. Log this prediction request
    session_id = str(uuid.uuid4())
    db.execute(
        text(
            """
            INSERT INTO predictions (property_id, input_features, predicted_rent, created_at, session_id)
            VALUES (NULL, :input_features, :predicted_rent, :created_at, :session_id)
            """
        ),
        {
            "input_features": json.dumps(request.model_dump()),
            "predicted_rent": predicted_rent,
            "created_at": datetime.now(),
            "session_id": session_id,
        },
    )
    db.commit()

    return {
        "predicted_rent": round(predicted_rent, 2),
        "predicted_rent_low": round(predicted_rent_low, 2),
        "predicted_rent_high": round(predicted_rent_high, 2),
        "region": region,
        "amenities": [
            {
                "type": spec["key"],
                "results": amenities[spec["key"]]["results"],
                **({"count": amenities[spec["key"]]["count"]} if spec["count_feature_col"] else {}),
            }
            for spec in AMENITY_SPECS
        ],
        "explanation": explanation,
        "session_id": session_id,
    }
