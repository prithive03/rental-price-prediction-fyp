"""
Prediction endpoint (live-geocoding version).

Given a property's exact coordinates (picked via Google Places Autocomplete +
a map on the frontend) plus its attributes, this:
  1. Reverse-geocodes the coordinates to confirm the point falls within the
     Klang Valley (Kuala Lumpur or Selangor) - the only region the model
     was trained on.
  2. Live-queries Google Places Nearby Search (in parallel) for the nearest
     mall, transit station, school, hospital and convenience store, and
     computes straight-line (haversine) distances to each. Mall and hospital
     searches additionally paginate through all result pages to get an
     uncapped count of nearby places (mall_count / hospital_count features).
  3. Builds the exact 44-column feature vector the v4 XGBoost model expects,
     scales the numeric columns, and predicts the monthly rent.
  4. Logs the request to the predictions table and returns the prediction
     (as a point estimate + range) along with the named amenities found.
"""

import json
import os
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
from dotenv import load_dotenv
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, field_validator
from sqlalchemy import text
from sqlalchemy.orm import Session

from ..database import get_db

router = APIRouter()

# --- Load the trained v4 model artifacts once, at import time (not per-request) ---
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
model = joblib.load(MODELS_DIR / "xgboost_rental_model_v4.pkl")
scaler = joblib.load(MODELS_DIR / "scaler_v4.pkl")
feature_columns = joblib.load(MODELS_DIR / "feature_columns_v4.pkl")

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

# Nearby Search place types to query, keyed by the label used in the response
# and mapped to the distance feature column the model expects. "count_feature_col"
# is set only for categories where the v4 model also needs an uncapped count of
# nearby places (mall, hospital); the rest only need the nearest distance.
AMENITY_SPECS = [
    {"key": "mall", "place_type": "shopping_mall", "feature_col": "dist_to_mall_km", "count_feature_col": "mall_count"},
    {"key": "transit", "place_type": "transit_station", "feature_col": "dist_to_transit_km", "count_feature_col": None},
    {"key": "school", "place_type": "school", "feature_col": "dist_to_school_km", "count_feature_col": None},
    {"key": "hospital", "place_type": "hospital", "feature_col": "dist_to_hospital_km", "count_feature_col": "hospital_count"},
    {"key": "convenience", "place_type": "convenience_store", "feature_col": "dist_to_convenience_km", "count_feature_col": None},
]


class PredictionRequest(BaseModel):
    address: str
    latitude: float
    longitude: float
    property_type: str
    rooms: int
    bathroom: int
    parking: int
    size_sqft: float
    furnished: str
    completion_year: Optional[int] = None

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


def find_nearest_amenity(latitude: float, longitude: float, place_type: str, radius: int) -> Optional[dict]:
    """Nearby Search for the closest place of a given type. None if nothing is within `radius`."""
    try:
        results = gmaps.places_nearby(location=(latitude, longitude), radius=radius, type=place_type)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Google Places API error for {place_type}: {e}")

    places = results.get("results", [])
    if not places:
        return None

    # Google returns results sorted by relevance/prominence, not distance -
    # matches the approach used in the original Colab enrichment pipeline.
    nearest = places[0]
    place_location = nearest["geometry"]["location"]
    distance_km = haversine_km(latitude, longitude, place_location["lat"], place_location["lng"])
    return {"name": nearest.get("name", "Unknown"), "distance_km": round(distance_km, 2)}


# Nearby Search returns at most 3 pages (60 results) before it stops issuing
# next_page_token - this is a hard cap enforced by Google, not a guess.
MAX_NEARBY_SEARCH_PAGES = 3


def find_nearest_and_count(latitude: float, longitude: float, place_type: str, radius: int) -> Optional[dict]:
    """
    Like find_nearest_amenity, but also paginates through every result page
    to return an uncapped total count of places of this type within `radius`.
    None if nothing is within `radius`.
    """
    try:
        results = gmaps.places_nearby(location=(latitude, longitude), radius=radius, type=place_type)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Google Places API error for {place_type}: {e}")

    places = results.get("results", [])
    if not places:
        return None

    nearest = places[0]
    place_location = nearest["geometry"]["location"]
    distance_km = haversine_km(latitude, longitude, place_location["lat"], place_location["lng"])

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
        count += len(results.get("results", []))
        next_page_token = results.get("next_page_token")
        pages_fetched += 1

    return {"name": nearest.get("name", "Unknown"), "distance_km": round(distance_km, 2), "count": count}


def _lookup_amenity(spec: dict, latitude: float, longitude: float, radius: int) -> Optional[dict]:
    """Dispatch to the counting lookup for mall/hospital, or the plain nearest-only lookup otherwise."""
    if spec["count_feature_col"]:
        return find_nearest_and_count(latitude, longitude, spec["place_type"], radius)
    return find_nearest_amenity(latitude, longitude, spec["place_type"], radius)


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

    # Raw numeric values, keyed by the column names the scaler was fit on
    raw_numeric = {
        "completion_year": request.completion_year if request.completion_year is not None else DEFAULT_COMPLETION_YEAR,
        "rooms": request.rooms,
        "parking": request.parking,
        "bathroom": request.bathroom,
        "size": request.size_sqft,
        "latitude": request.latitude,
        "longitude": request.longitude,
        "dist_to_mall_km": amenities["mall"]["distance_km"],
        "dist_to_transit_km": amenities["transit"]["distance_km"],
        "dist_to_school_km": amenities["school"]["distance_km"],
        "dist_to_hospital_km": amenities["hospital"]["distance_km"],
        "dist_to_convenience_km": amenities["convenience"]["distance_km"],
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
                "name": amenities[spec["key"]]["name"],
                "distance_km": amenities[spec["key"]]["distance_km"],
                **({"count": amenities[spec["key"]]["count"]} if spec["count_feature_col"] else {}),
            }
            for spec in AMENITY_SPECS
        ],
        "session_id": session_id,
    }
