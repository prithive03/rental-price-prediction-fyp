"""
Prediction endpoint.

Given basic property details plus a known `location`, this looks up the
location's area-level constants (coordinates, distances, region) from the
properties table, builds the exact feature vector the XGBoost model was
trained on, scales it, predicts the monthly rent, logs the request to the
predictions table, and returns the result.
"""

import json
import uuid
from datetime import datetime
from pathlib import Path
from typing import Optional

import joblib
import pandas as pd
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import text
from sqlalchemy.orm import Session

from ..database import get_db

router = APIRouter()

# --- Load the trained model artifacts once, at import time (not per-request) ---
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
model = joblib.load(MODELS_DIR / "xgboost_rental_model.pkl")
scaler = joblib.load(MODELS_DIR / "scaler.pkl")
feature_columns = joblib.load(MODELS_DIR / "feature_columns.pkl")

# The exact categories seen during training, used to validate user input and
# to build one-hot columns the same way pandas get_dummies(drop_first=True) did.
KNOWN_PROPERTY_TYPES = [
    "Apartment", "Condominium", "Duplex", "Flat", "Others",
    "Service Residence", "Soho", "Studio", "Townhouse Condo",
]
KNOWN_FURNISHED = ["Fully Furnished", "Not Furnished", "Partially Furnished"]

# Columns that were scaled during training (in the order the scaler expects them)
NUMERIC_COLUMNS = list(scaler.feature_names_in_)


class PredictionRequest(BaseModel):
    location: str
    property_type: str
    rooms: int
    bathroom: int
    parking: int
    size_sqft: float
    furnished: str
    completion_year: Optional[int] = Field(default=2015)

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


def build_feature_row(request: PredictionRequest, location_info: dict) -> pd.DataFrame:
    """Assemble a single-row DataFrame matching feature_columns.pkl exactly."""

    # Raw numeric values, keyed by the column names the scaler was fit on
    raw_numeric = {
        "completion_year": request.completion_year,
        "rooms": request.rooms,
        "parking": request.parking,
        "bathroom": request.bathroom,
        "size": request.size_sqft,
        "latitude": location_info["latitude"],
        "longitude": location_info["longitude"],
        "dist_to_mall_km": location_info["dist_to_mall_km"],
        "dist_to_transit_km": location_info["dist_to_transit_km"],
        "dist_to_school_km": location_info["dist_to_school_km"],
        "dist_to_hospital_km": location_info["dist_to_hospital_km"],
    }

    # Scale the numeric columns using the exact column order the scaler expects
    numeric_df = pd.DataFrame([[raw_numeric[col] for col in NUMERIC_COLUMNS]], columns=NUMERIC_COLUMNS)
    scaled_values = scaler.transform(numeric_df)[0]
    scaled_numeric = dict(zip(NUMERIC_COLUMNS, scaled_values))

    # Assemble the final row in the exact order/names of feature_columns.pkl.
    # One-hot columns follow pandas get_dummies(drop_first=True): the user's
    # chosen category gets a 1 in its own dummy column (if it has one), every
    # other dummy column for that same feature gets a 0, and the dropped
    # baseline category (e.g. "Apartment", "Fully Furnished", "Kuala Lumpur")
    # naturally ends up as all-zeros.
    row = {}
    for col in feature_columns:
        if col in scaled_numeric:
            row[col] = scaled_numeric[col]
        elif col == f"property_type_{request.property_type}":
            row[col] = 1
        elif col.startswith("property_type_"):
            row[col] = 0
        elif col == f"furnished_{request.furnished}":
            row[col] = 1
        elif col.startswith("furnished_"):
            row[col] = 0
        elif col == f"region_{location_info['region']}":
            row[col] = 1
        elif col.startswith("region_"):
            row[col] = 0
        else:
            raise HTTPException(status_code=500, detail=f"Unrecognized feature column: {col}")

    return pd.DataFrame([row], columns=feature_columns)


@router.post("/predict")
def predict_rent(request: PredictionRequest, db: Session = Depends(get_db)):
    # Look up the location's area-level constants. ST_X/ST_Y match how
    # load_to_mysql.py wrote the POINT: POINT(latitude longitude).
    result = db.execute(
        text(
            """
            SELECT
                ST_X(coordinates) AS latitude,
                ST_Y(coordinates) AS longitude,
                dist_to_mall_km,
                dist_to_transit_km,
                dist_to_school_km,
                dist_to_hospital_km,
                region
            FROM properties
            WHERE location = :location
            LIMIT 1
            """
        ),
        {"location": request.location},
    ).mappings().first()

    if result is None:
        raise HTTPException(
            status_code=404,
            detail=f"'{request.location}' is not a recognized location. "
                    "Use GET /locations for the list of valid values.",
        )

    location_info = dict(result)

    # Build the feature vector and run the prediction
    feature_row = build_feature_row(request, location_info)
    predicted_rent = float(model.predict(feature_row)[0])

    # Log this prediction request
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
        "location": request.location,
        "predicted_rent": round(predicted_rent, 2),
        "region": location_info["region"],
        "supporting_details": {
            "latitude": location_info["latitude"],
            "longitude": location_info["longitude"],
            "dist_to_mall_km": location_info["dist_to_mall_km"],
            "dist_to_transit_km": location_info["dist_to_transit_km"],
            "dist_to_school_km": location_info["dist_to_school_km"],
            "dist_to_hospital_km": location_info["dist_to_hospital_km"],
        },
        "session_id": session_id,
    }
