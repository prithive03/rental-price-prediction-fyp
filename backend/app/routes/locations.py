"""
Locations endpoint.

Powers a frontend dropdown of real, known locations so users can only ever
pick a location that actually exists in the historical properties data.
"""

from fastapi import APIRouter, Depends
from sqlalchemy import text
from sqlalchemy.orm import Session

from ..database import get_db

router = APIRouter()


@router.get("/locations")
def get_locations(db: Session = Depends(get_db)):
    """Return every distinct location found in the properties table, sorted A-Z."""
    result = db.execute(text("SELECT DISTINCT location FROM properties ORDER BY location ASC"))
    locations = [row[0] for row in result]
    return {"locations": locations}
