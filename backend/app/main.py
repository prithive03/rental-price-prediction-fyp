"""
Entry point for the Rental Price Prediction API.

Run from the project root with:
    uvicorn backend.app.main:app --reload
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .routes import locations, predict

# Create the FastAPI application instance
app = FastAPI(title="Rental Price Prediction API")

# Allow the Vite dev server to call this API from the browser.
# Without this, the browser blocks every fetch() from localhost:5173 with a
# CORS error, even though the server itself is reachable (curl bypasses CORS).
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register route modules so their endpoints become reachable
app.include_router(locations.router)
app.include_router(predict.router)


@app.get("/")
def read_root():
    """Simple health-check endpoint to confirm the API is running."""
    return {"status": "ok", "message": "Rental Price Prediction API is running"}
