"""
Database setup for the Rental Price Prediction API.

This module configures the SQLAlchemy engine/session used to talk to the
existing `rental_prediction_db` MySQL database (tables: properties, predictions).
"""

import os
from dotenv import load_dotenv
from sqlalchemy import create_engine
from sqlalchemy.orm import declarative_base, sessionmaker

# Load variables from the .env file at the project root (e.g. MYSQL_PASSWORD)
load_dotenv()

# --- Database connection settings ---
MYSQL_USER = "root"
MYSQL_PASSWORD = os.getenv("MYSQL_PASSWORD")
MYSQL_HOST = "localhost"
MYSQL_PORT = "3306"
MYSQL_DB = "rental_prediction_db"

# Build the SQLAlchemy connection string using the pymysql driver
DATABASE_URL = (
    f"mysql+pymysql://{MYSQL_USER}:{MYSQL_PASSWORD}@{MYSQL_HOST}:{MYSQL_PORT}/{MYSQL_DB}"
)

# The engine manages the actual connection pool to MySQL.
# pool_pre_ping=True: test each pooled connection with a lightweight "SELECT 1"
# immediately before handing it out, and transparently reconnect if MySQL has
# silently closed it - avoids crashing requests with "MySQL server has gone
# away" after the server has been idle. pool_recycle=3600: proactively retire
# and replace any connection older than 1 hour, as extra protection against
# MySQL's own wait_timeout closing long-idle connections from under us.
engine = create_engine(DATABASE_URL, pool_pre_ping=True, pool_recycle=3600)

# Each instance of SessionLocal will be a new database session/conversation
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

# Base class that our SQLAlchemy ORM models will inherit from
Base = declarative_base()


def get_db():
    """
    FastAPI dependency that provides a database session per request
    and guarantees it is closed afterwards, even if an error occurs.
    """
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
