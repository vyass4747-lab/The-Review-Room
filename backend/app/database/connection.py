import os

from pathlib import Path

from dotenv import load_dotenv

from sqlalchemy import (
    URL,
    create_engine,
)

from sqlalchemy.orm import (
    DeclarativeBase,
    sessionmaker,
)


# Load backend/.env

load_dotenv(
    Path(__file__).resolve().parents[3] / ".env"
)


# Create PostgreSQL connection URL

DATABASE_URL = URL.create(
    drivername="postgresql+psycopg",
    username=os.getenv("DB_USER", "postgres"),
    password=os.getenv("DB_PASSWORD"),
    host=os.getenv("DB_HOST", "localhost"),
    port=int(os.getenv("DB_PORT", "5432")),
    database=os.getenv("DB_NAME", "review_room"),
)


# Database engine

engine = create_engine(
    DATABASE_URL,
    pool_pre_ping=True,
)


# Database session

SessionLocal = sessionmaker(
    bind=engine,
    expire_on_commit=False,
)


# Base class for all models

class Base(DeclarativeBase):
    pass


# Create database tables

def init_db():

    from app.database import models

    Base.metadata.create_all(
        bind=engine
    )

    print("Database tables initialized")