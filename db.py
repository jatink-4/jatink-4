"""
Postgres integration.

Why a DB at all, when the loader already reads flat files fine?
Two reasons, both paying off in later phases:
  1. It's a more realistic setup for the "real-time inference API"
     phase (10) - sensor readings arriving as rows, predictions
     logged as rows, instead of everything living in in-memory
     DataFrames.
  2. It gives us one place to store model outputs (anomaly scores,
     RUL predictions, drift flags) keyed by unit/cycle/timestamp,
     which is exactly what a monitoring dashboard would query.

Uses SQLAlchemy 2.0 style. Connection config comes from environment
variables (see .env.example) rather than being hardcoded.
"""

import os
from datetime import datetime, timezone

from sqlalchemy import (
    DateTime,
    Float,
    Integer,
    String,
    UniqueConstraint,
    create_engine,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker

from src.config import N_SENSORS, N_SETTINGS  # noqa: F401 (kept for reference)

# ---------------------------------------------------------------------------
# Connection
# ---------------------------------------------------------------------------

DATABASE_URL = os.environ.get(
    "DATABASE_URL", "postgresql+psycopg2://localhost:5432/cmaps_pdm"
)

engine = create_engine(DATABASE_URL, future=True)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)


class Base(DeclarativeBase):
    pass


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------


class SensorReading(Base):
    """
    One row per (subset, split, unit, cycle) - mirrors the raw CMAPSS
    rows, staged into Postgres instead of living only in flat files.

    `rul` is populated for train rows (computed) and for test rows only
    at their final cycle (from the RUL_*.txt ground truth); otherwise
    NULL.
    """

    __tablename__ = "sensor_readings"
    __table_args__ = (
        UniqueConstraint("subset", "split", "unit_number", "time_cycles"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    subset: Mapped[str] = mapped_column(String(8), index=True)  # FD001..FD004
    split: Mapped[str] = mapped_column(String(8), index=True)  # train | test
    unit_number: Mapped[int] = mapped_column(Integer, index=True)
    time_cycles: Mapped[int] = mapped_column(Integer)
    rul: Mapped[float | None] = mapped_column(Float, nullable=True)

    # Explicit columns rather than looping+setattr after the class body:
    # SQLAlchemy's declarative mapper reads class attributes at class
    # *creation* time, so columns added afterwards via setattr are
    # silently ignored - they'd exist as plain object attributes but
    # never become real DB columns. Worth remembering for any future
    # "let's generate columns dynamically" temptation.
    setting_1: Mapped[float | None] = mapped_column(Float, nullable=True)
    setting_2: Mapped[float | None] = mapped_column(Float, nullable=True)
    setting_3: Mapped[float | None] = mapped_column(Float, nullable=True)
    sensor_1: Mapped[float | None] = mapped_column(Float, nullable=True)
    sensor_2: Mapped[float | None] = mapped_column(Float, nullable=True)
    sensor_3: Mapped[float | None] = mapped_column(Float, nullable=True)
    sensor_4: Mapped[float | None] = mapped_column(Float, nullable=True)
    sensor_5: Mapped[float | None] = mapped_column(Float, nullable=True)
    sensor_6: Mapped[float | None] = mapped_column(Float, nullable=True)
    sensor_7: Mapped[float | None] = mapped_column(Float, nullable=True)
    sensor_8: Mapped[float | None] = mapped_column(Float, nullable=True)
    sensor_9: Mapped[float | None] = mapped_column(Float, nullable=True)
    sensor_10: Mapped[float | None] = mapped_column(Float, nullable=True)
    sensor_11: Mapped[float | None] = mapped_column(Float, nullable=True)
    sensor_12: Mapped[float | None] = mapped_column(Float, nullable=True)
    sensor_13: Mapped[float | None] = mapped_column(Float, nullable=True)
    sensor_14: Mapped[float | None] = mapped_column(Float, nullable=True)
    sensor_15: Mapped[float | None] = mapped_column(Float, nullable=True)
    sensor_16: Mapped[float | None] = mapped_column(Float, nullable=True)
    sensor_17: Mapped[float | None] = mapped_column(Float, nullable=True)
    sensor_18: Mapped[float | None] = mapped_column(Float, nullable=True)
    sensor_19: Mapped[float | None] = mapped_column(Float, nullable=True)
    sensor_20: Mapped[float | None] = mapped_column(Float, nullable=True)
    sensor_21: Mapped[float | None] = mapped_column(Float, nullable=True)


class PredictionLog(Base):
    """
    Reserved for Phase 10 (real-time inference API). One row per
    inference call: what the model predicted for a given unit/cycle,
    and when. Defined now so the schema is stable and doesn't need a
    migration later - left unused until Phase 10 wires up the API.
    """

    __tablename__ = "prediction_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    subset: Mapped[str] = mapped_column(String(8), index=True)
    unit_number: Mapped[int] = mapped_column(Integer, index=True)
    time_cycles: Mapped[int] = mapped_column(Integer)
    predicted_rul: Mapped[float | None] = mapped_column(Float, nullable=True)
    anomaly_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    is_anomaly: Mapped[bool | None] = mapped_column(nullable=True)
    model_version: Mapped[str] = mapped_column(String(32))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc)
    )


def init_db() -> None:
    """Create all tables if they don't exist yet."""
    Base.metadata.create_all(engine)


if __name__ == "__main__":
    # python -m src.db
    init_db()
    print(f"Tables created against {DATABASE_URL}")