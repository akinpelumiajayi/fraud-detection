import os
from datetime import datetime, timezone

from sqlalchemy import (
    create_engine,
    DateTime,
    Float,
    Integer,
    String,
    text,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker
from sqlalchemy.dialects.postgresql import insert


# Use an environment variable when provided; otherwise use local Docker settings.
DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql+psycopg2://fraud_user:fraud_dev_password@localhost:5432/fraud_detection",
)


# Create the SQLAlchemy engine.
engine = create_engine(
    DATABASE_URL,
    pool_pre_ping=True,
)


# Create database sessions.
SessionLocal = sessionmaker(
    bind=engine,
    autoflush=False,
    autocommit=False,
)


class Base(DeclarativeBase):
    pass


class PredictionEvent(Base):
    """Stores the fraud prediction produced for a transaction."""

    __tablename__ = "prediction_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)

    # Prevents the same demo transaction from being stored twice.
    transaction_id: Mapped[str] = mapped_column(
        String(100),
        unique=True,
        nullable=False,
        index=True,
    )

    model_name: Mapped[str] = mapped_column(String(100), nullable=False)
    model_version: Mapped[str] = mapped_column(String(50), nullable=False)

    fraud_probability: Mapped[float] = mapped_column(Float, nullable=False)
    decision_threshold: Mapped[float] = mapped_column(Float, nullable=False)

    prediction: Mapped[int] = mapped_column(Integer, nullable=False)
    prediction_label: Mapped[str] = mapped_column(String(30), nullable=False)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )


def init_db() -> None:
    """Create tables that do not already exist."""
    Base.metadata.create_all(bind=engine)


def check_connection() -> None:
    """Raise an exception if PostgreSQL cannot be reached."""
    with engine.connect() as connection:
        connection.execute(text("SELECT 1"))


def save_prediction(transaction_id: str, result: dict) -> bool:
    """
    Save a prediction to PostgreSQL.

    Returns:
        True: a new record was inserted.
        False: this transaction was already recorded.

    Raises:
        Exception: if the database write fails.
    """

    statement = (
        insert(PredictionEvent)
        .values(
            transaction_id=transaction_id,
            model_name=result["model_name"],
            model_version=result["model_version"],
            fraud_probability=float(result["fraud_probability"]),
            decision_threshold=float(result["decision_threshold"]),
            prediction=int(result["prediction"]),
            prediction_label=result["prediction_label"],
        )
        .on_conflict_do_nothing(
            index_elements=["transaction_id"]
        )
    )

    with SessionLocal() as session:
        with session.begin():
            database_result = session.execute(statement)

        return database_result.rowcount == 1