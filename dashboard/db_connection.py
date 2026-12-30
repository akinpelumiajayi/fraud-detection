
import os

import pandas as pd
from sqlalchemy import create_engine, text


DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql+psycopg2://fraud_user:fraud_dev_password@localhost:5432/fraud_detection",
)

engine = create_engine(
    DATABASE_URL,
    pool_pre_ping=True,
)


def test_database_connection():
    """Check whether PostgreSQL is reachable."""
    with engine.connect() as connection:
        return connection.execute(text("SELECT 1")).scalar() == 1


def get_prediction_records():
    """Retrieve prediction records for the dashboard."""
    query = """
        SELECT
            id,
            transaction_id,
            model_name,
            model_version,
            fraud_probability,
            decision_threshold,
            prediction,
            prediction_label,
            created_at
        FROM prediction_events
        ORDER BY created_at DESC
    """

    with engine.connect() as connection:
        return pd.read_sql(text(query), connection)
