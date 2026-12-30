
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.config import FEATURE_COLUMNS, MODEL_DIR


MODEL_PATH = MODEL_DIR / "xgboost.joblib"
METADATA_PATH = MODEL_DIR / "xgboost_metadata.json"


def calculate_sha256(file_path: Path) -> str:
    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


class FraudPredictor:
    """Production-oriented interface for single-transaction predictions."""

    def __init__(self):
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

        if not METADATA_PATH.exists():
            raise FileNotFoundError(
                f"Model metadata not found: {METADATA_PATH}"
            )

        with open(METADATA_PATH, "r", encoding="utf-8") as file:
            self.metadata = json.load(file)

        if self.metadata["feature_columns"] != FEATURE_COLUMNS:
            raise ValueError(
                "Feature schema in metadata does not match config.py."
            )

        actual_checksum = calculate_sha256(MODEL_PATH)
        expected_checksum = self.metadata["model_sha256"]

        if actual_checksum != expected_checksum:
            raise ValueError(
                "Model checksum mismatch. The model file may have changed."
            )

        self.model = joblib.load(MODEL_PATH)
        self.threshold = float(
            self.metadata["decision_threshold"]
        )

        print(
            f"Loaded {self.metadata['model_name']} "
            f"version {self.metadata['model_version']}"
        )

    def predict_transaction(self, transaction: dict) -> dict:
        """
        Predict fraud probability for one transaction.

        transaction must contain exactly the configured feature columns.
        """
        if not isinstance(transaction, dict):
            raise TypeError("Transaction must be a dictionary.")

        missing = [
            column for column in FEATURE_COLUMNS
            if column not in transaction
        ]

        extra = [
            column for column in transaction
            if column not in FEATURE_COLUMNS
        ]

        if missing:
            raise ValueError(f"Missing features: {missing}")

        if extra:
            raise ValueError(f"Unexpected features: {extra}")

        try:
            row = {
                column: float(transaction[column])
                for column in FEATURE_COLUMNS
            }
        except (TypeError, ValueError) as error:
            raise ValueError(
                "All transaction features must be numeric."
            ) from error

        values = np.array(list(row.values()), dtype=float)

        if not np.isfinite(values).all():
            raise ValueError(
                "Transaction features cannot contain NaN or infinity."
            )

        input_data = pd.DataFrame(
            [row],
            columns=FEATURE_COLUMNS,
        )

        fraud_probability = float(
            self.model.predict_proba(input_data)[0, 1]
        )

        is_fraud = fraud_probability >= self.threshold

        return {
            "model_name": self.metadata["model_name"],
            "model_version": self.metadata["model_version"],
            "fraud_probability": fraud_probability,
            "decision_threshold": self.threshold,
            "prediction": int(is_fraud),
            "prediction_label": (
                "fraud" if is_fraud else "legitimate"
            ),
        }


if __name__ == "__main__":
    predictor = FraudPredictor()

    # Use a real held-out test transaction to verify the interface.
    test_path = MODEL_DIR.parent / "data" / "processed" / "X_test_raw.npy"

    if not test_path.exists():
        raise FileNotFoundError(f"Test data not found: {test_path}")

    test_rows = np.load(test_path)

    sample_transaction = dict(
        zip(FEATURE_COLUMNS, test_rows[0].tolist())
    )

    result = predictor.predict_transaction(sample_transaction)

    print("\nSample transaction prediction:")
    print(json.dumps(result, indent=4))
