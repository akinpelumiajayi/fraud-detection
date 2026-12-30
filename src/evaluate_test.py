
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.config import FEATURE_COLUMNS, MODEL_DIR, PROCESSED_DATA_PATH


# --------------------------------------------------
# Configuration
# --------------------------------------------------

MODEL_NAME = "XGBoost"

# Freeze this threshold from validation evaluation.
# Do not tune it using the final test dataset.
THRESHOLD = 0.48189353942871094

MODEL_PATH = MODEL_DIR / "xgboost.joblib"

X_TEST_PATH = PROCESSED_DATA_PATH / "X_test_raw.npy"
Y_TEST_PATH = PROCESSED_DATA_PATH / "y_test.npy"

OUTPUT_DIR = MODEL_DIR / "evaluation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# Utility: SHA-256 checksum
# --------------------------------------------------

def calculate_sha256(file_path: Path) -> str:
    """
    Calculate the SHA-256 checksum of a model artifact.

    This checksum helps verify that the model evaluated
    on the test dataset is the same model later registered.
    """
    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


# --------------------------------------------------
# Main test evaluation
# --------------------------------------------------

def main():

    print("=" * 60)
    print("FINAL TEST DATASET EVALUATION")
    print("=" * 60)

    # ----------------------------------------------
    # 1. Check required files
    # ----------------------------------------------

    print("\nChecking required files...")

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    if not X_TEST_PATH.exists():
        raise FileNotFoundError(
            f"Test features not found: {X_TEST_PATH}"
        )

    if not Y_TEST_PATH.exists():
        raise FileNotFoundError(
            f"Test labels not found: {Y_TEST_PATH}"
        )

    print("All required files found.")

    # ----------------------------------------------
    # 2. Load frozen model and calculate checksum
    # ----------------------------------------------

    print("\nLoading frozen XGBoost model...")

    model = joblib.load(MODEL_PATH)

    model_sha256 = calculate_sha256(MODEL_PATH)

    print("Model loaded successfully.")
    print(f"Model SHA-256: {model_sha256}")

    # ----------------------------------------------
    # 3. Load untouched test dataset
    # ----------------------------------------------

    print("\nLoading untouched test dataset...")

    X_test = pd.DataFrame(
        np.load(X_TEST_PATH),
        columns=FEATURE_COLUMNS,
    )

    y_test = np.load(Y_TEST_PATH)

    if len(X_test) != len(y_test):
        raise ValueError(
            "Feature and label row counts do not match."
        )

    if set(np.unique(y_test)) != {0, 1}:
        raise ValueError(
            "Test labels must contain both classes: 0 and 1."
        )

    if not np.isfinite(X_test.to_numpy()).all():
        raise ValueError(
            "Test features contain NaN or infinite values."
        )

    print(f"Test rows: {len(X_test)}")
    print(f"Fraud cases: {int(np.sum(y_test == 1))}")
    print(f"Non-fraud cases: {int(np.sum(y_test == 0))}")
    print(f"Frozen threshold: {THRESHOLD}")

    # ----------------------------------------------
    # 4. Generate predictions
    # ----------------------------------------------

    print("\nGenerating predictions...")

    probabilities = model.predict_proba(X_test)[:, 1]

    predictions = (
        probabilities >= THRESHOLD
    ).astype(int)

    # ----------------------------------------------
    # 5. Calculate evaluation metrics
    # ----------------------------------------------

    print("\nCalculating evaluation metrics...")

    average_precision = average_precision_score(
        y_test,
        probabilities,
    )

    roc_auc = roc_auc_score(
        y_test,
        probabilities,
    )

    precision = precision_score(
        y_test,
        predictions,
        zero_division=0,
    )

    recall = recall_score(
        y_test,
        predictions,
        zero_division=0,
    )

    f1 = f1_score(
        y_test,
        predictions,
        zero_division=0,
    )

    tn, fp, fn, tp = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1],
    ).ravel()

    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0
        else 0.0
    )

    # ----------------------------------------------
    # 6. Build results dictionary
    # ----------------------------------------------

    results = {
        "model": MODEL_NAME,

        # Model integrity
        "model_sha256": model_sha256,

        # Evaluation configuration
        "threshold": THRESHOLD,

        # Dataset information
        "test_rows": int(len(y_test)),
        "fraud_cases": int(np.sum(y_test == 1)),

        # Ranking metrics
        "average_precision_pr_auc": float(
            average_precision
        ),
        "roc_auc": float(roc_auc),

        # Classification metrics
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "specificity": float(specificity),

        # Confusion matrix
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),

        # Evaluation timestamp
        "evaluated_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
    }

    # ----------------------------------------------
    # 7. Save final test results
    # ----------------------------------------------

    output_path = (
        OUTPUT_DIR / "final_test_results.json"
    )

    with open(
        output_path,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            results,
            file,
            indent=4,
        )

    # ----------------------------------------------
    # 8. Display results
    # ----------------------------------------------

    print("\n" + "=" * 60)
    print("FINAL TEST RESULTS")
    print("=" * 60)

    for key, value in results.items():
        print(f"{key}: {value}")

    print("\n" + "=" * 60)
    print("TEST EVALUATION COMPLETED SUCCESSFULLY")
    print("=" * 60)

    print(f"\nResults saved to: {output_path}")


# --------------------------------------------------
# Script entry point
# --------------------------------------------------

if __name__ == "__main__":
    main()
