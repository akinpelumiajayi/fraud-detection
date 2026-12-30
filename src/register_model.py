
import hashlib
import json
from datetime import datetime, timezone

import joblib
import sklearn
import xgboost

from src.config import FEATURE_COLUMNS, MODEL_DIR


MODEL_NAME = "xgboost"
MODEL_PATH = MODEL_DIR / "xgboost.joblib"
RESULTS_PATH = MODEL_DIR / "evaluation" / "final_test_results.json"
METADATA_PATH = MODEL_DIR / "xgboost_metadata.json"

# Selected using validation data. Do not tune this using test data.
DECISION_THRESHOLD = 0.48189353942871094


def calculate_sha256(file_path):
    """Calculate a SHA-256 checksum for a model artifact."""
    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model artifact not found: {MODEL_PATH}")

    if not RESULTS_PATH.exists():
        raise FileNotFoundError(
            f"Final test results not found: {RESULTS_PATH}"
        )

    # Confirm the artifact can be loaded.
    joblib.load(MODEL_PATH)

    with open(RESULTS_PATH, "r", encoding="utf-8") as file:
        test_results = json.load(file)
    
    evaluated_model_sha256 = test_results.get("model_sha256")
    registered_model_sha256 = calculate_sha256(MODEL_PATH)

    if not evaluated_model_sha256:
        raise ValueError(
            "Final test results do not contain a model SHA-256 checksum. "
            "Run final test evaluation again before registration."
        )

    if evaluated_model_sha256 != registered_model_sha256:
        raise ValueError(
            "Model checksum mismatch. The model being registered is not "
            "the same model that was evaluated on the final test dataset."
        )

    print("Model checksum verified against final test evaluation.")

    metadata = {
        "model_name": MODEL_NAME,
        "model_version": "1.0.0",
        "model_file": MODEL_PATH.name,
        "model_sha256": calculate_sha256(MODEL_PATH),
        "decision_threshold": DECISION_THRESHOLD,
        "target_column": "Class",
        "feature_columns": FEATURE_COLUMNS,
        "feature_count": len(FEATURE_COLUMNS),
        "evaluation_metrics": test_results,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "scikit_learn_version": sklearn.__version__,
            "xgboost_version": xgboost.__version__,
        },
    }

    with open(METADATA_PATH, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4)

    print("Model registered successfully.")
    print(f"Model: {MODEL_NAME}")
    print(f"Version: {metadata['model_version']}")
    print(f"Features: {metadata['feature_count']}")
    print(f"Threshold: {DECISION_THRESHOLD}")
    print(f"Metadata saved to: {METADATA_PATH}")


if __name__ == "__main__":
    main()
