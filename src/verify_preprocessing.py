
import json
from pathlib import Path

import numpy as np
import joblib

from src.config import PROCESSED_DATA_PATH


def load_artifacts():

    files = [
        "X_train.npy",
        "X_val.npy",
        "X_test.npy",
        "y_train.npy",
        "y_val.npy",
        "y_test.npy",
        "preprocessor.joblib",
        "manifest.json",
    ]

    missing = [
        name for name in files
        if not (PROCESSED_DATA_PATH / name).exists()
    ]

    if missing:
        raise FileNotFoundError(
            f"Missing artifacts: {missing}"
        )

    arrays = {
        name: np.load(
            PROCESSED_DATA_PATH / name,
            allow_pickle=False
        )
        for name in files[:6]
    }

    return arrays


def verify_arrays(arrays):

    splits = ["train", "val", "test"]

    for split in splits:

        X = arrays[f"X_{split}.npy"]
        y = arrays[f"y_{split}.npy"]

        if X.ndim != 2:
            raise ValueError(
                f"{split}: Features must be 2D"
            )

        if y.ndim != 1:
            raise ValueError(
                f"{split}: Labels must be 1D"
            )

        if len(X) != len(y):
            raise ValueError(
                f"{split}: Feature/label mismatch"
            )

        if X.shape[1] != 30:
            raise ValueError(
                f"{split}: Expected 30 features"
            )

        if not np.isfinite(X).all():
            raise ValueError(
                f"{split}: Non-finite features"
            )

        if set(np.unique(y)) != {0, 1}:
            raise ValueError(
                f"{split}: Both classes required"
            )

        print(f"\n{split.upper()} SPLIT")
        print("Features:", X.shape)
        print("Labels:", y.shape)
        print(
            "Fraud percentage:",
            round(float(y.mean() * 100), 4),
            "%"
        )


def main():

    print("Checking preprocessing artifacts...")

    arrays = load_artifacts()

    verify_arrays(arrays)

    manifest_path = (
        PROCESSED_DATA_PATH / "manifest.json"
    )

    with open(
        manifest_path,
        encoding="utf-8"
    ) as file:
        manifest = json.load(file)

    preprocessor = joblib.load(
        PROCESSED_DATA_PATH / "preprocessor.joblib"
    )

    print("\nPreprocessor:", type(preprocessor).__name__)
    print("Manifest random state:", manifest["random_state"])

    print("\nALL ARTIFACT CHECKS PASSED")


if __name__ == "__main__":
    main()
