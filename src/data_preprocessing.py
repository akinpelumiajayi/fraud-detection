
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler

from src.config import (
    RAW_DATA_PATH,
    PROCESSED_DATA_PATH,
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    RANDOM_STATE,
    TRAIN_SIZE,
    VALIDATION_SIZE,
    TEST_SIZE,
)


def load_dataset():
    """Load the original transaction dataset."""

    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {RAW_DATA_PATH}"
        )

    df = pd.read_csv(RAW_DATA_PATH)

    if df.empty:
        raise ValueError("Dataset is empty")

    return df


def validate_dataset(df):
    """Validate schema and values before splitting."""

    required = FEATURE_COLUMNS + [TARGET_COLUMN]

    missing = set(required) - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing columns: {sorted(missing)}"
        )

    if df[required].isnull().any().any():
        raise ValueError("Missing values detected")

    if not df[TARGET_COLUMN].isin([0, 1]).all():
        raise ValueError("Invalid target labels")

    values = df[required].to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise ValueError("Infinite values detected")

    if set(df[TARGET_COLUMN].unique()) != {0, 1}:
        raise ValueError("Both target classes are required")

    print("Dataset validation passed.")


def split_dataset(X, y):
    """Create stratified train, validation and test sets."""

    if not np.isclose(
        TRAIN_SIZE + VALIDATION_SIZE + TEST_SIZE,
        1.0
    ):
        raise ValueError("Split proportions must sum to 1")

    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=1 - TRAIN_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    relative_test_size = (
        TEST_SIZE / (VALIDATION_SIZE + TEST_SIZE)
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=relative_test_size,
        random_state=RANDOM_STATE,
        stratify=y_temp,
    )

    return (
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test,
    )


def build_preprocessor():
    """Scale only the Time and Amount features."""

    return ColumnTransformer(
        transformers=[
            (
                "robust_scaler",
                RobustScaler(),
                ["Time", "Amount"],
            )
        ],
        remainder="passthrough",
        verbose_feature_names_out=False,
    )


def main():

    print("Loading dataset...")

    df = load_dataset()

    print("Original shape:", df.shape)

    validate_dataset(df)

    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].copy()

    (
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test,
    ) = split_dataset(X, y)

    print("\nSplit sizes:")
    print("Training:", len(X_train))
    print("Validation:", len(X_val))
    print("Testing:", len(X_test))


    # Save ORIGINAL, unscaled feature partitions.
    # The training Pipeline will handle scaling.

    PROCESSED_DATA_PATH.mkdir(
        parents=True,
        exist_ok=True
    )

    raw_splits = {
        "train": X_train,
        "val": X_val,
        "test": X_test,
    }

    for name, features in raw_splits.items():

        np.save(
            PROCESSED_DATA_PATH / f"X_{name}_raw.npy",
            features.to_numpy(dtype=np.float64)
        )

    print("Original feature partitions saved.")


    preprocessor = build_preprocessor()

    # Fit exclusively on training data.
    X_train_processed = preprocessor.fit_transform(X_train)

    # Apply the learned transformation to the other partitions.
    X_val_processed = preprocessor.transform(X_val)
    X_test_processed = preprocessor.transform(X_test)

    PROCESSED_DATA_PATH.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save processed feature arrays.
    np.save(
        PROCESSED_DATA_PATH / "X_train.npy",
        X_train_processed
    )

    np.save(
        PROCESSED_DATA_PATH / "X_val.npy",
        X_val_processed
    )

    np.save(
        PROCESSED_DATA_PATH / "X_test.npy",
        X_test_processed
    )

    # Save labels separately.
    for name, labels in [
        ("y_train", y_train),
        ("y_val", y_val),
        ("y_test", y_test),
    ]:
        np.save(
            PROCESSED_DATA_PATH / f"{name}.npy",
            labels.to_numpy()
        )

    # Save fitted preprocessing object.
    joblib.dump(
        preprocessor,
        PROCESSED_DATA_PATH / "preprocessor.joblib"
    )

    # Save a reproducibility manifest.
    manifest = {
        "random_state": RANDOM_STATE,
        "train_size": len(X_train),
        "validation_size": len(X_val),
        "test_size": len(X_test),
        "features": FEATURE_COLUMNS,
        "target": TARGET_COLUMN,
        "preprocessing": "RobustScaler on Time and Amount",
    }

    with open(
        PROCESSED_DATA_PATH / "manifest.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(manifest, file, indent=4)

    print("\nClass distribution:")

    for name, labels in [
        ("Training", y_train),
        ("Validation", y_val),
        ("Testing", y_test),
    ]:
        print(
            name,
            labels.value_counts(normalize=True)
            .mul(100)
            .round(4)
            .to_dict()
        )

    print("\nPreprocessing completed successfully.")


if __name__ == "__main__":
    main()
