
import pandas as pd
import numpy as np

from src.config import RAW_DATA_PATH, FEATURE_COLUMNS, TARGET_COLUMN


def validate_data(df):

    print("\n========== DATA VALIDATION ==========\n")

    # 1. Check empty dataset
    if df.empty:
        raise ValueError("Dataset is empty!")

    print("PASS: Dataset is not empty")

    # 2. Check required columns
    required_columns = FEATURE_COLUMNS + [TARGET_COLUMN]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    print("PASS: All required columns exist")

    # 3. Check missing values
    missing_values = df[required_columns].isnull().sum().sum()

    print("Missing values:", missing_values)

    if missing_values > 0:
        raise ValueError("Missing values detected!")

    print("PASS: No missing values")

    # 4. Check numeric features
    non_numeric = df[required_columns].select_dtypes(
        exclude=[np.number]
    ).columns.tolist()

    if non_numeric:
        raise ValueError(
            f"Non-numeric columns: {non_numeric}"
        )

    print("PASS: All required columns are numeric")

    # 5. Check infinite values
    numeric_data = df[required_columns].to_numpy()

    if not np.isfinite(numeric_data).all():
        raise ValueError("Infinite values detected!")

    print("PASS: No infinite values")

    # 6. Validate target labels
    unique_labels = set(df[TARGET_COLUMN].unique())

    if unique_labels != {0, 1}:
        raise ValueError(
            f"Unexpected target labels: {unique_labels}"
        )

    print("PASS: Target contains both classes")

    # 7. Check duplicate records
    duplicates = df.duplicated().sum()

    print("Duplicate records:", duplicates)

    # We report duplicates rather than automatically deleting them.
    # Duplicate transactions can be meaningful observations.

    # 8. Display class distribution
    print("\nClass distribution:")

    print(
        df[TARGET_COLUMN]
        .value_counts()
        .sort_index()
    )

    print("\nFraud percentage:")

    print(
        df[TARGET_COLUMN]
        .value_counts(normalize=True)
        .mul(100)
        .round(4)
    )

    print("\n========== VALIDATION COMPLETE ==========")


def main():

    print("Loading dataset...")

    df = pd.read_csv(RAW_DATA_PATH)

    print("Dataset shape:", df.shape)

    validate_data(df)


if __name__ == "__main__":
    main()
