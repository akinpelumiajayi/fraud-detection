
import pandas as pd
from src.config import RAW_DATA_PATH, TARGET_COLUMN

def main():
    print("Loading credit card dataset...")

    df = pd.read_csv(RAW_DATA_PATH)

    print("\nDataset shape:")
    print(df.shape)

    print("\nFirst five records:")
    print(df.head())

    print("\nColumn names:")
    print(df.columns.tolist())

    print("\nMissing values:")
    print(df.isnull().sum().sum())

    print("\nDuplicate records:")
    print(df.duplicated().sum())

    print("\nFraud distribution:")
    print(df[TARGET_COLUMN].value_counts())

    print("\nFraud percentages:")
    print(
        df[TARGET_COLUMN]
        .value_counts(normalize=True)
        .mul(100)
    )

if __name__ == "__main__":
    main()
