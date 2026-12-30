
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from src.config import RAW_DATA_PATH, TARGET_COLUMN

sns.set_theme(style="whitegrid")


def load_data():
    print("Loading dataset...")
    return pd.read_csv(RAW_DATA_PATH)


def class_distribution(df):
    plt.figure(figsize=(8, 5))

    sns.countplot(
        data=df,
        x=TARGET_COLUMN
    )

    plt.title("Fraud vs Legitimate Transactions")
    plt.xlabel("Class (0 = Legitimate, 1 = Fraud)")
    plt.ylabel("Number of Transactions")

    plt.tight_layout()
    plt.savefig("data/processed/class_distribution.png")
    plt.close()


def amount_distribution(df):
    plt.figure(figsize=(10, 5))

    sns.histplot(
        data=df,
        x="Amount",
        hue=TARGET_COLUMN,
        bins=50,
        element="step",
        stat="density",
        common_norm=False
    )

    plt.title("Transaction Amount Distribution")
    plt.xlabel("Transaction Amount")

    plt.tight_layout()
    plt.savefig("data/processed/amount_distribution.png")
    plt.close()


def time_distribution(df):
    plt.figure(figsize=(10, 5))

    sns.histplot(
        data=df,
        x="Time",
        hue=TARGET_COLUMN,
        bins=48,
        element="step",
        stat="density",
        common_norm=False
    )

    plt.title("Transaction Time Distribution")
    plt.xlabel("Seconds Since First Transaction")

    plt.tight_layout()
    plt.savefig("data/processed/time_distribution.png")
    plt.close()


def correlation_heatmap(df):
    plt.figure(figsize=(16, 12))

    correlation = df.corr(numeric_only=True)

    sns.heatmap(
        correlation,
        cmap="coolwarm",
        center=0,
        linewidths=0.2
    )

    plt.title("Feature Correlation Heatmap")

    plt.tight_layout()
    plt.savefig("data/processed/correlation_heatmap.png")
    plt.close()


def statistical_summary(df):
    print("\nDataset information:")
    print(df.info())

    print("\nStatistical summary:")
    print(df.describe().T)

    print("\nFraud statistics:")
    print(
        df.groupby(TARGET_COLUMN)["Amount"]
        .agg(["count", "mean", "median", "max"])
    )


def main():

    df = load_data()

    print("Dataset shape:", df.shape)

    statistical_summary(df)

    class_distribution(df)
    amount_distribution(df)
    time_distribution(df)
    correlation_heatmap(df)

    print("\nEDA completed successfully.")

    print("Charts saved in data/processed/")


if __name__ == "__main__":
    main()
