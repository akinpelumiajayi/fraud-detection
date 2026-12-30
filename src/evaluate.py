
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    f1_score,
    ConfusionMatrixDisplay,
)

from src.config import (
    MODEL_DIR,
    PROCESSED_DATA_PATH,
    FEATURE_COLUMNS,
)


MODEL_FILES = {
    "Logistic Regression": "logistic_regression.joblib",
    "Random Forest": "random_forest.joblib",
    "XGBoost": "xgboost.joblib",
}


def load_validation_data():

    X_val = pd.DataFrame(
        np.load(PROCESSED_DATA_PATH / "X_val_raw.npy"),
        columns=FEATURE_COLUMNS,
    )

    y_val = np.load(
        PROCESSED_DATA_PATH / "y_val.npy"
    )

    return X_val, y_val


def calculate_metrics(y_true, probabilities, threshold):

    predictions = (
        probabilities >= threshold
    ).astype(int)

    return {
        "threshold": float(threshold),
        "precision": precision_score(
            y_true,
            predictions,
            zero_division=0,
        ),
        "recall": recall_score(
            y_true,
            predictions,
            zero_division=0,
        ),
        "f1_score": f1_score(
            y_true,
            predictions,
            zero_division=0,
        ),
    }


def evaluate_model(name, model, X_val, y_val):

    print(f"\nEvaluating {name}...")

    probabilities = model.predict_proba(
        X_val
    )[:, 1]

    # Threshold-independent metric.
    pr_auc = average_precision_score(
        y_val,
        probabilities,
    )

    # Standard threshold.
    standard_metrics = calculate_metrics(
        y_val,
        probabilities,
        0.5,
    )

    # Find a candidate threshold maximizing validation F1.
    precision, recall, thresholds = (
        precision_recall_curve(
            y_val,
            probabilities,
        )
    )

    f1_values = (
        2 * precision[:-1] * recall[:-1]
        / (
            precision[:-1] + recall[:-1] + 1e-12
        )
    )

    best_index = int(np.argmax(f1_values))

    best_threshold = float(
        thresholds[best_index]
    )

    candidate_metrics = calculate_metrics(
        y_val,
        probabilities,
        best_threshold,
    )

    # Save confusion matrix for candidate threshold.
    output_dir = MODEL_DIR / "evaluation"

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    predictions = (
        probabilities >= best_threshold
    ).astype(int)

    display = ConfusionMatrixDisplay.from_predictions(
        y_val,
        predictions,
        display_labels=[
            "Legitimate",
            "Fraud",
        ],
        cmap="Blues",
    )

    display.ax_.set_title(
        f"{name} - Validation Confusion Matrix"
    )

    plt.tight_layout()

    safe_name = name.lower().replace(" ", "_")

    plt.savefig(
        output_dir / f"{safe_name}_confusion_matrix.png"
    )

    plt.close()

    return {
        "model": name,
        "validation_pr_auc": pr_auc,
        "threshold_0_5": standard_metrics,
        "candidate_threshold": best_threshold,
        "candidate_metrics": candidate_metrics,
        "precision_curve": precision,
        "recall_curve": recall,
    }


def main():

    print("Loading validation dataset...")

    X_val, y_val = load_validation_data()

    results = []

    plt.figure(figsize=(9, 6))

    for name, filename in MODEL_FILES.items():

        model_path = MODEL_DIR / filename

        if not model_path.exists():
            raise FileNotFoundError(
                f"Model not found: {model_path}. "
                "Run python -m src.train first."
            )

        model = joblib.load(model_path)

        result = evaluate_model(
            name,
            model,
            X_val,
            y_val,
        )

        results.append(result)

        plt.plot(
            result["recall_curve"],
            result["precision_curve"],
            label=(
                f'{name} '
                f'(AP={result["validation_pr_auc"]:.4f})'
            ),
        )

        print(
            f'Validation PR-AUC: '
            f'{result["validation_pr_auc"]:.5f}'
        )

        print(
            "Metrics at threshold 0.5:",
            result["threshold_0_5"],
        )

        print(
            "Candidate threshold:",
            result["candidate_metrics"],
        )

    # Save combined precision-recall curves.
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Validation Precision-Recall Curves")
    plt.legend()
    plt.tight_layout()

    output_dir = MODEL_DIR / "evaluation"

    plt.savefig(
        output_dir / "precision_recall_curves.png"
    )

    plt.close()

    # Save machine-readable results.
    summary = []

    thresholds = {}

    for result in results:

        summary.append({
            "model": result["model"],
            "validation_pr_auc": result["validation_pr_auc"],
            "threshold_0_5_precision":
                result["threshold_0_5"]["precision"],
            "threshold_0_5_recall":
                result["threshold_0_5"]["recall"],
            "threshold_0_5_f1":
                result["threshold_0_5"]["f1_score"],
            "candidate_threshold":
                result["candidate_threshold"],
            "candidate_precision":
                result["candidate_metrics"]["precision"],
            "candidate_recall":
                result["candidate_metrics"]["recall"],
            "candidate_f1":
                result["candidate_metrics"]["f1_score"],
        })

        thresholds[result["model"]] = (
            result["candidate_threshold"]
        )

    summary_df = pd.DataFrame(summary)

    summary_df.to_csv(
        output_dir / "validation_results.csv",
        index=False,
    )

    with open(
        output_dir / "candidate_thresholds.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            thresholds,
            file,
            indent=4,
        )

    print("\nMODEL EVALUATION COMPLETE")

    print(
        summary_df.to_string(index=False)
    )

    print("\nResults saved to:", output_dir)


if __name__ == "__main__":
    main()
