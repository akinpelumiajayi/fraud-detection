
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import RobustScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score

from xgboost import XGBClassifier

from src.config import (
    RAW_DATA_PATH,
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    RANDOM_STATE,
    MODEL_DIR,
)


def load_splits():

    from src.config import PROCESSED_DATA_PATH

    p = PROCESSED_DATA_PATH

    X_train = pd.DataFrame(
        np.load(p / "X_train_raw.npy"),
        columns=FEATURE_COLUMNS
    )

    X_val = pd.DataFrame(
        np.load(p / "X_val_raw.npy"),
        columns=FEATURE_COLUMNS
    )

    X_test = pd.DataFrame(
        np.load(p / "X_test_raw.npy"),
        columns=FEATURE_COLUMNS
    )

    y_train = np.load(p / "y_train.npy")
    y_val = np.load(p / "y_val.npy")
    y_test = np.load(p / "y_test.npy")

    return (
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test
    )


def build_preprocessor():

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


def build_models():

    return {
        "Logistic Regression": LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=RANDOM_STATE,
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),

        "XGBoost": XGBClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="aucpr",
            tree_method="hist",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }


def main():

    print("Loading prepared datasets...")

    (
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test,
    ) = load_splits()

    print("Training rows:", len(X_train))
    print("Validation rows:", len(X_val))
    print("Test rows:", len(X_test))

    models = build_models()

    results = []

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    for name, classifier in models.items():

        print(f"\nTraining {name}...")

        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", classifier),
            ]
        )

        pipeline.fit(X_train, y_train)

        # Use validation data only for model selection.
        probabilities = pipeline.predict_proba(
            X_val
        )[:, 1]

        pr_auc = average_precision_score(
            y_val,
            probabilities
        )

        print(f"{name} Validation PR-AUC: {pr_auc:.5f}")

        results.append({
            "model": name,
            "validation_pr_auc": pr_auc,
        })

        # Save each complete inference pipeline.
        safe_name = name.lower().replace(" ", "_")

        joblib.dump(
            pipeline,
            MODEL_DIR / f"{safe_name}.joblib"
        )

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        "validation_pr_auc",
        ascending=False
    )

    results_df.to_csv(
        MODEL_DIR / "model_comparison.csv",
        index=False
    )

    print("\nMODEL COMPARISON")
    print(results_df.to_string(index=False))

    print("\nTraining completed.")
    print("Test data was not used for model selection.")


if __name__ == "__main__":
    main()
