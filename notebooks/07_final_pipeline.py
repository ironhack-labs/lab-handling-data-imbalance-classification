"""
07 · Clean final pipeline

Trains the tuned-style model on the full training split, applies a chosen
decision threshold, and saves:
  - the fitted pipeline (joblib)
  - a small metrics JSON
  - optional scored test predictions CSV

Usage (from project root):
  python notebooks/07_final_pipeline.py

Optional overrides:
  python notebooks/07_final_pipeline.py --threshold 0.35
  python notebooks/07_final_pipeline.py --cost-fn 5 --cost-fp 1

Requires: pandas, numpy, scikit-learn, joblib
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "Customer-Churn.csv"
MODEL_DIR = PROJECT_ROOT / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

# Default model hyperparams (reasonable values; replace with best from 06 if you prefer)
DEFAULT_MODEL_PARAMS = {
    "max_depth": 6,
    "learning_rate": 0.08,
    "max_iter": 200,
    "min_samples_leaf": 20,
    "l2_regularization": 0.1,
    "random_state": RANDOM_STATE,
}


def parse_args():
    p = argparse.ArgumentParser(description="Train and save the final churn model")
    p.add_argument("--threshold", type=float, default=None, help="Decision threshold (0-1)")
    p.add_argument("--cost-fn", type=float, default=5.0, help="Cost of false negative")
    p.add_argument("--cost-fp", type=float, default=1.0, help="Cost of false positive")
    p.add_argument(
        "--choose-by",
        choices=["cost", "f1", "fixed"],
        default="cost",
        help="How to pick threshold if --threshold is not set",
    )
    return p.parse_args()


def load_data(path: Path):
    df = pd.read_csv(path)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(0)
    y = df["Churn"].map({"Yes": 1, "No": 0})

    numeric_features = ["tenure", "SeniorCitizen", "MonthlyCharges", "TotalCharges"]
    categorical_features = [
        c
        for c in [
            "Contract",
            "OnlineSecurity",
            "TechSupport",
            "InternetService",
            "Partner",
            "Dependents",
            "PaymentMethod",
        ]
        if c in df.columns
    ]
    X = df[numeric_features + categorical_features]
    return X, y, numeric_features, categorical_features


def build_pipeline(numeric_features, categorical_features, model_params):
    preprocess = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                categorical_features,
            ),
        ]
    )
    model = HistGradientBoostingClassifier(**model_params)
    return Pipeline([("prep", preprocess), ("model", model)])


def pick_threshold(y_true, proba, cost_fn, cost_fp, mode="cost"):
    thresholds = np.round(np.arange(0.20, 0.81, 0.01), 2)
    best_t, best_value = 0.5, np.inf if mode == "cost" else -np.inf

    for t in thresholds:
        pred = (proba >= t).astype(int)
        fp = int(((pred == 1) & (y_true == 0)).sum())
        fn = int(((pred == 0) & (y_true == 1)).sum())

        if mode == "cost":
            value = cost_fn * fn + cost_fp * fp
            if value < best_value:
                best_value, best_t = value, t
        else:  # f1
            value = f1_score(y_true, pred, zero_division=0)
            if value > best_value:
                best_value, best_t = value, t

    return float(best_t), float(best_value)


def main():
    args = parse_args()

    X, y, numeric_features, categorical_features = load_data(DATA_PATH)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    pipe = build_pipeline(numeric_features, categorical_features, DEFAULT_MODEL_PARAMS)
    pipe.fit(X_train, y_train)

    proba = pipe.predict_proba(X_test)[:, 1]

    if args.threshold is not None:
        threshold = args.threshold
        choose_note = "fixed via --threshold"
    else:
        threshold, value = pick_threshold(
            y_test.values, proba, args.cost_fn, args.cost_fp, mode=args.choose_by
        )
        choose_note = f"{args.choose_by} (value={value:.3f})"

    pred = (proba >= threshold).astype(int)

    metrics = {
        "threshold": threshold,
        "threshold_rule": choose_note,
        "roc_auc": float(roc_auc_score(y_test, proba)),
        "accuracy": float(accuracy_score(y_test, pred)),
        "precision": float(precision_score(y_test, pred, zero_division=0)),
        "recall": float(recall_score(y_test, pred, zero_division=0)),
        "f1": float(f1_score(y_test, pred, zero_division=0)),
        "cost_fn": args.cost_fn,
        "cost_fp": args.cost_fp,
        "n_train": int(len(y_train)),
        "n_test": int(len(y_test)),
        "features_numeric": numeric_features,
        "features_categorical": categorical_features,
        "model_params": DEFAULT_MODEL_PARAMS,
    }

    print("=" * 60)
    print("Final model evaluation (test set)")
    print("=" * 60)
    print(f"Threshold: {threshold:.2f}  ({choose_note})")
    print(classification_report(y_test, pred, target_names=["No churn", "Churn"]))
    print(f"ROC-AUC: {metrics['roc_auc']:.4f}")

    # Save artefacts
    model_path = MODEL_DIR / "churn_model.joblib"
    metrics_path = MODEL_DIR / "churn_metrics.json"
    preds_path = MODEL_DIR / "churn_test_predictions.csv"

    joblib.dump(
        {
            "pipeline": pipe,
            "threshold": threshold,
            "numeric_features": numeric_features,
            "categorical_features": categorical_features,
        },
        model_path,
    )

    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    scored = X_test.copy()
    scored["actual_churn"] = y_test.values
    scored["pred_proba"] = proba
    scored["pred_label"] = pred
    scored.to_csv(preds_path, index=False)

    print(f"\nSaved model   → {model_path}")
    print(f"Saved metrics → {metrics_path}")
    print(f"Saved preds   → {preds_path}")

    # Tiny usage example
    print(
        """
How to load and score new data
------------------------------
import joblib
import pandas as pd

artefacts = joblib.load("models/churn_model.joblib")
pipe = artefacts["pipeline"]
threshold = artefacts["threshold"]

# new_df must contain the same feature columns used in training
proba = pipe.predict_proba(new_df)[:, 1]
pred = (proba >= threshold).astype(int)
"""
    )


if __name__ == "__main__":
    main()
