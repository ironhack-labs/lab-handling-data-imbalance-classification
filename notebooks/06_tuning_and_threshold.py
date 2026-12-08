"""
06 · Hyperparameter tuning + decision threshold selection

- Tunes HistGradientBoosting with RandomizedSearchCV (ROC-AUC)
- Evaluates precision / recall / F1 across thresholds
- Optional cost-based threshold: choose t that minimises expected cost

Expected layout (script lives in notebooks/):
  project/
  ├── data/raw/Customer-Churn.csv
  └── notebooks/06_tuning_and_threshold.py

Requires: pandas, numpy, matplotlib, seaborn, scikit-learn
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, RandomizedSearchCV, StratifiedKFold
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    roc_auc_score,
    precision_recall_curve,
    classification_report,
    ConfusionMatrixDisplay,
)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "Customer-Churn.csv"
FIG_DIR = PROJECT_ROOT / "reports" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")
RANDOM_STATE = 42

# Business costs (edit these to match your reality)
# Cost of missing a churner (false negative) vs contacting a loyal customer (false positive)
COST_FN = 5.0   # missed churner
COST_FP = 1.0   # unnecessary retention offer

# ---------------------------------------------------------------------------
# 1. Load & clean
# ---------------------------------------------------------------------------
df = pd.read_csv(DATA_PATH)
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

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)

# ---------------------------------------------------------------------------
# 2. Pipeline
# ---------------------------------------------------------------------------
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

pipe = Pipeline(
    steps=[
        ("prep", preprocess),
        (
            "model",
            HistGradientBoostingClassifier(random_state=RANDOM_STATE),
        ),
    ]
)

# ---------------------------------------------------------------------------
# 3. Hyperparameter search
# ---------------------------------------------------------------------------
param_distributions = {
    "model__max_depth": [3, 4, 5, 6, 8],
    "model__learning_rate": [0.03, 0.05, 0.08, 0.1, 0.15],
    "model__max_iter": [100, 150, 200, 300],
    "model__min_samples_leaf": [10, 20, 30, 50],
    "model__l2_regularization": [0.0, 0.1, 1.0],
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

search = RandomizedSearchCV(
    pipe,
    param_distributions=param_distributions,
    n_iter=25,
    scoring="roc_auc",
    cv=cv,
    random_state=RANDOM_STATE,
    n_jobs=-1,
    verbose=1,
)

print("Running hyperparameter search (this may take a minute)...")
search.fit(X_train, y_train)

print("\nBest CV ROC-AUC: {:.4f}".format(search.best_score_))
print("Best params:")
for k, v in search.best_params_.items():
    print(f"  {k}: {v}")

best_model = search.best_estimator_

# ---------------------------------------------------------------------------
# 4. Test-set probabilities
# ---------------------------------------------------------------------------
proba = best_model.predict_proba(X_test)[:, 1]
print(f"\nTest ROC-AUC: {roc_auc_score(y_test, proba):.4f}")

# ---------------------------------------------------------------------------
# 5. Threshold sweep
# ---------------------------------------------------------------------------
thresholds = np.round(np.arange(0.20, 0.81, 0.05), 2)
rows = []

for t in thresholds:
    pred = (proba >= t).astype(int)
    tp = ((pred == 1) & (y_test == 1)).sum()
    fp = ((pred == 1) & (y_test == 0)).sum()
    fn = ((pred == 0) & (y_test == 1)).sum()
    tn = ((pred == 0) & (y_test == 0)).sum()
    expected_cost = COST_FN * fn + COST_FP * fp

    rows.append(
        {
            "threshold": t,
            "precision": precision_score(y_test, pred, zero_division=0),
            "recall": recall_score(y_test, pred, zero_division=0),
            "f1": f1_score(y_test, pred, zero_division=0),
            "accuracy": accuracy_score(y_test, pred),
            "fp": fp,
            "fn": fn,
            "expected_cost": expected_cost,
        }
    )

thresh_df = pd.DataFrame(rows)
print("\n" + "=" * 70)
print("Threshold sweep (test set)")
print("=" * 70)
print(thresh_df.round(3).to_string(index=False))

# Best by F1 and by expected cost
best_f1_row = thresh_df.loc[thresh_df["f1"].idxmax()]
best_cost_row = thresh_df.loc[thresh_df["expected_cost"].idxmin()]

print(
    f"""
Chosen thresholds
-----------------
Best F1:              t = {best_f1_row['threshold']:.2f}  "
                      f"(F1={best_f1_row['f1']:.3f}, recall={best_f1_row['recall']:.3f})
Best expected cost:   t = {best_cost_row['threshold']:.2f}  "
                      f"(cost={best_cost_row['expected_cost']:.0f}, "
                      f"FN={int(best_cost_row['fn'])}, FP={int(best_cost_row['fp'])})
  (using COST_FN={COST_FN}, COST_FP={COST_FP})
"""
)

# ---------------------------------------------------------------------------
# 6. Plots
# ---------------------------------------------------------------------------
# Metrics vs threshold
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.plot(thresh_df["threshold"], thresh_df["precision"], label="Precision", marker="o")
ax.plot(thresh_df["threshold"], thresh_df["recall"], label="Recall", marker="o")
ax.plot(thresh_df["threshold"], thresh_df["f1"], label="F1", marker="o")
ax.axvline(best_f1_row["threshold"], color="gray", ls="--", label=f"Best F1 (t={best_f1_row['threshold']:.2f})")
ax.axvline(best_cost_row["threshold"], color="black", ls=":", label=f"Best cost (t={best_cost_row['threshold']:.2f})")
ax.set_xlabel("Threshold")
ax.set_ylabel("Score")
ax.set_title("Precision / Recall / F1 vs decision threshold")
ax.legend()
ax.set_xlim(0.2, 0.8)
fig.tight_layout()
fig.savefig(FIG_DIR / "threshold_metrics.png", dpi=120)
plt.show()

# Expected cost vs threshold
fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(thresh_df["threshold"], thresh_df["expected_cost"], color="#eb6834", marker="o")
ax.axvline(best_cost_row["threshold"], color="black", ls="--", label=f"Min cost (t={best_cost_row['threshold']:.2f})")
ax.set_xlabel("Threshold")
ax.set_ylabel(f"Expected cost (FN×{COST_FN} + FP×{COST_FP})")
ax.set_title("Expected cost vs decision threshold")
ax.legend()
fig.tight_layout()
fig.savefig(FIG_DIR / "threshold_cost.png", dpi=120)
plt.show()

# Confusion matrix at cost-optimal threshold
t_star = best_cost_row["threshold"]
pred_star = (proba >= t_star).astype(int)
print("\nClassification report at cost-optimal threshold:")
print(classification_report(y_test, pred_star, target_names=["No churn", "Churn"]))

fig, ax = plt.subplots(figsize=(4.5, 4))
ConfusionMatrixDisplay.from_predictions(
    y_test, pred_star, display_labels=["No churn", "Churn"], ax=ax, colorbar=False
)
ax.set_title(f"Confusion matrix (t={t_star:.2f})")
fig.tight_layout()
fig.savefig(FIG_DIR / "cm_cost_optimal.png", dpi=120)
plt.show()

# Precision-Recall curve
precision, recall, pr_thresh = precision_recall_curve(y_test, proba)
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(recall, precision, color="#2a78d6", lw=2)
ax.set_xlabel("Recall")
ax.set_ylabel("Precision")
ax.set_title("Precision-Recall curve (tuned model)")
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
fig.tight_layout()
fig.savefig(FIG_DIR / "pr_curve_tuned.png", dpi=120)
plt.show()

print(
    """
How to use the threshold
------------------------
- Default 0.5 is rarely optimal on imbalanced problems.
- Lower t → more customers flagged as churn risk → higher recall, lower precision.
- Higher t → fewer flags → higher precision, more missed churners.
- If a missed churner is costly, prefer the cost-optimal (usually lower) threshold.
- Edit COST_FN and COST_FP at the top of this script to match your business.
"""
)
