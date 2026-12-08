"""
04 · Features + models for customer churn

Builds on the EDA and resampling notebooks:
- Adds strong categorical features (Contract, OnlineSecurity, TechSupport, ...)
- Trains Logistic Regression and a tree-based model
- Reports precision / recall / F1 / confusion matrices
- Shows the effect of different decision thresholds

Expected layout (script lives in notebooks/):
  project/
  ├── data/raw/Customer-Churn.csv
  └── notebooks/04_features_and_model.py   ← this file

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
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    precision_recall_curve,
    roc_auc_score,
)

# ---------------------------------------------------------------------------
# Paths (anchored to this script so they work from any CWD)
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent          # .../notebooks
PROJECT_ROOT = BASE_DIR.parent                      # project root
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "Customer-Churn.csv"
FIG_DIR = PROJECT_ROOT / "reports" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")
RANDOM_STATE = 42

# ---------------------------------------------------------------------------
# 1. Load & clean
# ---------------------------------------------------------------------------
df = pd.read_csv(DATA_PATH)
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df["TotalCharges"] = df["TotalCharges"].fillna(0)

# Target: 1 = churned
y = df["Churn"].map({"Yes": 1, "No": 0})

# ---------------------------------------------------------------------------
# 2. Feature selection
#    Keep the original numeric set and add the strongest categoricals from EDA
# ---------------------------------------------------------------------------
numeric_features = ["tenure", "SeniorCitizen", "MonthlyCharges", "TotalCharges"]

categorical_features = [
    "Contract",
    "OnlineSecurity",
    "TechSupport",
    "InternetService" if "InternetService" in df.columns else None,
    "Partner",
    "Dependents",
    "PaymentMethod" if "PaymentMethod" in df.columns else None,
]
# Drop any that are missing from this CSV version
categorical_features = [c for c in categorical_features if c is not None and c in df.columns]

print("Numeric features:", numeric_features)
print("Categorical features:", categorical_features)

X = df[numeric_features + categorical_features]

# ---------------------------------------------------------------------------
# 3. Train / test split (stratified)
# ---------------------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)

print(f"\nTrain size: {len(y_train)}  |  Test size: {len(y_test)}")
print("Train churn rate:", round(y_train.mean(), 3))
print("Test  churn rate:", round(y_test.mean(), 3))

# ---------------------------------------------------------------------------
# 4. Preprocessing
#    - Scale numerics
#    - One-hot encode categoricals
# ---------------------------------------------------------------------------
preprocess = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_features),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_features),
    ]
)

# ---------------------------------------------------------------------------
# 5. Models
# ---------------------------------------------------------------------------
logreg = Pipeline(
    steps=[
        ("prep", preprocess),
        (
            "model",
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced",  # helps with imbalance
                random_state=RANDOM_STATE,
            ),
        ),
    ]
)

# HistGradientBoosting handles categoricals well after one-hot and is fast
hgb = Pipeline(
    steps=[
        ("prep", preprocess),
        (
            "model",
            HistGradientBoostingClassifier(
                max_depth=6,
                learning_rate=0.08,
                max_iter=200,
                random_state=RANDOM_STATE,
            ),
        ),
    ]
)

models = {
    "Logistic Regression (balanced)": logreg,
    "HistGradientBoosting": hgb,
}

# ---------------------------------------------------------------------------
# 6. Fit, evaluate, store results
# ---------------------------------------------------------------------------
results = []


def evaluate(name, model, X_tr, y_tr, X_te, y_te, threshold=0.5):
    model.fit(X_tr, y_tr)
    proba = model.predict_proba(X_te)[:, 1]
    pred = (proba >= threshold).astype(int)

    metrics = {
        "model": name,
        "threshold": threshold,
        "accuracy": accuracy_score(y_te, pred),
        "precision": precision_score(y_te, pred, zero_division=0),
        "recall": recall_score(y_te, pred, zero_division=0),
        "f1": f1_score(y_te, pred, zero_division=0),
        "roc_auc": roc_auc_score(y_te, proba),
    }
    results.append(metrics)

    print(f"\n{'=' * 60}")
    print(f"{name}  |  threshold = {threshold}")
    print("=" * 60)
    print(classification_report(y_te, pred, target_names=["No churn", "Churn"]))
    print(f"ROC-AUC: {metrics['roc_auc']:.3f}")

    fig, ax = plt.subplots(figsize=(4.5, 4))
    ConfusionMatrixDisplay.from_predictions(
        y_te, pred, display_labels=["No churn", "Churn"], ax=ax, colorbar=False
    )
    ax.set_title(f"{name}\n(threshold={threshold})")
    fig.tight_layout()
    safe_name = name.replace(" ", "_").replace("(", "").replace(")", "").lower()
    fig.savefig(FIG_DIR / f"cm_{safe_name}_t{threshold}.png", dpi=120)
    plt.show()

    return proba


# Default threshold 0.5
probas = {}
for name, model in models.items():
    probas[name] = evaluate(name, model, X_train, y_train, X_test, y_test, threshold=0.5)

# ---------------------------------------------------------------------------
# 7. Threshold exploration (on the stronger / more flexible model)
# ---------------------------------------------------------------------------
print("\n" + "=" * 60)
print("Threshold exploration — HistGradientBoosting")
print("=" * 60)

best_name = "HistGradientBoosting"
proba = probas[best_name]

thresholds = [0.3, 0.4, 0.5, 0.6]
for t in thresholds:
    pred = (proba >= t).astype(int)
    print(
        f"t={t:.1f}  "
        f"precision={precision_score(y_test, pred, zero_division=0):.3f}  "
        f"recall={recall_score(y_test, pred, zero_division=0):.3f}  "
        f"f1={f1_score(y_test, pred, zero_division=0):.3f}  "
        f"accuracy={accuracy_score(y_test, pred):.3f}"
    )

# Precision-Recall curve
precision, recall, pr_thresholds = precision_recall_curve(y_test, proba)

fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(recall, precision, color="#2a78d6", lw=2)
ax.set_xlabel("Recall (catch more churners →)")
ax.set_ylabel("Precision")
ax.set_title("Precision-Recall curve — HistGradientBoosting")
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
# Mark the thresholds we printed
for t in thresholds:
    # find closest threshold index
    if len(pr_thresholds) > 0:
        idx = np.argmin(np.abs(pr_thresholds - t))
        ax.scatter(recall[idx], precision[idx], s=60, zorder=5, label=f"t={t}")
ax.legend(title="Threshold")
fig.tight_layout()
fig.savefig(FIG_DIR / "precision_recall_curve.png", dpi=120)
plt.show()

# ---------------------------------------------------------------------------
# 8. Quick cross-validation check (ROC-AUC) on training data
# ---------------------------------------------------------------------------
print("\n" + "=" * 60)
print("5-fold CV ROC-AUC (training set)")
print("=" * 60)

for name, model in models.items():
    scores = cross_val_score(model, X_train, y_train, cv=5, scoring="roc_auc", n_jobs=-1)
    print(f"{name:35s}  mean={scores.mean():.3f}  ± {scores.std():.3f}")

# ---------------------------------------------------------------------------
# 9. Summary table
# ---------------------------------------------------------------------------
summary = pd.DataFrame(results).round(3)
print("\n" + "=" * 60)
print("Summary (test set, threshold=0.5)")
print("=" * 60)
print(summary.to_string(index=False))

print(
    """
Notes
-----
- class_weight='balanced' on logistic regression already compensates for imbalance.
- Lowering the threshold increases recall (catch more churners) at the cost of precision.
- Choose the threshold from the PR curve according to the cost of a missed churner
  vs. the cost of a unnecessary retention offer.
- Next possible steps: hyperparameter search, calibration, or a simple cost matrix.
"""
)
