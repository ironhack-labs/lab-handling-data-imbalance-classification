"""
03 · Handling Data Imbalance in Churn Classification
Baseline vs. upsampling vs. downsampling (and optional SMOTE).
Resampling is applied to the training set only.

Converted from 03_resampling.ipynb for use in PyCharm / plain Python.
Requires: pandas, numpy, matplotlib, scikit-learn
Optional: imbalanced-learn (for SMOTE)

Expected layout (script lives in notebooks/):
  project/
  ├── data/raw/Customer-Churn.csv
  └── notebooks/03_resampling.py   ← this file
"""

from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    ConfusionMatrixDisplay,
)
from sklearn.utils import resample

# ---------------------------------------------------------------------------
# Paths (anchored to this script so they work from any CWD)
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent          # .../notebooks
PROJECT_ROOT = BASE_DIR.parent                      # project root
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "Customer-Churn.csv"

# ---------------------------------------------------------------------------
# Load & basic cleaning
# ---------------------------------------------------------------------------
churnData = pd.read_csv(DATA_PATH)
churnData["TotalCharges"] = pd.to_numeric(churnData["TotalCharges"], errors="coerce")
churnData["TotalCharges"] = churnData["TotalCharges"].fillna(
    churnData["TotalCharges"].median()
)

# ---------------------------------------------------------------------------
# Check the imbalance
# ---------------------------------------------------------------------------
counts = churnData["Churn"].value_counts()
print(counts)
print(churnData["Churn"].value_counts(normalize=True).round(3))
counts.plot(kind="bar", title="Churn class distribution")
plt.show()

# ---------------------------------------------------------------------------
# Split and scale
# ---------------------------------------------------------------------------
features = ["tenure", "SeniorCitizen", "MonthlyCharges", "TotalCharges"]
X = churnData[features]
y = churnData["Churn"].map({"Yes": 1, "No": 0})

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler().fit(X_train)
X_train_s = pd.DataFrame(
    scaler.transform(X_train), columns=features, index=X_train.index
)
X_test_s = pd.DataFrame(
    scaler.transform(X_test), columns=features, index=X_test.index
)

# ---------------------------------------------------------------------------
# Helper function
# ---------------------------------------------------------------------------
results = []


def fit_eval(Xtr, ytr, label):
    model = LogisticRegression(max_iter=1000, random_state=42).fit(Xtr, ytr)
    pred = model.predict(X_test_s)
    results.append(
        {
            "strategy": label,
            "train_size": len(ytr),
            "accuracy": accuracy_score(y_test, pred),
            "precision": precision_score(y_test, pred),
            "recall": recall_score(y_test, pred),
            "f1": f1_score(y_test, pred),
        }
    )
    print(classification_report(y_test, pred, target_names=["No churn", "Churn"]))
    ConfusionMatrixDisplay.from_predictions(y_test, pred)
    plt.title(label)
    plt.show()


# ---------------------------------------------------------------------------
# Baseline, upsampling, downsampling
# ---------------------------------------------------------------------------
fit_eval(X_train_s, y_train, "Baseline (imbalanced)")

train = X_train_s.copy()
train["Churn"] = y_train
majority = train[train["Churn"] == 0]
minority = train[train["Churn"] == 1]

# Upsampling (oversample minority to match majority)
up = pd.concat(
    [
        majority,
        resample(
            minority, replace=True, n_samples=len(majority), random_state=42
        ),
    ]
).sample(frac=1, random_state=42)
fit_eval(up[features], up["Churn"], "Upsampling")

# Downsampling (undersample majority to match minority)
down = pd.concat(
    [
        minority,
        resample(
            majority, replace=False, n_samples=len(minority), random_state=42
        ),
    ]
).sample(frac=1, random_state=42)
fit_eval(down[features], down["Churn"], "Downsampling")

# ---------------------------------------------------------------------------
# Optional: SMOTE
# Requires: pip install imbalanced-learn
# ---------------------------------------------------------------------------
try:
    from imblearn.over_sampling import SMOTE

    X_sm, y_sm = SMOTE(random_state=42).fit_resample(X_train_s, y_train)
    fit_eval(X_sm, y_sm, "SMOTE")
except ImportError:
    print("imbalanced-learn not installed – skipping SMOTE section.")
    print("Install with: pip install imbalanced-learn")

# ---------------------------------------------------------------------------
# Compare strategies
# ---------------------------------------------------------------------------
summary = pd.DataFrame(results).set_index("strategy").round(3)
print(summary)
summary[["accuracy", "recall", "f1"]].plot(kind="bar", figsize=(8, 4), rot=0)
plt.title("Model performance by balancing strategy")
plt.show()

# ---------------------------------------------------------------------------
# Conclusions
# ---------------------------------------------------------------------------
print(
    """
Conclusions
-----------
- Accuracy is misleading on imbalanced data.
- Resampling lowers accuracy but raises recall on churners.
- Choose the strategy by business cost: missing a churner usually costs more
  than a retention offer.

(Replace with your own findings after running.)
"""
)
