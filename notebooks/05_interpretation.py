"""
05 · Model interpretation for customer churn

- Logistic Regression: ranked coefficients (direction + strength)
- HistGradientBoosting: feature importances
- Example customers with predicted churn probability

Expected layout (script lives in notebooks/):
  project/
  ├── data/raw/Customer-Churn.csv
  └── notebooks/05_interpretation.py   ← this file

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
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance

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
# 2. Shared preprocessing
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

# Fit once to recover feature names after one-hot encoding
preprocess.fit(X_train)
ohe = preprocess.named_transformers_["cat"]
cat_names = list(ohe.get_feature_names_out(categorical_features))
feature_names = numeric_features + cat_names

# ---------------------------------------------------------------------------
# 3. Logistic Regression — coefficients
# ---------------------------------------------------------------------------
logreg = Pipeline(
    steps=[
        ("prep", preprocess),
        (
            "model",
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=RANDOM_STATE,
            ),
        ),
    ]
)
logreg.fit(X_train, y_train)

coefs = logreg.named_steps["model"].coef_.ravel()
coef_df = (
    pd.DataFrame({"feature": feature_names, "coefficient": coefs})
    .assign(abs_coef=lambda d: d["coefficient"].abs())
    .sort_values("abs_coef", ascending=False)
    .drop(columns="abs_coef")
    .reset_index(drop=True)
)

print("=" * 60)
print("Logistic Regression — coefficients (sorted by |impact|)")
print("=" * 60)
print(coef_df.to_string(index=False))
print(
    """
How to read this
----------------
- Positive coefficient → higher chance of churn
- Negative coefficient → lower chance of churn
- Values are on the scale of the standardised / one-hot features
"""
)

# Plot top coefficients
top_n = 15
plot_df = coef_df.head(top_n).iloc[::-1]  # reverse for horizontal bar
colors = ["#eb6834" if c > 0 else "#2a78d6" for c in plot_df["coefficient"]]

fig, ax = plt.subplots(figsize=(8, 5))
ax.barh(plot_df["feature"], plot_df["coefficient"], color=colors)
ax.axvline(0, color="black", lw=0.8)
ax.set_xlabel("Coefficient")
ax.set_title(f"Logistic Regression — top {top_n} coefficients")
fig.tight_layout()
fig.savefig(FIG_DIR / "logreg_coefficients.png", dpi=120)
plt.show()

# ---------------------------------------------------------------------------
# 4. HistGradientBoosting — permutation importance
#    (more reliable than impurity importance with one-hot features)
# ---------------------------------------------------------------------------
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
hgb.fit(X_train, y_train)

# Permutation importance on the test set (uses the full pipeline)
perm = permutation_importance(
    hgb,
    X_test,
    y_test,
    n_repeats=10,
    random_state=RANDOM_STATE,
    scoring="roc_auc",
    n_jobs=-1,
)

# Importance is measured on the original columns (before one-hot)
imp_df = (
    pd.DataFrame(
        {
            "feature": X.columns,
            "importance_mean": perm.importances_mean,
            "importance_std": perm.importances_std,
        }
    )
    .sort_values("importance_mean", ascending=False)
    .reset_index(drop=True)
)

print("=" * 60)
print("HistGradientBoosting — permutation importance (ROC-AUC drop)")
print("=" * 60)
print(imp_df.to_string(index=False))
print(
    """
How to read this
----------------
- Higher value → shuffling that feature hurts ROC-AUC more → more important
- Measured on original columns (Contract, tenure, ...), not one-hot dummies
"""
)

fig, ax = plt.subplots(figsize=(8, 4.5))
ax.barh(
    imp_df["feature"].iloc[::-1],
    imp_df["importance_mean"].iloc[::-1],
    xerr=imp_df["importance_std"].iloc[::-1],
    color="#2a78d6",
)
ax.set_xlabel("Importance (mean ROC-AUC drop)")
ax.set_title("HistGradientBoosting — permutation importance")
fig.tight_layout()
fig.savefig(FIG_DIR / "hgb_permutation_importance.png", dpi=120)
plt.show()

# ---------------------------------------------------------------------------
# 5. Example predictions
# ---------------------------------------------------------------------------
proba = hgb.predict_proba(X_test)[:, 1]
examples = X_test.copy()
examples["actual_churn"] = y_test.values
examples["pred_proba"] = proba
examples["pred_label"] = (proba >= 0.5).astype(int)

print("=" * 60)
print("Example customers (test set)")
print("=" * 60)

print("\n--- Highest predicted churn probability ---")
print(
    examples.nlargest(5, "pred_proba")[
        ["tenure", "Contract", "MonthlyCharges", "OnlineSecurity", "TechSupport",
         "actual_churn", "pred_proba"]
    ].to_string(index=False)
)

print("\n--- Lowest predicted churn probability ---")
print(
    examples.nsmallest(5, "pred_proba")[
        ["tenure", "Contract", "MonthlyCharges", "OnlineSecurity", "TechSupport",
         "actual_churn", "pred_proba"]
    ].to_string(index=False)
)

print("\n--- Uncertain cases (probability closest to 0.5) ---")
examples["dist_to_half"] = (examples["pred_proba"] - 0.5).abs()
print(
    examples.nsmallest(5, "dist_to_half")[
        ["tenure", "Contract", "MonthlyCharges", "OnlineSecurity", "TechSupport",
         "actual_churn", "pred_proba"]
    ].to_string(index=False)
)

# ---------------------------------------------------------------------------
# 6. Short narrative summary
# ---------------------------------------------------------------------------
top_pos = coef_df[coef_df["coefficient"] > 0].head(3)["feature"].tolist()
top_neg = coef_df[coef_df["coefficient"] < 0].head(3)["feature"].tolist()
top_imp = imp_df.head(3)["feature"].tolist()

print(
    f"""
Interpretation summary
----------------------
Logistic regression — strongest churn drivers (positive coefs):
  {', '.join(top_pos)}

Logistic regression — strongest protective factors (negative coefs):
  {', '.join(top_neg)}

Gradient boosting — most important original features:
  {', '.join(top_imp)}

Practical reading
- Month-to-month contracts and missing security/support add-ons raise risk.
- Longer tenure and longer contracts lower risk.
- Use the probability itself (not only the 0/1 label) when prioritising
  retention calls: contact the highest-probability customers first.
"""
)
