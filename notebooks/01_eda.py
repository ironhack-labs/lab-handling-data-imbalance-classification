"""
01 · Exploratory data analysis
Customer churn at an internet service provider.
Goal: understand the data and measure the class imbalance before modelling.

Converted from 01_eda.ipynb for use in PyCharm / plain Python.
Requires: pandas, matplotlib, seaborn

Expected layout (script lives in notebooks/):
  project/
  ├── data/raw/Customer-Churn.csv
  ├── notebooks/01_eda.py   ← this file
  └── reports/figures/      ← created automatically
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

# ---------------------------------------------------------------------------
# Paths & theme  (anchored to this script so they work from any CWD)
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent          # .../notebooks
PROJECT_ROOT = BASE_DIR.parent                      # project root
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "Customer-Churn.csv"
FIG_DIR = PROJECT_ROOT / "reports" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

COLORS = {"No": "#2a78d6", "Yes": "#eb6834"}
sns.set_theme(style="whitegrid")

# ---------------------------------------------------------------------------
# 1. Load and inspect
# ---------------------------------------------------------------------------
churnData = pd.read_csv(DATA_PATH)
print(churnData.shape)
print(churnData.head())

churnData.info()

# ---------------------------------------------------------------------------
# 2. Fix TotalCharges
# It is read as text because some rows contain a blank string.
# Converting turns those into nulls.
# ---------------------------------------------------------------------------
churnData["TotalCharges"] = pd.to_numeric(churnData["TotalCharges"], errors="coerce")
print("Missing values:", churnData["TotalCharges"].isna().sum())

# Rows that had blank TotalCharges (all have tenure == 0)
print(
    churnData.loc[
        churnData["TotalCharges"].isna(),
        ["tenure", "MonthlyCharges", "TotalCharges", "Churn"],
    ]
)

# Fill the 11 missing values with 0 (new customers, no charges yet)
churnData["TotalCharges"] = churnData["TotalCharges"].fillna(0)

# ---------------------------------------------------------------------------
# 3. Target distribution
# ---------------------------------------------------------------------------
print(churnData["Churn"].value_counts())
print(churnData["Churn"].value_counts(normalize=True).round(3))

fig, ax = plt.subplots(figsize=(5, 4))
churnData["Churn"].value_counts().plot(
    kind="bar", color=[COLORS["No"], COLORS["Yes"]], ax=ax
)
ax.set_title("Churn class distribution")
ax.set_ylabel("Count")
fig.tight_layout()
fig.savefig(FIG_DIR / "churn_distribution.png", dpi=150)
plt.show()

# ---------------------------------------------------------------------------
# 4. Numeric features
# ---------------------------------------------------------------------------
numeric = ["tenure", "MonthlyCharges", "TotalCharges"]
print(churnData[numeric].describe().round(2))

fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
for ax, col in zip(axes, numeric):
    sns.histplot(
        data=churnData,
        x=col,
        hue="Churn",
        palette=COLORS,
        element="step",
        ax=ax,
    )
    ax.set_title(col)
fig.tight_layout()
fig.savefig(FIG_DIR / "numeric_distributions.png", dpi=150)
plt.show()

# ---------------------------------------------------------------------------
# 5. Categorical features vs churn
# ---------------------------------------------------------------------------
categoricals = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "PhoneService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
]

# SeniorCitizen is stored as 0/1; map for nicer plots
plot_df = churnData.copy()
plot_df["SeniorCitizen"] = plot_df["SeniorCitizen"].map({0: "No", 1: "Yes"})

n = len(categoricals)
ncols = 3
nrows = (n + ncols - 1) // ncols
fig, axes = plt.subplots(nrows, ncols, figsize=(12, 3.2 * nrows))
axes = axes.flatten()

for ax, col in zip(axes, categoricals):
    ct = (
        pd.crosstab(plot_df[col], plot_df["Churn"], normalize="index")
        .reindex(columns=["No", "Yes"])
        .fillna(0)
    )
    ct.plot(kind="bar", stacked=True, color=[COLORS["No"], COLORS["Yes"]], ax=ax, legend=False)
    ax.set_title(col)
    ax.set_xlabel("")
    ax.set_ylabel("Proportion")
    ax.tick_params(axis="x", rotation=45)

# Hide any unused axes
for ax in axes[n:]:
    ax.set_visible(False)

handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, title="Churn", loc="upper right")
fig.tight_layout()
fig.savefig(FIG_DIR / "categorical_vs_churn.png", dpi=150)
plt.show()

# ---------------------------------------------------------------------------
# 6. Correlation matrix (numeric + target)
# ---------------------------------------------------------------------------
churned = (churnData["Churn"] == "Yes").astype(int)
corr = (
    churnData[["SeniorCitizen", *numeric]]
    .assign(Churn=churned)
    .corr()
)

fig, ax = plt.subplots(figsize=(6.5, 5))
sns.heatmap(
    corr,
    annot=True,
    fmt=".2f",
    cmap="RdBu_r",
    center=0,
    vmin=-1,
    vmax=1,
    ax=ax,
)
ax.set_title("Correlation matrix")
fig.tight_layout()
fig.savefig(FIG_DIR / "correlations.png", dpi=150)
plt.show()

# ---------------------------------------------------------------------------
# 7. Conclusions
# ---------------------------------------------------------------------------
print(
    """
Conclusions
-----------
- 7,043 customers and 16 columns. 26.5% churned: a moderate imbalance.
- TotalCharges had 11 blanks, all new customers, filled with 0.
- Contract separates churners strongly: 43% month-to-month, 11% one year, 3% two year.
- Churn is also high for senior citizens and for internet customers without
  online security or tech support (about 42% each).
- tenure and TotalCharges are highly correlated (0.83), so read logistic
  regression coefficients with care.
- Next: a baseline model on tenure, SeniorCitizen, MonthlyCharges and TotalCharges.
"""
)
