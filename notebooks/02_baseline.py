"""
02 · Baseline logistic regression for customer churn

Converted from 02_baseline.ipynb for use in PyCharm / plain Python.
Requires: pandas, numpy, matplotlib, seaborn, scikit-learn, imbalanced-learn

Expected layout (script lives in notebooks/):
  project/
  ├── data/raw/Customer-Churn.csv
  └── notebooks/02_baseline.py   ← this file
"""

from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.utils import resample
from sklearn.preprocessing import Normalizer, StandardScaler

from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from imblearn.pipeline import make_pipeline

# ---------------------------------------------------------------------------
# Paths (anchored to this script so they work from any CWD)
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent          # .../notebooks
PROJECT_ROOT = BASE_DIR.parent                      # project root
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "Customer-Churn.csv"

# ---------------------------------------------------------------------------
# 1. Load the dataset
# ---------------------------------------------------------------------------
churnData = pd.read_csv(DATA_PATH)
print(churnData.head())

# ---------------------------------------------------------------------------
# 1.2 Getting data types
# ---------------------------------------------------------------------------
churnData.info()

# ---------------------------------------------------------------------------
# 2. Change 'object' to numerical where required
# TotalCharges is an object-type column; convert it to float
# ---------------------------------------------------------------------------
churnData["TotalCharges"] = pd.to_numeric(churnData["TotalCharges"], errors="coerce")
churnData.info()
print("TotalCharges is now numeric (float64)")

# ---------------------------------------------------------------------------
# 3. Deal with null values
# ---------------------------------------------------------------------------
print(churnData.isnull().sum())
print("\nInitially 11 null values in TotalCharges")

# Replace null values with 0
churnData["TotalCharges"] = churnData["TotalCharges"].fillna(0)
print(churnData.isnull().sum())
print("After replacement there are no null values")

# ---------------------------------------------------------------------------
# 4. Machine learning
# ---------------------------------------------------------------------------

# 4.1 Normalising
# Scale and normalise the selected features
selected_features = ["tenure", "SeniorCitizen", "MonthlyCharges", "TotalCharges"]
X = churnData[selected_features]

normalizer = Normalizer()
X_normalized = normalizer.fit_transform(X)

churnData_normalized = pd.DataFrame(X_normalized, columns=selected_features)
print("Normalized Data:")
print(churnData_normalized.head())

# 4.2 Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

churnData_scaled = pd.DataFrame(X_scaled, columns=selected_features)
print("\nScaled Data:")
print(churnData_scaled.head())

# 4.3 Train-test split
X = churnData[selected_features]
y = churnData["Churn"]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

print("X_train shape:", X_train.shape)
print("y_train shape:", y_train.shape)
print("X_test shape:", X_test.shape)
print("y_test shape:", y_test.shape)

# 4.4 Logistic regression and accuracy
logreg = LogisticRegression()
logreg.fit(X_train, y_train)

y_pred = logreg.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)
print("Test model is highly accurate from the analysis that we have performed")

# ---------------------------------------------------------------------------
# 5. Handling imbalanced model
# ---------------------------------------------------------------------------

# 5.1 Checking for imbalance
class_counts = churnData["Churn"].value_counts()
print(class_counts)
print(
    "There is an important imbalance between 'Yes' and 'No' in the Churn variable. "
    "Oversampling the minority class and undersampling the majority class may help."
)

# 5.2 Data resample – SMOTE + RandomUnderSampler pipeline
pipeline = make_pipeline(
    SMOTE(random_state=42),
    RandomUnderSampler(random_state=42),
    LogisticRegression(),
)

pipeline.fit(X_train, y_train)
y_pred = pipeline.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy (SMOTE + undersampling):", accuracy)
print(
    "Applying SMOTE for over-sampling does not improve the accuracy score "
    f"(0.743 vs original 0.806)"
)

# Random under-sampling only
undersampler = RandomUnderSampler(random_state=42)
X_train_resampled, y_train_resampled = undersampler.fit_resample(X_train, y_train)

logreg = LogisticRegression()
logreg.fit(X_train_resampled, y_train_resampled)
y_pred = logreg.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy (undersampling only):", accuracy)
print(
    "Applying under-sampling does not improve the accuracy score "
    "(0.745 vs original 0.806), though it is slightly higher than the SMOTE pipeline."
)

# 5.3 Balanced model accuracy assessment
print(
    """
Conclusions on balancing
------------------------
Accuracy alone is a poor metric on imbalanced data.
Resampling lowers overall accuracy but typically improves recall on the minority
(churn) class, which is usually the more important business objective.
"""
)
