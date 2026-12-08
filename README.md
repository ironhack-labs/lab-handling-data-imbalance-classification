# Customer Churn Analysis

Exploratory analysis and baseline modelling of customer churn for an internet service provider.

## Project structure

├── data/

│   └── raw/

│       └── Customer-Churn.csv

├── notebooks/

│   ├── 01_eda.py

│   ├── 02_baseline.py

│   └── 03_resampling.py

├── reports/

│   └── figures/          # created automatically by 01_eda.py

├── .venv/

├── requirements.txt

└── README.md 


## Setup

| Script | Purpose |
| --- | --- |
| 01_eda.py | Load data, clean TotalCharges, explore distributions, correlations, class imbalance |
| 02_baseline.py | Logistic regression baseline + simple over/undersampling experiments |
| 03_resampling.py | Compare baseline vs upsampling, downsampling and SMOTE |
| 04_features_and_model.py | Richer feature set, logistic regression + HistGradientBoosting, threshold exploration |
| 05_interpretation.py | Coefficients, permutation importance, example predictions |

## Data
Source file: data/raw/Customer-Churn.csv
7,043 customers, 16 columns
Target: Churn (Yes / No) — ~26.5% positive class

## Key findings (EDA)
7,043 customers and 16 columns. 26.5% churned: a moderate imbalance.

TotalCharges had 11 blanks, all new customers, filled with 0.

Contract is the strongest separator: month-to-month churn is much higher than one- or two-year contracts.

Churn is also higher without online security or tech support.

tenure and TotalCharges are highly correlated (~0.83).

## Decision threshold 

The model outputs a churn probability. The threshold converts it to a Yes/No label:
Lower threshold → higher recall (catch more churners), more false alarms
Higher threshold → higher precision, more missed churners
Default 0.5 is rarely optimal. Prefer a threshold chosen from the precision-recall trade-off or from a simple cost rule:

#### expected cost = (COST_FN × false negatives) + (COST_FP × false positives)

If missing a churner is more expensive than an unnecessary retention offer, use a lower threshold

## Model findings 

What drives churn 

| Factor | Effect |
| --- | --- |
| Month-to-month contract | Strongly increases risk |
| Two-year contract | Strongly decreases risk |
| Longer tenure | Strongly decreases risk |
| Higher monthly charges | Moderately increases risk |
| No online security / tech support | Moderately increases risk |

Importance ranking: Contract → tenure → MonthlyCharges → OnlineSecurity / TechSupport. 

| Python code                | Purpose |
|----------------------------| --- |
| 01_eda.py                  | Load data, clean TotalCharges, explore distributions, correlations, class imbalance |
| 02_baseline.py             | Logistic regression baseline + simple over/undersampling |
| 03_resampling.py           | Compare baseline vs upsampling, downsampling and SMOTE |
| 04_features_and_model.py   | Richer features, logistic regression + HistGradientBoosting, threshold exploration |
| 05_interpretation.py       | Coefficients, permutation importance, example predictions |
| 06_tuning_and_threshold.py | Hyperparameter search + threshold/cost analysis |
| 07_final_pipeline.py       | Train final model, choose threshold, save pipeline and metrics |

Permutation importance ranking: Contract → tenure → MonthlyCharges → OnlineSecurity → TotalCharges → TechSupport.

Demographics (senior citizen, partner, dependents) matter much less once contract and tenure are included. 

Example profiles
Highest risk (~97% probability): tenure = 1 month, month-to-month, no security/support, monthly charges ~70–80.
Lowest risk (~0%): tenure = 72 months, two-year contract, low charges, often no internet service.
Uncertain (~50%): medium tenure, still month-to-month, usually without security/support.

### Practical recommendations 

Prioritise month-to-month customers with short tenure, especially without security/support add-ons.
Use predicted probability to rank outreach, not only the binary label.
Tune the threshold to the business cost of missed churn vs false alarms.
Load the saved pipeline from models/churn_model.joblib to score new customers.

```powershell
# Create / activate virtual environment (if not already done)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt 

.\.venv\Scripts\Activate.ps1

Run from the project root: 

python notebooks\01_eda.py
python notebooks\02_baseline.py
python notebooks\03_resampling.py 
python notebooks\04_features_and_model.py
python notebooks\05_interpretation.py
python notebooks\06_tuning_and_threshold.py
python notebooks\07_final_pipeline.py 

Optional for the pipeline: 

python notebooks\07_final_pipeline.py --threshold 0.35
python notebooks\07_final_pipeline.py --cost-fn 5 --cost-fp 1
python notebooks\07_final_pipeline.py --choose-by f1
