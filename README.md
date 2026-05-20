# Customer churn prediction

End-to-end machine learning project predicting customer churn for 
a telecom company, with results delivered through a Power BI 
dashboard for the retention team.

## Business problem

A telecom company loses approximately 26.6% of customers monthly. 
The retention team needs to identify at-risk customers before they 
cancel — not after. This project builds a churn scoring system that 
assigns every customer a probability score and risk tier (Low / 
Medium / High), enabling proactive intervention.

## Results

| Model | Test AUC | Generalisation gap | Status |
|---|---|---|---|
| Logistic Regression | 0.8331 | 0.0155 | Selected — primary model |
| Default Random Forest | 0.8100 | 0.1898 | Rejected — severe overfitting |
| Tuned RF v1 | 0.8376 | 0.0527 | Improved but mild overfitting |
| Tuned RF v2 | 0.8378 | 0.0434 | Converged — 0.0047 below LR |

**Final model: Logistic Regression (AUC 0.8331)**

Two rounds of GridSearchCV tuning (852 total model fits) confirmed 
Random Forest converges at max_depth=10 but only marginally 
outperforms LR by 0.0047 AUC — below the pre-defined 0.01 
stopping criterion. LR was selected for its superior generalisation 
and interpretability.

## Key findings from EDA

- Overall churn rate: 26.6%
- Month-to-month customers churn at 42.7% vs 2.8% on two-year contracts
- Churners average 18 months tenure vs 38 months for retained customers
- Electronic check payment method: 45.3% churn rate
- Fiber optic internet customers: 41.9% churn rate
- Customers without tech support or online security: ~41% churn rate

## Top churn drivers (Random Forest feature importance)

1. tenure — 0.23
2. MonthlyCharges — 0.21
3. Contract_Two year — 0.065
4. InternetService_Fiber optic — 0.048
5. PaymentMethod_Electronic check — 0.042

## At-risk customer profile

Highest churn probability: month-to-month contract + fiber optic 
internet + no online security or tech support + electronic check 
payment + tenure under 12 months + monthly charges above $70.

## Methodology

**Phase 1 — EDA** (01_eda.ipynb)
Exploratory analysis across all 21 features. Identified class 
imbalance (74/26 split), key churn drivers, and multicollinearity 
between TotalCharges and tenure (r=0.83).

**Phase 2 — Feature engineering** (02_feature_engineering.ipynb)
Dropped customerID, TotalCharges (multicollinear), and gender 
(near-zero churn difference). Label encoded 4 binary columns, 
one-hot encoded 10 multi-category columns. StandardScaler applied 
to numeric features. Stratified 80/20 train/test split. 
Final feature set: 28 columns.

**Phase 3 — Modelling** (03_modelling.ipynb)
Trained LR baseline and default RF. Overfitting diagnostic revealed 
RF train/test gap of 0.1898 — severe overfitting from unlimited 
tree depth. Two GridSearchCV tuning passes (852 model fits, 5-fold 
CV) reduced gap to 0.0434 but RF only marginally outperformed LR. 
Parsimony principle applied — LR selected as primary model.

**Phase 4 — Power BI dashboard**
Interactive dashboard showing churn KPIs, risk tier distribution, 
churn by contract type, feature importance, and customer-level 
risk table filterable by risk tier.

## Tech stack

Python · pandas · scikit-learn · matplotlib · seaborn · Power BI

## Project structure

```
churn-prediction/
├── data/
│   ├── telco_churn.csv          # Source: Kaggle IBM Telco dataset
│   └── telco_churn_clean.csv    # Cleaned version output by EDA
├── notebooks/
│   ├── 01_eda.ipynb             # Exploratory data analysis
│   ├── 02_feature_engineering.ipynb
│   └── 03_modelling.ipynb
├── outputs/
│   ├── eda_plots/               # 6 charts from EDA and modelling
│   ├── models/                  # Saved model and scaler files
│   └── powerbi/
│       └── predictions.csv      # LR predictions — feeds dashboard
├── requirements.txt
└── README.md
```

## How to run

```bash
# 1. Clone the repo
git clone https://github.com/YOUR_USERNAME/churn-prediction.git
cd churn-prediction

# 2. Create virtual environment
python -m venv venv
venv\Scripts\activate  # Windows
source venv/bin/activate  # Mac/Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Download dataset
# https://www.kaggle.com/datasets/blastchar/telco-customer-churn
# Save as data/telco_churn.csv

# 5. Run notebooks in order
# notebooks/01_eda.ipynb
# notebooks/02_feature_engineering.ipynb
# notebooks/03_modelling.ipynb
```

## Future improvements

- Test XGBoost and LightGBM — gradient boosted trees often 
  outperform both LR and RF on tabular datasets of this size
- Hyperparameter tuning of Logistic Regression regularisation 
  strength (C parameter)
- SHAP values for individual prediction explanations
- Retrain monthly on fresh customer data with automated pipeline
