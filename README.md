# Customer Churn Prediction & Retention Strategy

Predicts which e-commerce customers are likely to churn, finds the main reasons,
groups customers by risk, and estimates the revenue impact of a retention campaign.

## Problem
Keeping an existing customer is much cheaper than getting a new one. The goal is to
find likely churners early so the team can send the right offer.

## Dataset
2,000 customers, 16 columns (age, tenure, total spend, days since last purchase,
loyalty membership, support tickets, etc.). About 15.65% customers churned.

## Approach
1. Data cleaning (missing values, ID column)
2. EDA and churn rate by group
3. Feature engineering (inactive 90+ days flag, new customer flag, risk flag)
4. Models: Logistic Regression, Random Forest, Gradient Boosting (5-fold CV)
5. Feature importance (coefficients, tree importance, permutation importance)
6. Risk segmentation (High / Medium / Low)
7. Business impact estimate

## Key Results
- Customers inactive for 90+ days churn ~2.7x more (23% vs 8.5%)
- Main drivers: recency, loyalty membership, tenure
- ROC-AUC ~0.70 (CV); top 20% risk group captured 37% of churners (1.9x lift)
- With an assumed $10 offer cost and 20% success rate: ~$8,000 revenue protected
  for $4,000 spent (break-even at 10% success rate)

## Limitations
- Offer cost and success rate are assumptions, they need an A/B test
- 90-day cutoff was chosen using the full data
- No time-series data

## Tools
Python, Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn, Jupyter Notebook

## Files
- `01_data_cleaning_eda.ipynb`
- `02_feature_engineering.ipynb`
- `03_modeling_evaluation.ipynb`
- `04_segmentation_business_impact.ipynb`
