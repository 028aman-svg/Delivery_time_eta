# Food Delivery Time Predictor

Predicts delivery time (minutes) from partner, order, traffic and weather details.

**Live demo:** add your link here

## Approach
- Cleaned a 45K+ row delivery dataset; built a haversine distance feature
- Compared Linear Regression, Decision Tree, Random Forest and XGBoost
- Tuned XGBoost with RandomizedSearchCV (40 candidates, 3-fold CV)

| Model | Test R² |
|---|---|
| Linear Regression | 0.57 |
| Decision Tree | 0.67 |
| Random Forest | 0.82 |
| XGBoost (tuned) | **0.83** (RMSE 3.9 min) |

## Run locally (Python 3.12)
    pip install -r requirements.txt
    streamlit run app.py
