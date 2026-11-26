# Task 4 — Sales Prediction using Python

A regression project to estimate sales from advertising spend, target segment, platform and campaign budget.

## Included data — please read
`advertising_sales.csv` is a **synthetic demonstration dataset** generated for this project. It is not actual company campaign data. Replace it with the assigned dataset before making business claims. Keep `sales` as the target or update the target setting in `main.py`.

## What it does
- Cleans the dataset and checks summary statistics.
- Encodes platform and target segment categories.
- Trains Linear Regression and Random Forest regressors.
- Evaluates predictions using MAE, RMSE and R².
- Shows feature importance for the Random Forest model and saves charts.

## Run
```bash
python -m pip install -r requirements.txt
python main.py
```
