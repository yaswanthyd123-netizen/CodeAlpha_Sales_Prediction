from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parent
df = pd.read_csv(ROOT / "advertising_sales.csv").drop_duplicates()
df = df.dropna(subset=["sales"])
target = "sales"
X, y = df.drop(columns=[target]), df[target]
numeric = ["tv_ad_spend", "social_media_spend", "search_ad_spend",
           "print_ad_spend", "campaign_budget"]
categorical = ["target_segment", "platform"]
preprocessor = ColumnTransformer([
    ("num", Pipeline([("imputer", SimpleImputer(strategy="median")),
                      ("scaler", StandardScaler())]), numeric),
    ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                      ("onehot", OneHotEncoder(handle_unknown="ignore"))]), categorical)
])
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
models = {
    "Linear Regression": Pipeline([("prep", preprocessor), ("model", LinearRegression())]),
    "Random Forest": Pipeline([("prep", preprocessor),
                               ("model", RandomForestRegressor(n_estimators=250, random_state=42))])
}
results = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    metrics = (mean_absolute_error(y_test, pred),
               np.sqrt(mean_squared_error(y_test, pred)), r2_score(y_test, pred))
    results[name] = (model, pred, metrics)
    print(f"\n{name}\nMAE: {metrics[0]:.2f}\nRMSE: {metrics[1]:.2f}\nR2: {metrics[2]:.3f}")

best_name = max(results, key=lambda n: results[n][2][2])
best_model, best_pred, _ = results[best_name]
out = ROOT / "outputs"
out.mkdir(exist_ok=True)
plt.figure(figsize=(7, 5))
plt.scatter(y_test, best_pred, alpha=0.65)
lims = [min(y_test.min(), best_pred.min()), max(y_test.max(), best_pred.max())]
plt.plot(lims, lims, linestyle="--")
plt.xlabel("Actual sales")
plt.ylabel("Predicted sales")
plt.title(f"Actual vs Predicted Sales — {best_name}")
plt.tight_layout()
plt.savefig(out / "actual_vs_predicted_sales.png", dpi=150)
plt.close()

rf = results["Random Forest"][0]
feature_names = rf.named_steps["prep"].get_feature_names_out()
importances = rf.named_steps["model"].feature_importances_
importance = pd.DataFrame({"feature": feature_names, "importance": importances})
importance = importance.sort_values("importance", ascending=False).head(12)
importance.to_csv(out / "feature_importance.csv", index=False)
plt.figure(figsize=(9, 5))
plt.barh(importance["feature"][::-1], importance["importance"][::-1])
plt.xlabel("Importance")
plt.title("Most Influential Features (Random Forest)")
plt.tight_layout()
plt.savefig(out / "feature_importance.png", dpi=150)
print(f"\nBest model by R2: {best_name}")
print(f"Outputs saved in: {out}")
