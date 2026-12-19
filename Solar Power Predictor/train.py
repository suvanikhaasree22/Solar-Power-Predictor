import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

CSV = sys.argv[1] if len(sys.argv) > 1 else "solar_data.csv"
PANEL_AREA_M2, EFFICIENCY, PERF_RATIO = 100, 0.18, 0.75  # example rooftop system

df = pd.read_csv(CSV, parse_dates=["date"], index_col="date").sort_index()

# Features: today's weather, recent irradiance, season. Target: tomorrow's irradiance.
doy = df.index.dayofyear
df["sin_doy"], df["cos_doy"] = np.sin(2 * np.pi * doy / 365), np.cos(2 * np.pi * doy / 365)
for k in (1, 2, 3):
    df[f"irr_lag{k}"] = df["irradiance_kwh_m2"].shift(k)
df["target"] = df["irradiance_kwh_m2"].shift(-1)
df = df.dropna()

features = [c for c in df.columns if c != "target"]
train, test = df[df.index.year < 2024], df[df.index.year >= 2024]  # time-based split
Xtr, ytr, Xte, yte = train[features], train["target"], test[features], test["target"]

models = {
    "Persistence (tomorrow = today)": None,
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1),
}

preds, rows = {}, []
for name, m in models.items():
    p = Xte["irradiance_kwh_m2"].values if m is None else m.fit(Xtr, ytr).predict(Xte)
    preds[name] = p
    rows.append({
        "model": name,
        "MAE": mean_absolute_error(yte, p),
        "RMSE": mean_squared_error(yte, p) ** 0.5,
        "R2": r2_score(yte, p),
    })

results = pd.DataFrame(rows).round(3)
print(results.to_string(index=False))
results.to_csv("results.csv", index=False)
pd.DataFrame({"actual": yte, **{k: v for k, v in preds.items()}}, index=yte.index).to_csv("predictions.csv")

# Convert irradiance (kWh/m2/day) to estimated panel energy (kWh/day)
best = "Random Forest"
kwh = preds[best] * PANEL_AREA_M2 * EFFICIENCY * PERF_RATIO
print(f"\nAvg predicted output: {kwh.mean():.1f} kWh/day ({PANEL_AREA_M2} m2 panels)")

# Plot: actual vs predicted (last 90 days of test set)
n = 90
plt.figure(figsize=(10, 4))
plt.plot(yte.index[-n:], yte.values[-n:], label="Actual")
plt.plot(yte.index[-n:], preds[best][-n:], label=f"Predicted ({best})")
plt.ylabel("Irradiance (kWh/m²/day)")
plt.title("Next-day solar irradiance forecast")
plt.legend()
plt.tight_layout()
plt.savefig("forecast.png", dpi=150)

# Feature importance
imp = pd.Series(models[best].feature_importances_, index=features).sort_values()
imp.to_csv("importance.csv", header=["importance"])
imp.plot.barh(figsize=(6, 4), title="Feature importance")
plt.tight_layout()
plt.savefig("importance.png", dpi=150)
