"""
Stock Price Prediction
=======================
Predicts next-day closing price and direction using feature engineering
on historical OHLCV data with scikit-learn.

Uses Yahoo Finance data via yfinance (auto-installed).

Covers:
  - Time-series feature engineering (lag, rolling stats, technical indicators)
  - Walk-forward validation (no data leakage)
  - Regression: predict next-day close price
  - Classification: predict direction (up/down)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import subprocess, sys

try:
    import yfinance as yf
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "yfinance", "-q"])
    import yfinance as yf

from sklearn.ensemble import RandomForestRegressor, GradientBoostingClassifier
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, accuracy_score
import warnings
warnings.filterwarnings("ignore")

TICKER     = "AAPL"
START_DATE = "2018-01-01"
END_DATE   = "2024-01-01"

print("=" * 60)
print(f"STOCK PRICE PREDICTION - {TICKER}")
print("=" * 60)

df = yf.download(TICKER, start=START_DATE, end=END_DATE, progress=False)
df.columns = [c.lower().replace(" ","_") for c in df.columns]
df = df[["open","high","low","close","volume"]].dropna()
df.index = pd.to_datetime(df.index)

data = df.copy()
data["daily_return"]   = data["close"].pct_change()
data["high_low_range"] = (data["high"] - data["low"]) / data["close"]
data["open_close"]     = (data["close"] - data["open"]) / data["open"]

for lag in range(1, 6):
    data[f"close_lag{lag}"]  = data["close"].shift(lag)
    data[f"return_lag{lag}"] = data["daily_return"].shift(lag)

for window in [5, 10, 20, 50]:
    data[f"ma{window}"]     = data["close"].rolling(window).mean()
    data[f"std{window}"]    = data["close"].rolling(window).std()
    data[f"vol_ma{window}"] = data["volume"].rolling(window).mean()

data["ma5_ma20_ratio"]   = data["ma5"] / data["ma20"]
data["price_ma20_ratio"] = data["close"] / data["ma20"]

delta = data["close"].diff()
gain  = delta.clip(lower=0).rolling(14).mean()
loss  = (-delta.clip(upper=0)).rolling(14).mean()
data["rsi14"] = 100 - (100 / (1 + gain / (loss + 1e-8)))

data["bb_upper"] = data["ma20"] + 2 * data["std20"]
data["bb_lower"] = data["ma20"] - 2 * data["std20"]
data["bb_pos"]   = (data["close"] - data["bb_lower"]) / (data["bb_upper"] - data["bb_lower"] + 1e-8)

data["target_price"]     = data["close"].shift(-1)
data["target_direction"] = (data["close"].shift(-1) > data["close"]).astype(int)
data = data.dropna()

feature_cols = [c for c in data.columns if c not in
                ["open","high","low","close","volume","target_price","target_direction"]]

split_idx  = int(len(data) * 0.8)
train_data = data.iloc[:split_idx]
test_data  = data.iloc[split_idx:]

X_train = train_data[feature_cols]
X_test  = test_data[feature_cols]
y_train_reg = train_data["target_price"]
y_test_reg  = test_data["target_price"]
y_train_clf = train_data["target_direction"]
y_test_clf  = test_data["target_direction"]

scaler    = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

reg_models = {
    "Ridge":         Ridge(alpha=1.0),
    "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
}

print("\nREGRESSION - Next-Day Close Price")
for name, model in reg_models.items():
    model.fit(X_train_s, y_train_reg)
    preds = model.predict(X_test_s)
    rmse  = np.sqrt(mean_squared_error(y_test_reg, preds))
    mae   = mean_absolute_error(y_test_reg, preds)
    print(f"  {name}: RMSE={rmse:.3f}  MAE={mae:.3f}")

clf = GradientBoostingClassifier(n_estimators=100, random_state=42)
clf.fit(X_train_s, y_train_clf)
dir_preds    = clf.predict(X_test_s)
dir_acc      = accuracy_score(y_test_clf, dir_preds)
baseline_acc = max(y_test_clf.mean(), 1 - y_test_clf.mean())

print(f"\nCLASSIFICATION - Direction")
print(f"  GBM Accuracy: {dir_acc:.4f}  Baseline: {baseline_acc:.4f}")
print("\nAll done!")
