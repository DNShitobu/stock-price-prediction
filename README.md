# Stock Price Prediction

Time-series ML project predicting Apple (AAPL) next-day closing price and direction using feature engineering and walk-forward validation.

## Overview
- Dataset: AAPL historical OHLCV via yfinance (2018-2024)
- Framework: scikit-learn
- Models: Ridge, Random Forest (regression) + Gradient Boosting (direction)

## Getting Started
```bash
pip install -r requirements.txt
python stock_price_prediction.py
```

## What the Script Does
1. Downloads 6 years of AAPL OHLCV data via yfinance
2. Feature engineering: lags (1-5 days), rolling MA/std, RSI-14, Bollinger Band position
3. Walk-forward split (train on first 80%, test on remaining 20%)
4. Regression: next-day close price
5. Classification: direction up/down vs majority baseline

## Disclaimer
Educational project only. Do not use for financial decisions.

## Key Concepts
- Time-series feature engineering (lags, rolling statistics)
- Technical indicators (RSI, Bollinger Bands)
- Walk-forward validation to prevent data leakage
- Naive baseline comparison
