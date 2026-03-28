import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import yfinance as yf

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 1. Download gold data
gold = yf.download("GC=F", start="2015-01-01", auto_adjust=False)

if isinstance(gold.columns, pd.MultiIndex):
    gold.columns = gold.columns.get_level_values(0)

gold = gold[["Close"]].copy()
gold.dropna(inplace=True)

# 2. Create features
gold["lag_1"] = gold["Close"].shift(1)
gold["lag_2"] = gold["Close"].shift(2)
gold["lag_3"] = gold["Close"].shift(3)
gold["lag_5"] = gold["Close"].shift(5)
gold["ma_5"] = gold["Close"].rolling(5).mean()
gold["ma_10"] = gold["Close"].rolling(10).mean()
gold["trend"] = np.arange(len(gold))

gold["target"] = gold["Close"].shift(-1)

gold.dropna(inplace=True)

# 3. Features and target
features = ["lag_1", "lag_2", "lag_3", "lag_5", "ma_5", "ma_10", "trend"]

X = gold[features]
y = gold["target"]

# 4. Split
split_index = int(len(gold) * 0.8)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]
y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

# 5. Train model
model = LinearRegression()
model.fit(X_train, y_train)

# 6. Test predictions
test_predictions = model.predict(X_test)

# 7. Metrics
mae = mean_absolute_error(y_test, test_predictions)
rmse = np.sqrt(mean_squared_error(y_test, test_predictions))
r2 = r2_score(y_test, test_predictions)

print("Model Results")
print("MAE:", round(mae, 2))
print("RMSE:", round(rmse, 2))
print("R2:", round(r2, 4))

# -----------------------------
# FUTURE PREDICTION
# -----------------------------
future_days = 10
last_date = gold.index[-1]

recent_closes = gold["Close"].tail(10).tolist()
future_dates = []
future_prices = []

current_trend = int(gold["trend"].iloc[-1])

for i in range(future_days):
    next_date = last_date + pd.offsets.BDay(1)
    current_trend += 1

    lag_1 = recent_closes[-1]
    lag_2 = recent_closes[-2]
    lag_3 = recent_closes[-3]
    lag_5 = recent_closes[-5]
    ma_5 = np.mean(recent_closes[-5:])
    ma_10 = np.mean(recent_closes[-10:])

    future_row = pd.DataFrame([{
        "lag_1": lag_1,
        "lag_2": lag_2,
        "lag_3": lag_3,
        "lag_5": lag_5,
        "ma_5": ma_5,
        "ma_10": ma_10,
        "trend": current_trend
    }])

    predicted_price = model.predict(future_row)[0]

    future_dates.append(next_date)
    future_prices.append(predicted_price)

    recent_closes.append(predicted_price)
    last_date = next_date

print("\nFuture Predictions")
for d, p in zip(future_dates, future_prices):
    print(d.date(), ":", round(p, 2))

# -----------------------------
# SHOW BOTH GRAPHS TOGETHER
# -----------------------------

# Graph 1: Test data
plt.figure(figsize=(12, 6))
plt.plot(y_test.index, y_test.values, label="Actual Test Prices")
plt.plot(y_test.index, test_predictions, label="Predicted Test Prices")
plt.title("Gold Price Prediction on Test Data")
plt.xlabel("Date")
plt.ylabel("Price")
plt.legend()
plt.grid(True)

# Graph 2: Future forecast
plt.figure(figsize=(12, 6))
plt.plot(gold.index[-60:], gold["Close"].tail(60), label="Recent Actual Prices")
plt.plot(future_dates, future_prices, marker="o", label="Future Predicted Prices")
plt.title("Future Gold Price Forecast")
plt.xlabel("Date")
plt.ylabel("Price")
plt.legend()
plt.grid(True)

# Show BOTH at once
plt.show()