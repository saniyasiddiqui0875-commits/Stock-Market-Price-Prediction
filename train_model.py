import pandas as pd
import numpy as np
import yfinance as yf

import joblib

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

stock = yf.download("AAPL", period = "5y")

stock.columns = stock.columns.droplevel(1)

stock.to_csv("data/stock_data.csv")

print("Dataset download successfully!")

stock["MA20"] = stock["Close"].rolling(window=20).mean()
stock["MA50"] = stock["Close"].rolling(window=50).mean()

stock.dropna(inplace=True)

stock.to_csv("data/stock_data.csv", index=True)

print("Data cleaned successfully!!")

X = stock[["Open", "High", "Low", "Volume", "MA20", "MA50"]]
y = stock["Close"]

split_index = int(len(stock) * 0.8)

X_train = X[:split_index]
X_test = X[split_index:]

y_train = y[:split_index]
y_test = y[split_index:]

print("Data split completed!")

model = LinearRegression()
model.fit(X_train, y_train)

print("Model trained succesfully!")

y_pred = model.predict(X_test)

# Save Actual vs Predicted values
results = pd.DataFrame({
    "Actual": y_test,
    "Predicted": y_pred
})

results.to_csv("data/predictions.csv", index=False)

print("Predictions saved successfully!")


# Model Evaluation
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\nModel Performance")
print("-" * 30)
print(f"MAE      : {mae:.2f}")
print(f"MSE      : {mse:.2f}")
print(f"RMSE     : {rmse:.2f}")
print(f"R2 Score : {r2:.4f}")

joblib.dump(model, "stock_model.pkl")

print("n\Model saved successfully as 'stock-model.pkl")