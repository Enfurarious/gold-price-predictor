# Gold Price Predictor

This project uses Python and machine learning to predict gold prices using historical market data from Yahoo Finance.

## What it does
- Downloads historical gold price data
- Creates lag and moving average features
- Trains a linear regression model
- Evaluates the model using MAE, RMSE, and R2
- Forecasts future gold prices
- Displays charts for test predictions and future forecasts

## Tools Used
- Python
- pandas
- numpy
- matplotlib
- yfinance
- scikit-learn

## How to Run

1. Install the required libraries:
   pip install -r requirements.txt

2. Run the program:
   python gold_price_predictor.py