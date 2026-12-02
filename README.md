# S&P 500 Daily Movement Prediction using a Random Forest Classifier

This project is a Python script that uses a machine learning model to predict whether the S&P 500 index (`^GSPC`) will close higher on the next trading day compared to the current day. It fetches historical data, engineers predictive features, and employs a robust backtesting strategy to evaluate the model's performance.


## Overview

The primary goal of this project is to build a classification model that predicts the direction of the S&P 500 index for the next day. The prediction is binary:
- `1`: The market will go **up** (tomorrow's closing price > today's closing price).
- `0`: The market will go **down or stay the same** (tomorrow's closing price <= today's closing price).

The script follows a systematic process of data preparation, feature creation, and model evaluation using a time-series-aware backtesting method to ensure the model is not learning from future data.

## Methodology

The project is broken down into several key steps:

### 1. Data Acquisition
- Historical daily price data for the S&P 500 index (`^GSPC`) is downloaded using the `yfinance` library.
- The data is filtered to start from January 1, 1990, to focus on the modern market era.
- Unnecessary columns like `Dividends` and `Stock Splits` are removed.

### 2. Target Definition
- A `Target` column is created to serve as the label for our supervised learning model.
- It is set to `1` if the next day's `Close` price is higher than the current day's `Close` price, and `0` otherwise.

### 3. Feature Engineering
To provide the model with more context than just the basic Open, High, Low, Close, and Volume (OHLCV) data, several new predictors are engineered. These features are based on historical trends over various time horizons (2, 5, 60, 250, and 1000 trading days).

- **Price Ratios (`Close_Ratio_*`)**: The ratio of the current closing price to the rolling average closing price over a given horizon. This indicates how the current price compares to its recent trend.
- **Trend Indicators (`Trend_*`)**: The sum of the `Target` variable over the past number of days in a given horizon. This counts how many days the market went up in the recent past, providing a measure of market momentum.

### 4. Backtesting
A simple train-test split is insufficient for time-series data because it can lead to lookahead bias. Instead, a more robust backtesting function is implemented:
- The model is trained on an initial block of data (e.g., the first 2500 days).
- It makes predictions on the next block of data (e.g., the next 250 days).
- The training window is then expanded to include the data that was just tested, and the process repeats.
- This chronological approach simulates how the model would perform in real-time, training only on past data to predict the future.

### 5. Model and Prediction
- A `RandomForestClassifier` from `scikit-learn` is used as the predictive model.
- To improve the quality of "buy" signals, a custom prediction threshold is used. Instead of predicting "up" when the probability is > 50%, the model only predicts "up" if its confidence is **60% or greater**. This aims to increase precision, meaning that when the model does predict a rise, it is more likely to be correct.

## Results

After running the backtest on data from 1993 to 2025 with the engineered features, the model achieved a **precision score of approximately 0.575 (57.5%)**.

- **What does this mean?** When the model predicts that the market will go up tomorrow, it is correct about 57.5% of the time.
- **Why is this significant?** Historically, the S&P 500 has a slight upward bias, closing higher about 53.7% of the time in our dataset. Our model's precision of 57.5% demonstrates a modest but clear improvement over random chance or simply guessing "up" every day.
- **Trade-off:** By setting a high confidence threshold (60%), the model makes fewer "up" predictions but ensures the ones it does make are of higher quality. In the final backtest, it predicted an "up" day only 871 times versus 4627 "down" day predictions.

## Project structure

```
.
└── notebooks/
    └── sp500_movement_prediction.ipynb   # Data acquisition, feature engineering, backtesting, model
```

## Requirements

You will need Python 3 and the following libraries. You can install them using pip:

```bash
pip install yfinance scikit-learn pandas matplotlib
```

## How to Run

1.  Install the requirements above.
2.  Make sure you have an active internet connection to download the data from Yahoo Finance.
3.  Open `notebooks/sp500_movement_prediction.ipynb` and run the cells in order.

## Disclaimer

**This project is for educational purposes only and should not be considered financial advice.** Stock market prediction is inherently complex and risky. The model's past performance is not indicative of future results. Do not use this code for making real investment decisions.

## Author

Built by [Khutso Sentsho](https://github.com/everybdyhateschrisss) - data engineer and consultant.
