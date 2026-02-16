# Stock Price Prediction using Machine Learning & Deep Learning

## Project Overview

This project predicts the next day closing price of a stock using:

-   Traditional Machine Learning (XGBoost)
-   Deep Learning (LSTM -- Long Short-Term Memory)

The model is trained on historical stock data downloaded from Yahoo
Finance and applies time-series forecasting techniques.

------------------------------------------------------------------------

## Problem Statement

I aim to:

Predict the next day's closing price of a stock based on historical
price data.

### Type of Problem

Supervised Regression (Time-Series Forecasting)

------------------------------------------------------------------------

## Dataset

**Source:** Yahoo Finance (via yfinance)\
**Stock Used:** AAPL (Apple Inc.)\
**Time Period:** 2015 -- 2024

### Features Used

-   Open\
-   High\
-   Low\
-   Close\
-   Volume

------------------------------------------------------------------------

## Project Pipeline

### 1. Data Collection

-   Downloaded stock data using yfinance\
-   Fixed MultiIndex column issue

### 2. Data Cleaning

-   Sorted data by date\
-   Removed missing values

### 3. Feature Engineering (For ML Model)

-   Moving Average (MA10, MA20)\
-   Daily Returns\
-   RSI (Relative Strength Index)\
-   Lag Feature

### 4. Target Creation

``` python
df['Target'] = df['Close'].shift(-1)
```

Today's features are used to predict tomorrow's closing price.

### 5. Train-Test Split

-   80% Training\
-   20% Testing\
-   No shuffling (Time-series safe)

------------------------------------------------------------------------

## Models Used

### 1. XGBoost Regressor

-   Gradient Boosting algorithm\
-   Handles nonlinear patterns\
-   Feature importance visualization

**Evaluation Metrics:** - RMSE (Root Mean Squared Error)\
- R² Score

------------------------------------------------------------------------

### 2. LSTM (Deep Learning Model)

LSTM is used to capture long-term dependencies in time-series data.

#### Model Architecture

-   LSTM Layer (50 units)
-   Dropout (0.2)
-   LSTM Layer (50 units)
-   Dropout (0.2)
-   Dense Output Layer

#### Training Enhancements

-   MinMaxScaler normalization
-   60-day time window sequences
-   EarlyStopping to prevent overfitting

------------------------------------------------------------------------

## Results

The model successfully predicts stock prices with:

-   Low RMSE
-   High R² score
-   Strong alignment between actual and predicted values

### Visualizations Include

-   Actual vs Predicted price graph
-   Feature importance (XGBoost)

------------------------------------------------------------------------

## Future Prediction

The model can predict:

-   Next day's closing price
-   Extendable to multi-day forecasting

Example:

Predicted Next Day Closing Price: \$189.52

------------------------------------------------------------------------

## Technologies Used

-   Python
-   Pandas
-   NumPy
-   Matplotlib
-   Scikit-learn
-   XGBoost
-   TensorFlow / Keras
-   yfinance

------------------------------------------------------------------------

## Installation

``` bash
pip install yfinance xgboost tensorflow ta scikit-learn matplotlib pandas numpy
```

------------------------------------------------------------------------

## How to Run

1.  Clone the repository\
2.  Open Jupyter Notebook\
3.  Run cells sequentially\
4.  View predictions and visualizations

------------------------------------------------------------------------

## Key Learnings

-   Time-series data must not be shuffled\
-   Feature engineering improves ML performance\
-   LSTM handles sequential patterns better than traditional ML\
-   EarlyStopping improves model generalization

------------------------------------------------------------------------

## Project Structure

    Stock-Price-Prediction/
    │
    ├── Stock Price Prediction.ipynb
    ├── README.md

------------------------------------------------------------------------

## Disclaimer

This project is for educational purposes only.\
Stock market predictions are inherently uncertain and should not be used
for financial decision-making.

------------------------------------------------------------------------

## Author

Kundu Chandrasekhar\
Computer Science Engineering Student\
Passionate about Machine Learning & Deep Learning
