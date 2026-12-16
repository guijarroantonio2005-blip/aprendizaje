import pandas as pd
import numpy as np
import yfinance as yf

# We download the closing price of stocks of the tickers S&P, Nasdaq, Gold, TLT and Bitcoin

TICKERS = ["SPY", "QQQ", "GLD", "TLT", "BTC-USD"]
PERIOD = "3y"
TRADING_DAYS = 252
df = yf.download(TICKERS, period=PERIOD, auto_adjust=True)["Close"]

# Compute how much missing data we have for each stocks. Then, we'll clean the dataframe

print(pd.isna(df).sum())

# We'll remove all rows with missing data

df_clean = df.dropna()
print(pd.isna(df_clean).sum())

# We have 0 missing data
# Now, we compute the daily returns

daily_returns = df_clean.pct_change().dropna()
print(daily_returns.head())

# Transforming the dataframe daily_returns to a numpy

returns_matrix = daily_returns.to_numpy()

# We'll construct an equal-weighted portfolio with weight vector w where each asset has a weight of 20%

w = np.full(len(TICKERS), 1 / len(TICKERS))

# Let's compute the annualized covariance matrix

print(daily_returns.shape)
cov_matrix = np.cov(returns_matrix, rowvar=False) * TRADING_DAYS

# Compute the joint volatility

total_variance = w @ cov_matrix @ w.T
volatility = np.sqrt(total_variance)
print(f"Joint volatility {volatility * 100: .2f}%")

# Compute the volatility of each ticker
print("Individual volatility")
individual_vol = daily_returns.std(axis=0, ddof=1) * np.sqrt(TRADING_DAYS)
for ticker, vol in zip(daily_returns.columns, individual_vol):
    print(f"{ticker}: {vol*100: .2f}%")

print(f"Range date: {daily_returns.index.min().date()} - {daily_returns.index.max().date()}"
    f"\nIndividual volatility mean: {individual_vol.mean() * 100: .2f}%"
    f"\nBenefit: {(individual_vol.mean() - volatility) * 100: .2f}%")
