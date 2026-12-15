import pandas as pd
import numpy as np
import yfinance as yf

# We download the closing price of stocks of the tickers S&P, Nasqad, Gold, TLT and Bitcoin

df = yf.download(["SPY", "QQQ", "GLD", "TLT", "BTC-USD"], period="3y", auto_adjust=True)["Close"]

#Compute how much missing data we have for each stocks. Then, we'll clean the dataframe

print(pd.isna(df).sum())

# We'll remove all rows with missing data

df_clean = df.dropna()
print(pd.isna(df_clean).sum())

# We have 0 missing data
# Now, we compute de daily returns

daily_returns = df_clean.pct_change().dropna()
print(daily_returns)

# Transforming de dataframe daily_returns to a numpy

daily_returns = daily_returns.to_numpy()

# We'll construct an equal-weighted portfolio with weight vector w where each asset has a weight of 20%

w = np.full(5, 0.2)

# Let's compute the annualized covariance matrix

print(daily_returns.shape)
cov_matrix = np.cov(daily_returns, rowvar=False)*252

# Compute de volatility of each tickers and the joint volatility
#S&P

s_p = daily_returns[:, 0]
total_variance = [0.2] @ cov_matrix @ [0.2]

total_variance = w @ cov_matrix @ w.T
volatility = np.sqrt(total_variance)
print(f"Our volatility in our portfolio is {volatility*100: .2f}%")