import pandas as pd
import numpy as np
import yfinance as yf

"""
Ticket #06: Spanish Equities Performance & Risk-Adjusted Metrics

Business Context:
    The Investment Committee is evaluating an equal-weighted portfolio across
    five major Spanish blue-chip stocks over the past 3 years:
        - SAN.MC (Banco Santander - Banking)
        - ITX.MC (Inditex - Retail)
        - IBE.MC (Iberdrola - Utilities/Energy)
        - TEF.MC (Telefónica - Telecom)
        - REP.MC (Repsol - Oil & Gas)

    Volatility alone is not enough to approve the strategy. Before optimizing
    the portfolio weights, the committee needs to know:
        1. How much return each asset and the portfolio generate annually.
        2. Whether that return compensates for the risk taken (Sharpe Ratio).
        3. The worst historical peak-to-trough drop (Maximum Drawdown).

Requirements:
    1. Constants: TICKERS, PERIOD = "3y", TRADING_DAYS = 252, RISK_FREE_RATE = 0.04
    2. Compute annualized mean return (individual & joint portfolio).
    3. Compute annualized volatility (individual & joint portfolio via w^T @ Sigma @ w).
    4. Compute Sharpe Ratio: (annual_return - RISK_FREE_RATE) / volatility.
    5. Compute Maximum Drawdown (MDD) using cumprod(), cummax(), and min().
    6. Print the exact date range, total trading days, and a clean summary
       comparing all metrics (formatted to 2 decimal places).
"""

TICKERS = ["SAN.MC", "ITX.MC", "IBE.MC", "TEF.MC", "REP.MC"]
PERIOD = "3y"
TRADING_DAYS = 252
RISK_FREE_RATE = 0.04

df = yf.download(TICKERS, period=PERIOD, auto_adjust=True)["Close"]
print(df.head())

# Let's clean the dataframe

df_clean = df.dropna()
print(pd.isna(df).sum())

# We'll construct the equal-weighted portfolio 

w = np.full(len(TICKERS), 1/len(TICKERS))
daily_returns = df_clean.pct_change().dropna()
returns_matrix = daily_returns.to_numpy()
cov_matrix = np.cov(returns_matrix, rowvar=False) * TRADING_DAYS

# Let's see the joint volatility

total_variance = w.T @ cov_matrix @ w
volatility = np.sqrt(total_variance)
print("--- VOLATILITY ---")
print(f"The volatility of the equal-weighted portfolio is {volatility * 100: .2f}%")

# Now, we'll see the volatility of each stock

individual_vol = daily_returns.std(axis=0, ddof=1) * np.sqrt(TRADING_DAYS)
for ticker, vol in zip(daily_returns.columns, individual_vol):
    print(f"{ticker}: {vol * 100: .2f}%")
print(f"Mean volatility: {individual_vol.mean() * 100: .2f}%")

# Compute Sharpe Ratio

print("--- SHARPE RATIO ---")
annualized_average = returns_matrix.mean(axis=0) * TRADING_DAYS
sharpe_ratio = (annualized_average - RISK_FREE_RATE)/individual_vol
for ticker, sr in zip(daily_returns.columns, sharpe_ratio):
    print(f"{ticker}: {sr:.2f}")

portfolio_return = w @ annualized_average
print (f"Ratio Sharpe for equal-weighted portfolio: {(portfolio_return - RISK_FREE_RATE)/volatility}")

# Compute Maximum Drawdown

cummulative_returns = (1 + daily_returns).cumprod(axis=0)
running_max = cummulative_returns.cummax()
drawdowns = (cummulative_returns - running_max) / running_max
mdd = drawdowns.min()
print("--- MAXIMUM DRAWDOWN ----")
for ticker, ratio in zip(daily_returns.columns, mdd):
    print(f"{ticker} MDD: {ratio * 100: .2f}%")

# Portfolio MDD

portfolio_daily_returns = daily_returns @ w
portfolio_cum_returns = (1 + portfolio_daily_returns).cumprod()
portfolio_running_max = portfolio_cum_returns.cummax()
portfolio_drawdowns = (portfolio_cum_returns - portfolio_running_max) / portfolio_running_max
portfolio_mdd = portfolio_drawdowns.min()
print(f"Portfolio MDD: {portfolio_mdd * 100: .2f}%")

print(f"Range date: {daily_returns.index.min().date()} - {daily_returns.index.max().date()}"
    f"\nTrading days: {len(daily_returns)}")