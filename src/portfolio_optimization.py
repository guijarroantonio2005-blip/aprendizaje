from scipy.optimize import minimize
import numpy as np
import pandas as pd
import yfinance as yf

"""
Ticket #07: Portfolio Optimization (Markowitz & Efficient Frontier)

Business Context:
    The Investment Committee has reviewed the equal-weighted portfolio (20% each)
    across the five Spanish blue-chip stocks (SAN.MC, ITX.MC, IBE.MC, TEF.MC, REP.MC).
    Now they want to move beyond arbitrary equal weights and mathematically
    optimize the allocation vector w to find:
        1. The Global Minimum Variance Portfolio (lowest possible volatility).
        2. The Maximum Sharpe Ratio Portfolio (highest risk-adjusted return).

Constraints (Long-Only, Fully Invested):
    - Sum of weights must equal 1.0 (sum(w) == 1)
    - No short selling allowed (0.0 <= w_i <= 1.0 for every asset)

Requirements:
    1. Constants: TICKERS, PERIOD = "3y", TRADING_DAYS = 252, RISK_FREE_RATE = 0.04
    2. Reuse Ticket #06 data ingestion & cleaning to get annualized_returns and cov_matrix.
    3. Define reusable helper functions:
        - portfolio_volatility(weights, cov_matrix)
        - negative_sharpe_ratio(weights, annualized_returns, cov_matrix, risk_free_rate)
    4. Use scipy.optimize.minimize (method="SLSQP") to solve both optimization problems.
    5. Print a clean side-by-side comparison of Equal-Weighted vs. Min Variance vs.
       Max Sharpe: optimal weights (%), Return (%), Volatility (%), and Sharpe Ratio.
"""


TICKERS = ["SAN.MC", "ITX.MC", "IBE.MC", "TEF.MC", "REP.MC"]
PERIOD = "3y"
TRADING_DAYS = 252
RISK_FREE_RATE = 0.04

df = yf.download(TICKERS, period=PERIOD, auto_adjust=True)["Close"]
df_clean = df.dropna()
w = np.full(len(TICKERS), 1/len(TICKERS))
daily_returns = df_clean.pct_change().dropna()
returns_matrix = daily_returns.to_numpy()
cov_matrix = np.cov(returns_matrix, rowvar=False) * TRADING_DAYS
annualized_average = returns_matrix.mean(axis=0) * TRADING_DAYS
portfolio_return = w @ annualized_average

# Objetive functions

def portfolio_volatility(weights, cov_matrix):
    return np.sqrt(w @ cov_matrix)

def negative_sharpe_ratio(weights, annual_return, cov_matrix, risk_free_rate):
    port_return = weights @ annual_return
    port_vol = portfolio_volatility(weights, cov_matrix)
    return -(port_return - risk_free_rate) / port_vol


# Constraints

num_assets = len(TICKERS)
initial_weights = np.full(len(TICKERS), 1/len(TICKERS))
bounds = tuple((0.0, 1.0) for _ in range(num_assets))
constraints = ({"type": "eq", "fun": lambda w: np.sum(w) - 1.0},) # It's a tuple, thaks to the final comma

min_vol_results = minimize(
    portfolio_return,
    initial_weights,
    args=(cov_matrix),
    method="SLSQP",
    bounds=bounds,
    constraints=constraints
)
optimal_min_vol_weights = min_vol_results