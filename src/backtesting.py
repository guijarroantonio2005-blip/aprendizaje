"""
Ticket #09: Historical Backtesting & Maximum Drawdown vs. IBEX 35

Business Context:
    After reviewing the Efficient Frontier visualization (Ticket #08), the
    Investment Committee wants to see how our three portfolios would have
    actually performed in real life over the past 3 years compared to the
    Spanish benchmark index (IBEX 35).

    Specifically, they need to understand not just how much money a 10,000 EUR
    investment would have grown into, but also the worst peak-to-trough drop
    (Maximum Drawdown) an investor would have had to endure.

Constants:
    - TICKERS = ["SAN.MC", "ITX.MC", "IBE.MC", "TEF.MC", "REP.MC"]
    - BENCHMARK = "^IBEX"
    - PERIOD = "3y", TRADING_DAYS = 252, RISK_FREE_RATE = 0.04
    - INITIAL_CAPITAL = 10_000  # EUR

Requirements:
1. Reuse Ticket #06/#07 data ingestion and optimization logic to obtain:
    - daily_returns (for the 5 stocks)
    - equal_weights
    - optimal_min_vol_weights
    - optimal_max_sharpe_weights
2. Download the benchmark (^IBEX) closing prices for the same PERIOD and
   compute its daily returns. Align dates with the stocks using .dropna()
   or .reindex() so all series share the exact same trading days.
3. Compute daily portfolio returns for each strategy:
    - Hint: portfolio_daily_returns = returns_matrix @ weights
4. Compute Cumulative Wealth (equity curve) starting at INITIAL_CAPITAL:
    - Formula: wealth = INITIAL_CAPITAL * (1 + daily_returns).cumprod()
5. Implement a function `max_drawdown(wealth_series)` that calculates the
   Maximum Drawdown (%):
    - running_max = wealth_series.cummax()
    - drawdown = (wealth_series - running_max) / running_max
    - max_dd = drawdown.min()  # negative percentage, e.g. -0.185 = -18.5%
6. Print a clean summary table showing for all 4 series
   (Equal-Weighted, Min Vol, Max Sharpe, IBEX 35):
    - Final Portfolio Value (EUR)
    - Total Return (%)
    - Maximum Drawdown (%)
7. Plot a 2-panel matplotlib figure (saved as backtest_results.png):
    - Top subplot: Cumulative Wealth evolution (EUR) of the 3 portfolios + ^IBEX.
    - Bottom subplot: Drawdown (%) over time (underwater chart) to visualize
      when the worst drops happened.
    - Include title, axis labels, legend, and grid.
"""

import pandas as pd
import numpy as np
import yfinance as yf
from scipy.optimize import minimize


TICKERS = ["SAN.MC", "ITX.MC", "IBE.MC", "TEF.MC", "REP.MC"]
PERIOD = "3y"
TRADING_DAYS = 252
RISK_FREE_RATE = 0.04
INITIAL_CAPITAL = 10_000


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
    return np.sqrt(weights.T @ cov_matrix @ weights)

def negative_sharpe_ratio(weights, annual_return, cov_matrix, risk_free_rate):
    port_return = weights @ annual_return
    port_vol = portfolio_volatility(weights, cov_matrix)
    return -(port_return - risk_free_rate) / port_vol


# Constraints

num_assets = len(df_clean.columns)
initial_weights = np.full(len(df_clean.columns), 1/len(df_clean.columns))
bounds = tuple((0.0, 1.0) for _ in range(num_assets))
constraints = ({"type": "eq", "fun": lambda w: np.sum(w) - 1.0},) # It's a tuple, thaks to the final comma

min_vol_results = minimize(
    portfolio_volatility,
    initial_weights,
    args=(cov_matrix,),
    method="SLSQP",
    bounds=bounds,
    constraints=constraints
)
optimal_min_vol_weights = min_vol_results.x

max_sharpe_result = minimize(
    negative_sharpe_ratio,
    initial_weights,
    args=(annualized_average, cov_matrix, RISK_FREE_RATE),
    bounds=bounds,
    constraints=constraints
    )

optimal_max_sharpe_weights = max_sharpe_result.x

# Let's download benchmark

BENCHMARK = "^IBEX"

benchmark_prices = yf.download(BENCHMARK, period=PERIOD, auto_adjust=True)["Close"]
benchmark_returns = benchmark_prices.pct_change().dropna()
benchmark_returns = benchmark_returns.reindex(daily_returns.index).dropna()
