"""
Ticket #08: Efficient Frontier Visualization (Monte Carlo Simulation)

Business Context:
    The Investment Committee liked the numerical results from Ticket #07
    (Equal-Weighted, Min Variance, and Max Sharpe portfolios), but they need
    a clear visual representation to understand the risk-return trade-off
    across the five Spanish blue-chip stocks (SAN.MC, ITX.MC, IBE.MC, TEF.MC, REP.MC).

    Your goal is to simulate thousands of random valid portfolios to map out
    the feasible risk-return space (the Markowitz Bullet) and highlight where
    our three key portfolios sit on the Efficient Frontier.

Constraints (Long-Only, Fully Invested):
    - Every simulated weight vector w must satisfy:
      * 0.0 <= w_i <= 1.0 (no short selling)
      * sum(w) == 1.0 (100% invested)

Requirements:
    1. Constants:
       - TICKERS = ["SAN.MC", "ITX.MC", "IBE.MC", "TEF.MC", "REP.MC"]
       - PERIOD = "3y", TRADING_DAYS = 252, RISK_FREE_RATE = 0.04
       - NUM_PORTFOLIOS = 10_000 (use np.random.seed(42) for reproducibility)
    2. Reuse Ticket #06/#07 data ingestion & cleaning to get:
       - annualized_returns
       - cov_matrix
    3. Reuse Ticket #07 optimization logic to obtain:
       - equal_weights
       - optimal_min_vol_weights
       - optimal_max_sharpe_weights
    4. Run a Monte Carlo simulation of NUM_PORTFOLIOS random portfolios:
       - Generate random non-negative weights and normalize them so they sum to 1.0.
       - Compute Annualized Return, Annualized Volatility, and Sharpe Ratio for each.
    5. Plot the results using matplotlib:
       - Scatter plot of all simulated portfolios:
         * X-axis: Annualized Volatility (%)
         * Y-axis: Annualized Return (%)
         * Color (c=): Sharpe Ratio (add a colorbar labeled "Sharpe Ratio")
       - Overlay the 3 key portfolios with distinct markers/colors and a clear legend:
         * Equal-Weighted (20%)
         * Global Minimum Variance (Min Vol)
         * Maximum Sharpe Ratio (Max Sharpe)
       - Add title, axis labels, grid, and save the figure (e.g., efficient_frontier.png).
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
import matplotlib.pyplot as plt
import yfinance as yf

TICKERS = ["SAN.MC", "ITX.MC", "IBE.MC", "TEF.MC", "REP.MC"]
PERIOD = "3y"
NUM_PORTFOLIOS = 10_000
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
    method='SLSQP',
    bounds=bounds,
    constraints=constraints
    )

optimal_max_sharpe_weights = max_sharpe_result.x

np.random.seed(42)
num_assets = len(TICKERS)

# Empty arrays to store the results
sim_returns = np.zeros(NUM_PORTFOLIOS)
sim_vols = np.zeros(NUM_PORTFOLIOS)
sim_sharpes = np.zeros(NUM_PORTFOLIOS)

for i in range(NUM_PORTFOLIOS):
    w = np.random.random(num_assets)
    w /= np.sum(w)

    ret = w @ annualized_average
    vol = portfolio_volatility(w, cov_matrix)
    sharpe = (ret - RISK_FREE_RATE) / vol

    sim_returns[i] = ret
    sim_vols[i] = vol
    sim_sharpes[i] = sharpe

def get_metrics(weights):
    ret = weights @ annualized_average  # <-- 'weights', no 'w'
    vol = portfolio_volatility(weights, cov_matrix)
    return ret * 100, vol * 100

eq_ret, eq_vol = get_metrics(initial_weights)
min_ret, min_vol = get_metrics(optimal_min_vol_weights)
max_ret, max_vol = get_metrics(optimal_max_sharpe_weights)

# Graphics
plt.figure(figsize=(10, 6))

scatter = plt.scatter(
    sim_vols * 100,
    sim_returns * 100,
    c=sim_sharpes,  # <-- añadir 'c=' para que sea el color
    cmap="viridis",
    alpha=0.6,
    s=12,
)
cbar = plt.colorbar(scatter)
cbar.set_label("Sharpe Ratio")

plt.scatter(eq_vol, eq_ret, color="orange", marker="o", s=180, edgecolors="black", zorder=5, label="Equal-Weighted (20%)")
plt.scatter(min_vol, min_ret, color="red", marker="D", s=180, edgecolors="black", zorder=5, label="Min Volatility")
plt.scatter(max_vol, max_ret, color="gold", marker="*", s=350, edgecolors="black", zorder=5, label="Max Sharpe Ratio")

# 3. Estilo y guardado
plt.title("Efficient Frontier — IBEX 35 Blue-Chip Portfolio (3Y)")
plt.xlabel("Annualized Volatility (%)")
plt.ylabel("Annualized Return (%)")
plt.grid(True, linestyle="--", alpha=0.5)
plt.legend(loc="best")
plt.tight_layout()

plt.savefig("efficient_frontier.png", dpi=150)
plt.show()