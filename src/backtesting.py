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
- TICKERS = ["SAN.MC", "ITX.MC", "IBE.MC", "FER.MC", "REP.MC"]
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
import matplotlib.pyplot as plt

TICKERS = ["SAN.MC", "ITX.MC", "IBE.MC", "FER.MC", "REP.MC"]
BENCHMARK = "^IBEX"
PERIOD = "3y"
TRADING_DAYS = 252
RISK_FREE_RATE = 0.04
INITIAL_CAPITAL = 10_000

# Download and align stock & benchmark data
df = yf.download(TICKERS, period=PERIOD, auto_adjust=True)["Close"]
df_clean = df.dropna()
daily_returns = df_clean.pct_change().dropna()

benchmark_prices = yf.download(BENCHMARK, period=PERIOD, auto_adjust=True)["Close"].squeeze("columns")
benchmark_returns = benchmark_prices.pct_change().dropna()

common_dates = daily_returns.index.intersection(benchmark_returns.index)
daily_returns = daily_returns.loc[common_dates]
benchmark_returns = benchmark_returns.loc[common_dates]

returns_matrix = daily_returns.to_numpy()
cov_matrix = np.cov(returns_matrix, rowvar=False) * TRADING_DAYS
annualized_average = returns_matrix.mean(axis=0) * TRADING_DAYS

# Objective functions
def portfolio_volatility(weights, cov_matrix):
    return np.sqrt(weights.T @ cov_matrix @ weights)

def negative_sharpe_ratio(weights, annual_return, cov_matrix, risk_free_rate):
    port_return = weights @ annual_return
    port_vol = portfolio_volatility(weights, cov_matrix)
    return -(port_return - risk_free_rate) / port_vol

# Constraints & optimization
num_assets = len(df_clean.columns)
equal_weights = np.full(num_assets, 1 / num_assets)
bounds = tuple((0.0, 1.0) for _ in range(num_assets))
constraints = ({"type": "eq", "fun": lambda w: np.sum(w) - 1.0},)

min_vol_result = minimize(
    portfolio_volatility,
    equal_weights,
    args=(cov_matrix,),
    method="SLSQP",
    bounds=bounds,
    constraints=constraints,
)
optimal_min_vol_weights = min_vol_result.x

max_sharpe_result = minimize(
    negative_sharpe_ratio,
    equal_weights,
    args=(annualized_average, cov_matrix, RISK_FREE_RATE),
    method="SLSQP",
    bounds=bounds,
    constraints=constraints,
)
optimal_max_sharpe_weights = max_sharpe_result.x

# Daily portfolio returns & cumulative wealth
eq_daily = pd.Series(returns_matrix @ equal_weights, index=daily_returns.index)
min_vol_daily = pd.Series(returns_matrix @ optimal_min_vol_weights, index=daily_returns.index)
max_sharpe_daily = pd.Series(returns_matrix @ optimal_max_sharpe_weights, index=daily_returns.index)

eq_wealth = INITIAL_CAPITAL * (1 + eq_daily).cumprod()
min_vol_wealth = INITIAL_CAPITAL * (1 + min_vol_daily).cumprod()
max_sharpe_wealth = INITIAL_CAPITAL * (1 + max_sharpe_daily).cumprod()
bench_wealth = INITIAL_CAPITAL * (1 + benchmark_returns).cumprod()

# Drawdown calculations
def calc_drawdown(wealth_series):
    running_max = wealth_series.cummax()
    return (wealth_series - running_max) / running_max

def max_drawdown(wealth_series):
    return calc_drawdown(wealth_series).min()

# Portfolio summary
portfolios = {
    "Equal Weighted": eq_wealth,
    "Min Volatility": min_vol_wealth,
    "Max Sharpe Ratio": max_sharpe_wealth,
    "IBEX-35": bench_wealth,
}

summary_rows = []
for name, wealth in portfolios.items():
    final_value = wealth.iloc[-1]
    total_return = ((final_value - INITIAL_CAPITAL) / INITIAL_CAPITAL) * 100
    mdd = max_drawdown(wealth) * 100
    summary_rows.append({
        "Strategy": name,
        "Final Value (€)": f"{final_value:,.2f}",
        "Total Return (%)": f"{total_return:+.2f}%",
        "Max Drawdown (%)": f"{mdd:.2f}%",
    })

summary_df = pd.DataFrame(summary_rows)
print(summary_df.to_string(index=False))

# Plot results (single shared legend in ax1)
fig, (ax1, ax2) = plt.subplots(
    2, 1,
    figsize=(12, 8),
    sharex=True,
    gridspec_kw={"height_ratios": [2, 1]},
)

for name, wealth in portfolios.items():
    is_benchmark = (name == "IBEX-35")
    style = "--" if is_benchmark else "-"
    width = 1.8 if is_benchmark else 2.0

    (line,) = ax1.plot(wealth.index, wealth, label=name, linestyle=style, linewidth=width)
    color = line.get_color()

    dd_pct = calc_drawdown(wealth) * 100
    ax2.plot(dd_pct.index, dd_pct, color=color, linestyle=style, linewidth=1.4)
    ax2.fill_between(dd_pct.index, dd_pct, 0, color=color, alpha=0.08)

ax1.axhline(INITIAL_CAPITAL, color="gray", linestyle=":", linewidth=1)
ax1.set_title("Portfolio Backtest vs IBEX-35 (Initial Capital: €10,000)")
ax1.set_ylabel("Portfolio Value (€)")
ax1.legend()
ax1.grid(True, alpha=0.3)

ax2.axhline(0, color="gray", linewidth=0.8)
ax2.set_title("Drawdown Over Time")
ax2.set_ylabel("Drawdown (%)")
ax2.set_xlabel("Date")
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("backtest_results.png", dpi=150)
plt.show()