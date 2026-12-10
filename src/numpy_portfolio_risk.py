import numpy as np

rng = np.random.default_rng(seed=1234)
returns = rng.normal(loc=0.0004, scale=0.015, size=(252,100))

# We select the 5 assets with the highest annualized Sharpe ratio.

risk = 0.03
annualized_average = returns.mean(axis=0)*252
annualized_volatility = returns.std(axis=0, ddof=1)*np.sqrt(252)
sharpe_ratio = (annualized_average-risk)/annualized_volatility
index = np.argsort(sharpe_ratio)[::-1][:5]
top_5 = sharpe_ratio[index]
print(top_5)

# Construct an equal-weighted portfolio using those 5 assets: a weight vector w where each asset has a weight of 20%
# An equal-weighted portfolio assigns the exact same percentage allocation to every holding calculated simply as 1/N for N assets.

submatrix = returns[:,index]
print(submatrix.shape)
w = np.full(5, 0.2)
print(w)

# Let's calculate the annualizaed covariance matrix

cov_matrix = np.cov(submatrix, rowvar=False)*252

# Let's look at the portfolio variance

total_variance = w @cov_matrix @w.T
volatility = np.sqrt(total_variance)
print(f"Our volatility in our new portfolio is {volatility*100: .2f}%")

# Let's if we have reduced the risk with those 5 assets

benefit = np.mean(annualized_volatility[index])-volatility

print(f"IDS of assets: {index}")
print(f"Annualized volatility: {volatility*100: .2f}")
print(f"Average volatility {np.mean(annualized_volatility[index])*100: .2f}")
print(f"Benefit: {benefit*100: .2f}")
print(f"Conclusion: If we invest in a single asset we'll withstand {np.mean(annualized_volatility[index])*100: .2f}% vs the volatility of {volatility*100: .2f}% if we diversify our portfolio into the 5 assets with the best Sharpe ratio. Note: The money is diversified in equal parts")