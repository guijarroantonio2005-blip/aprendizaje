import numpy as np

rng = np.random.default_rng(seed=1234)
returns = rng.normal(loc=0.0004, scale=0.015, size=(252, 100))

#we will calculate the Sharpe ratio that is a finanical metric how much extra return an investment delivers for each unit of risk it take on

#Sharpe Ratio = (Investment return - Risk Free Rate)/(Standard Deviation)

#Let Risk-Free Rate = 3%

risk = 0.03
annualized_average = returns.mean(axis=0)*252
annualized_volatility = returns.std(axis=0, ddof=1)*np.sqrt(252)
sharpe_ratio = (annualized_average - risk)/annualized_volatility

#Let's see wich assets have a better ratio

index = np.argsort(sharpe_ratio)[::-1][:5]
print(f"The 5 assets with the best Sharpe ratio were {index}")
print(f"And their ratios were {sharpe_ratio[index]}, respectively")