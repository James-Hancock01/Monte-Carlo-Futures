import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt


# define the stocks we are interested in
tickers = ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA"]

# collect historical data for the past 5 years
data = yf.download(tickers, period="5y", progress=False, auto_adjust=False)



# handle both multi index and single index dataframes
if isinstance(data.columns, pd.MultiIndex):
    # standard multi level response, use Adj Close prices
    df = data["Adj Close"].dropna(how="any")
else:
    #single level response
    if set(tickers).issubset(set(data.columns)):
        df = data[tickers].dropna(how="any")
    elif "Close" in data.columns:
        df = data["Close"].dropna(how="any")
    else:
        raise ValueError("DataFrame does not contain expected columns.")

# now restrict the historical data for simulation to [-5 years, -1 years]
sim_start_date = df.index[-1] - pd.DateOffset(years=1)
df_sim = df.loc[:sim_start_date]

logr = np.log(df_sim).diff().dropna(how="any")      # log returns
S0 = df_sim.iloc[-1].values.astype(np.float32)        # latest stock prices

# now choose how far into the future we want to simulate
# here we choose 1 year (252 trading days)
# simulate 1000 times, with initial seed 42 for reproducibility
T, steps, paths, seed = 1.0, 252, 1000, 42
dt = T / steps


# using the price history, compute expected annual returns (mu)
# combine annual volatility with stock-stock variance to get annual covariance matrix (sigma)
mu = (logr.mean().values / dt) + .5 * (logr.std(ddof=1).values * np.sqrt(steps))**2
sigma = logr.cov().values * steps   


# now create the random paths
# Image some base set of dice
# Each stock has some dependence on the dice e.g. 20% on dice 1, 50% on dice 2 etc
# where the dependence is drawn from the covariance matrix
# Each stock will then have correlated random walks with each other
rng = np.random.default_rng(seed)
L = np.linalg.cholesky(sigma * dt)   # Cholesky decomposition for correlating random variables
Z = rng.standard_normal((steps, paths, len(S0)))  # standard normal random variables   
Zf = Z.reshape(steps * paths, len(S0)) @ L.T   # correlate the random variables
corr = Zf.reshape(steps, paths, len(S0))



# now calculate the stock price on each day
drift = (mu - 0.5 * np.diag(sigma)) * dt    # deterministic drift component
inc = drift[None, None, :] + corr           # small wiggle based off volatity
logp = np.vstack([np.zeros((1, paths, len(S0))), np.cumsum(inc, axis=0)])


# stack tiny daily returns to get full futures 
assets = S0[None, None, :] * np.exp(logp)   # shape (steps, paths, stocks)

# To form a portfolialio, we need to assign weights to each stock
w = np.repeat(1/len(S0), len(S0))   # equal weights for each stock  
portfolio = (assets * w.reshape(1, 1, -1)).sum(axis=2)   # sum across stocks to get portfolio value


# at the final day collect all the portfolio values
ST = portfolio[-1]
p5, p50, p95 = np.percentile(ST, [5, 50, 95])   # 5th (rough bad case), 50th (median), 95th (strong upside case) percentiles
print(f"Start={np.sum(S0*w):.2f}, 5%={p5:.2f}, median={p50:.2f}, 95%={p95:.2f}")

# now lets gather the actual portfolio values over time
actual_prices = df.loc[df.index > sim_start_date].values.astype(np.float32) # shape (days, stocks)
actual_portfolio = np.sum(actual_prices * w, axis=1)    # shape (days,)

print(actual_portfolio.shape, portfolio.shape)
# now visualise the results
plt.figure(figsize=(10, 6))
for ind, i in enumerate(rng.choice(paths, size=min(200, paths), replace=False)):
    lbl = "Simulated valuations" if ind == 0 else None
    plt.plot(portfolio[:, i], color="tab:blue", alpha=0.4, lw=0.5, label=lbl)
plt.plot(actual_portfolio, color="red", lw=2, label="Actual valuation")
plt.axhline(np.sum(S0 * w), color="black", lw=2, label="Initial valuation", ls="--")
plt.legend(loc="upper left")
plt.title("Simulated Portfolio valuation Over 1 Year")
plt.xlabel("Days"); plt.ylabel("Portfolio Value ($)")
plt.tight_layout(); plt.show()