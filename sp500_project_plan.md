# Monte Carlo Portfolio Risk Simulator + PCA
## Project Plan & Concept Guide — Single Jupyter Notebook

---

## Key Concepts

### Monte Carlo Simulation
A computational technique that uses **repeated random sampling** to obtain numerical results. Instead of solving a problem analytically (which may be impossible for complex systems), you simulate thousands of possible outcomes based on probability distributions and observe the aggregate results.

In finance, Monte Carlo simulation is used to model the uncertainty of future asset prices and portfolio returns. The core idea: if we know the historical distribution of daily returns, we can randomly sample from it thousands of times to simulate possible future paths. The law of large numbers ensures that, with enough simulations, the distribution of outcomes converges to a meaningful estimate of real-world probabilities.

**Why it matters here:** A portfolio's future performance depends on thousands of interacting variables. Monte Carlo lets us ask "what is the probability this portfolio loses more than 15% in a year?" without assuming a simple closed-form distribution.

---

### Principal Component Analysis (PCA)
A **dimensionality reduction** technique that transforms a dataset of correlated variables into a smaller set of uncorrelated variables called **principal components**. Each component captures a decreasing amount of the total variance in the data.

Mathematically, PCA finds the eigenvectors of the covariance matrix of the data. The eigenvector with the largest eigenvalue is the first principal component — the direction of greatest variance.

**Why it matters here:** 10–15 stock return series are highly correlated (they all react to broad market moves). PCA lets us:
- Identify the dominant "market factor" (PC1 usually explains 40–60% of variance)
- Detect anomalous market days that score unusually high on certain components
- Reduce noise before feeding data into other analyses

**PCA implementation steps (mathematically):**

**Step 1 — Standardize Data**
Scale each feature (asset return series) to have zero mean and unit variance. This ensures every asset contributes equally, regardless of its price magnitude or volatility level.
```python
X = returns_df.values
X_std = (X - X.mean(axis=0)) / X.std(axis=0)
```

**Step 2 — Compute Covariance Matrix**
Calculate the covariance matrix to capture the pairwise relationships (co-movements) between all assets. A high covariance between two assets means they tend to move together.
```python
cov_matrix = (1 / (X_std.shape[0] - 1)) * (X_std.T @ X_std)
# Equivalent to: np.cov(X_std.T)
```

**Step 3 — Calculate Eigenvalues & Eigenvectors**
Decompose the covariance matrix to find the directions of maximum variance. Each eigenvector defines a principal component direction; its corresponding eigenvalue tells you how much variance that component explains.
```python
eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)

# Sort by descending eigenvalue (most important component first)
sorted_idx = np.argsort(eigenvalues)[::-1]
eigenvalues  = eigenvalues[sorted_idx]
eigenvectors = eigenvectors[:, sorted_idx]
```

**Step 4 — Select Principal Components**
Choose the top k components that capture a sufficient amount of total variance (typically 80–95%). Discard the rest — they represent noise.
```python
explained_variance_ratio = eigenvalues / eigenvalues.sum()
cumulative_variance      = np.cumsum(explained_variance_ratio)

# Choose k components that explain at least 90% of variance
k = np.argmax(cumulative_variance >= 0.90) + 1
top_eigenvectors = eigenvectors[:, :k]
```

**Step 5 — Transform Dataset**
Project the original standardized data onto the selected principal components. The result is a lower-dimensional representation of the return matrix with noise removed.
```python
principal_components = X_std @ top_eigenvectors
# Shape: (n_days, k) — k is much smaller than n_assets
```

---

### Value at Risk (VaR) and CVaR
- **VaR at 95%**: The maximum loss you would expect to NOT exceed on 95% of trading days. E.g., a daily VaR of -2% means there is only a 5% chance of losing more than 2% in a day.
- **CVaR (Conditional VaR / Expected Shortfall)**: The *average* loss in the worst 5% of scenarios. CVaR is considered more informative than VaR because it describes the severity of tail events, not just their threshold.

---

### The Efficient Frontier (Markowitz)
Harry Markowitz's Modern Portfolio Theory (1952) shows that for any set of assets, there exists a set of portfolios that offer the **maximum return for a given level of risk**. Plotting these portfolios traces out the *efficient frontier* — a curve in return/volatility space. Portfolios below the frontier are suboptimal.

Two special portfolios sit on the frontier:
- **Minimum Variance Portfolio**: Lowest possible volatility
- **Maximum Sharpe Portfolio**: Best risk-adjusted return (Sharpe Ratio = (Return − Risk-free rate) / Volatility)

---

### Log Returns
Instead of simple returns `(P_t - P_{t-1}) / P_{t-1}`, we use **log returns**: `ln(P_t / P_{t-1})`. Log returns are:
- Additive over time (easy to sum for multi-period returns)
- More normally distributed (better for statistical modelling)
- Symmetric (a +10% and -10% are equal magnitude on a log scale)

---

## Notebook Structure

### Cell Block 0 — Setup & Imports
```python
# Standard imports
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import yfinance as yf
import time, timeit
import warnings
warnings.filterwarnings('ignore')

# Notebook display settings
%matplotlib inline
sns.set_theme(style="darkgrid")
np.random.seed(42)
```

---

### Cell Block 1 — Data Acquisition & Cleaning
**Goal:** Pull 10 years of daily closing prices for 12–15 S&P 500 tickers.

Key steps:
- Download data with `yfinance` (2015–2024, ~2,500 trading days)
- Extract `Adj Close` prices into a clean DataFrame
- Handle missing values: forward-fill gaps, drop tickers with >5% missing data
- Require at least 500 cleaned trading days before modelling
- Compute **daily log returns**: `np.log(prices / prices.shift(1)).dropna()`
- Save a summary table: number of trading days, date range, any dropped tickers

Suggested tickers (diversified across sectors):
```
AAPL, MSFT, GOOGL, JPM, JNJ, XOM, AMZN, META, BRK-B, V, UNH, NVDA
```

**Output:** `prices_df`, `returns_df` — the two master DataFrames used everywhere downstream.

---

### Cell Block 2 — Exploratory Data Analysis (EDA)
**Goal:** Understand the data before modelling it.

Plots to produce:
1. **Cumulative return curves** — one line per ticker, normalized to 1.0 at start
2. **30-day rolling volatility** — highlights turbulent periods (COVID crash, 2022 rate hikes)
3. **Correlation heatmap** (Seaborn) — which stocks move together?
4. **Return distribution** — histogram + KDE for each ticker, compare tails to a normal distribution overlay

Key observations to note in markdown cells:
- Which tickers are most/least correlated?
- Do return distributions show fat tails (kurtosis > 3)?

---

### Cell Block 3 — PCA (Implemented from Scratch in NumPy)
**Goal:** Decompose the return matrix into principal components without using sklearn.

Step-by-step implementation:
```
1. Standardize returns: subtract mean, divide by std (per column)
2. Compute covariance matrix: C = (1 / n-1) * X^T @ X
3. Eigendecomposition: eigenvalues, eigenvectors = np.linalg.eigh(C)
4. Sort by descending eigenvalue
5. Project data: principal_components = X @ eigenvectors
```

Plots:
- **Scree plot**: explained variance ratio per component (bar chart + cumulative line)
- **PC1 vs PC2 scatter**: colour-coded by year — do market regimes cluster?
- **Anomaly detection**: flag days where |PC1 score| > 3 standard deviations (major crashes/rallies)

**Test cell:**
```python
# Eigenvectors should be orthonormal: V^T @ V ≈ I
assert np.allclose(eigenvectors.T @ eigenvectors, np.eye(len(eigenvectors)), atol=1e-10)
print("PCA orthogonality test: PASSED")
```

---

### Cell Block 4 — Monte Carlo Simulation
**Goal:** Simulate 10,000 random portfolios and plot the Efficient Frontier.

**Part A — Random Portfolio Sampling:**
```
For each of 10,000 simulations:
  1. Generate random weights: w = np.random.random(n_assets)
  2. Normalise: w = w / w.sum()
  3. Annualised return = 252 * (w @ mean_daily_returns)
  4. Annualised volatility = sqrt(252) * sqrt(w^T @ cov_matrix @ w)
  5. Sharpe ratio = (annualised_return - risk_free_rate) / annualised_volatility
```

**Part B — Efficient Frontier Plot:**
- Scatter plot of 10,000 portfolios coloured by Sharpe ratio
- Mark the **Minimum Variance Portfolio** (star marker)
- Mark the **Maximum Sharpe Portfolio** (star marker)
- Print their exact weights as a table

**Part C — Forward Price Path Simulation:**

Rather than sampling each stock independently, we preserve the **correlation structure** between
assets using a multivariate normal distribution fitted to historical data. Each of the 500 paths
is one independent possible future for the portfolio over the next 252 trading days.

The full data flow is:
```
historical returns (2500 days × 12 assets)
        ↓  fit
multivariate normal distribution (mean vector + covariance matrix)
        ↓  sample
simulated_returns  →  shape (500, 252, 12)
        ↓  @ best_weights
portfolio_daily_returns  →  shape (500, 252)
        ↓  cumprod
portfolio_paths  →  shape (500, 252)
        ↓  plot
fan chart: all paths + median + 5th/95th percentile band
```

**Step 1 — Sample correlated returns for all paths at once:**
```python
mean_returns = returns_df.mean().values        # shape: (n_assets,)
cov_matrix   = returns_df.cov().values         # shape: (n_assets, n_assets)

# Generate 500 paths × 252 days × n_assets returns in a single vectorised call
# Shape: (500, 252, n_assets)
simulated_returns = np.random.multivariate_normal(
    mean=mean_returns,
    cov=cov_matrix,
    size=(500, 252)
)
```

**Step 2 — Collapse to portfolio returns and compound into price paths:**
```python
# Dot-product each day's asset returns against portfolio weights → (500, 252)
portfolio_daily_returns = simulated_returns @ best_weights

# Compound daily returns into cumulative value paths, starting at 1.0
portfolio_paths = np.cumprod(1 + portfolio_daily_returns, axis=1)
# portfolio_paths[i, t] = portfolio value on day t of simulation i
```

**Step 3 — Plot the fan chart:**
```python
fig, ax = plt.subplots(figsize=(12, 6))

for path in portfolio_paths:
    ax.plot(path, color='steelblue', alpha=0.05, linewidth=0.8)

ax.plot(np.median(portfolio_paths, axis=0), color='white',
        linewidth=2, label='Median path')
ax.fill_between(
    range(252),
    np.percentile(portfolio_paths, 5,  axis=0),
    np.percentile(portfolio_paths, 95, axis=0),
    alpha=0.3, color='steelblue', label='5th–95th percentile band'
)
ax.axhline(1.0, color='red', linestyle='--', linewidth=1, label='Starting value')
ax.set_xlabel('Trading Days Forward')
ax.set_ylabel('Portfolio Value (normalised to 1.0)')
ax.set_title('Monte Carlo: 500 Simulated Portfolio Paths (252 Days)')
ax.legend()
plt.tight_layout()
plt.show()
```

The key efficiency point: `np.random.multivariate_normal(..., size=(500, 252))` generates the
entire simulation in a single vectorised call — no Python loops needed. This is exactly what
the benchmark in Cell Block 7 will highlight.

---

### Cell Block 5 — Risk Metrics: VaR & CVaR
**Goal:** Quantify downside risk for the maximum Sharpe portfolio.

Historical method (non-parametric):
```python
portfolio_returns = returns_df @ best_weights
VaR_95 = np.percentile(portfolio_returns, 5)
CVaR_95 = portfolio_returns[portfolio_returns <= VaR_95].mean()
```

Plots:
- **Return histogram** with VaR and CVaR marked as vertical lines
- **Drawdown chart**: cumulative portfolio value with peak-to-trough shading

Report:
```
Daily VaR  (95%): -X.XX%  → on 5% of days, loss exceeds this
Daily CVaR (95%): -X.XX%  → average loss on those worst 5% of days
Max Drawdown:     -XX.XX% → worst peak-to-trough decline
```

---

### Cell Block 6 — Unit Tests
**Goal:** Validate all major computations with `assert` statements (or `pytest` compatible functions).

Tests to include:

| Test | What it checks |
|------|---------------|
| `test_log_returns_shape` | returns_df has no NaN after cleaning |
| `test_pca_orthogonality` | eigenvectors form orthonormal basis |
| `test_pca_variance_sum` | explained variance ratios sum to 1.0 |
| `test_portfolio_weights_sum` | all simulated weight vectors sum to 1 |
| `test_sharpe_positive_vol` | Sharpe ratio undefined when volatility = 0 |
| `test_var_sign` | VaR at 95% is a negative number |
| `test_cvar_leq_var` | CVaR ≤ VaR (CVaR is always worse) |

```python
def run_all_tests():
    test_log_returns_shape()
    test_pca_orthogonality()
    # ... etc
    print("All tests passed ✓")

run_all_tests()
```

---

### Cell Block 7 — Efficiency & Speed Analysis
**Goal:** Demonstrate the performance advantage of vectorised NumPy over pure Python loops.

**Benchmark 1 — Monte Carlo loop vs vectorised:**
```python
import timeit

# Method A: Python loop (simulate portfolios one at a time)
# Method B: Vectorised NumPy (generate all weight matrices at once)

# Measure both over N = [100, 500, 1000, 5000, 10000] simulations
# Plot: execution time vs N for both methods (log-log scale)
```

**Benchmark 2 — Covariance matrix computation vs data size:**
```python
# Vary the number of assets (5, 10, 20, 50)
# Measure np.cov() time for each
# Plot: time vs number of assets
```

**Expected result:** Vectorised NumPy should be 10–100x faster at scale. Document the speedup factor in a markdown cell.

---

### Cell Block 8 — Summary & Conclusions
A final markdown cell summarising:
- Which tickers drove the most portfolio risk (from PCA)?
- What did the efficient frontier reveal about diversification?
- What is the estimated 1-day VaR for the optimal portfolio?
- How fast was the vectorised simulation vs the loop?

---

## Recommended Libraries

| Library | Version | Purpose |
|---------|---------|---------|
| `numpy` | ≥1.24 | PCA, matrix ops, simulation |
| `pandas` | ≥2.0 | Data cleaning, time series |
| `matplotlib` | ≥3.7 | All plots |
| `seaborn` | ≥0.12 | Heatmaps, styled plots |
| `yfinance` | ≥0.2 | Data download |

Install all: `pip install numpy pandas matplotlib seaborn yfinance`

---

## Quick Data Size Guide

| Dataset | Trading Days | Years | Good for |
|---------|-------------|-------|---------|
| My current data | ~200 | ~1 | Prototype only |
| **Minimum required** | **500** | **~2** | Modelling threshold |
| **Recommended** | **~2,500** | **~10** | Full project |
| Extended | ~5,000 | ~20 | Stress-testing PCA |

Fetch command:
```python
tickers = ["AAPL", "MSFT", "GOOGL", "JPM", "JNJ",
           "XOM", "AMZN", "META", "V", "UNH", "NVDA", "BRK-B"]
raw = yf.download(tickers, start="2015-01-01", end="2024-12-31")["Adj Close"]
```
