#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Dec 20 02:19:56 2026

@author: cotelo
"""

"""Project 2: Efficient Frontier Optimizer. Usage: python frontier.py AAPL MSFT KO JNJ (or: python frontier.py --offline)"""
import os
import sys

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DASH_DIR = os.path.join(ROOT_DIR, "01_sharpe_dashboard")
for p in (ROOT_DIR, DASH_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from tickers import CHILE_CORE
from common import fetch_live, synthetic_prices, resolve_prices
from metrics import daily_returns

RF = 0.04  # PLACEHOLDER annual risk-free rate. Replace from FRED and note the date.
TD = 252


def annualise(r):
    """Annual expected return vector and annual covariance matrix from daily returns."""
    return r.mean() * TD, r.cov() * TD


def stats(w, mu, cov, rf=RF):
    """Return, volatility and Sharpe of one weight vector."""
    ret = float(np.dot(w, mu))
    vol = float(np.sqrt(w @ cov.values @ w))
    sharpe_val = (ret - rf) / vol if vol > 0 else -np.inf
    return ret, vol, sharpe_val


def random_portfolios(mu, cov, rf=RF, n=20000, seed=1):
    """Long-only random weights (uniform on the simplex), scored in one vectorised step."""
    w = np.random.default_rng(seed).dirichlet(np.ones(len(mu)), n)
    ret = w @ mu.values
    vol = np.sqrt(np.einsum("ij,jk,ik->i", w, cov.values, w))
    out = pd.DataFrame(w, columns=mu.index)
    out["Return"] = ret
    out["Vol"] = vol
    out["Sharpe"] = (ret - rf) / vol
    return out


def _solve(objective, k, extra=()):
    cons = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}, *extra]
    res = minimize(
        objective,
        np.full(k, 1.0 / k),
        method="SLSQP",
        bounds=[(0.0, 1.0)] * k,
        constraints=cons,
    )
    if not res.success:
        raise RuntimeError(f"Optimiser failed: {res.message}")
    return res.x


def max_sharpe(mu, cov, rf=RF):
    """The tangency portfolio: weights (long-only, sum to 1) that maximise the Sharpe ratio."""
    return _solve(lambda w: -stats(w, mu, cov, rf)[2], len(mu))


def min_vol(mu, cov):
    """The global minimum-variance portfolio."""
    return _solve(lambda w: float(w @ cov.values @ w), len(mu))


def frontier(mu, cov, points=40):
    """Lowest volatility for each target return between the min-vol portfolio and the best single asset."""
    lo = stats(min_vol(mu, cov), mu, cov)[0]
    hi = float(mu.max())
    rows = []
    for tgt in np.linspace(lo, hi * 0.999, points):
        w = _solve(
            lambda w, t=tgt: float(w @ cov.values @ w),
            len(mu),
            [{"type": "eq", "fun": lambda w, t=tgt: float(np.dot(w, mu.values)) - t}],
        )
        rows.append((tgt, stats(w, mu, cov)[1]))
    return pd.DataFrame(rows, columns=["Return", "Vol"])


def plot(mu, cov, cloud, front, w_ms, w_mv, path="outputs/efficient_frontier.png"):
    fig, ax = plt.subplots(figsize=(9, 5.5))
    sc = ax.scatter(cloud["Vol"], cloud["Return"], c=cloud["Sharpe"], s=4, cmap="viridis", alpha=0.6)
    fig.colorbar(sc, label="Sharpe")
    ax.plot(front["Vol"], front["Return"], "r-", lw=2, label="Efficient frontier (optimiser)")
    for w, lab, m in ((w_ms, "Max Sharpe", "*"), (w_mv, "Min volatility", "D")):
        r, v, _ = stats(w, mu, cov)
        ax.scatter(v, r, marker=m, s=170, c="k", zorder=5, label=lab)
    for t in mu.index:
        ax.annotate(
            t,
            (np.sqrt(cov.loc[t, t]), mu[t]),
            xytext=(4, 4),
            textcoords="offset points",
            fontsize=8,
        )
    ax.scatter(np.sqrt(np.diag(cov)), mu.values, c="white", edgecolors="k", s=40, zorder=4)
    ax.set(
        title="Efficient frontier: 20,000 random portfolios vs optimiser",
        xlabel="Annual volatility",
        ylabel="Annual return",
    )
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    px, tag = resolve_prices(sys.argv, CHILE_CORE, years=5, single_series=False)
    outdir = os.path.join(os.path.dirname(__file__), "outputs" if tag == "synthetic" else f"outputs_{tag}")
    os.makedirs(outdir, exist_ok=True)
    mu, cov = annualise(daily_returns(px))
    cloud = random_portfolios(mu, cov)
    front = frontier(mu, cov)
    w_ms, w_mv = max_sharpe(mu, cov), min_vol(mu, cov)
    best = cloud.loc[cloud["Sharpe"].idxmax()]
    plot(mu, cov, cloud, front, w_ms, w_mv, path=os.path.join(outdir, f"efficient_frontier_{tag}.png"))
    
    pd.options.display.float_format = "{:.3f}".format
    print(
        f"Best of 20,000 random portfolios: Sharpe {best['Sharpe']:.3f} "
        f"(return {best['Return']:.1%}, vol {best['Vol']:.1%})"
    )
    for name, w in (("Optimiser max Sharpe", w_ms), ("Optimiser min volatility", w_mv)):
        r, v, s = stats(w, mu, cov)
        print(f"{name}: Sharpe {s:.3f}, return {r:.1%}, vol {v:.1%}")
        print("  weights:", ", ".join(f"{t} {x:.0%}" for t, x in zip(mu.index, w) if x > 0.005))
    ew = np.full(len(mu), 1.0 / len(mu))
    r, v, s = stats(ew, mu, cov)
    print(f"Equal weight: Sharpe {s:.3f}, return {r:.1%}, vol {v:.1%}")