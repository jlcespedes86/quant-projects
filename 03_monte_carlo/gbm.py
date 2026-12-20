#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Dec 20 02:24:31 2026

@author: cotelo
"""

"""Project 3: Monte Carlo Price Simulator (Geometric Brownian Motion). Usage: python gbm.py AAPL (or: python gbm.py --offline)"""
import os
import sys

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from common import fetch_live, synthetic_prices, resolve_prices

TD = 252


def estimate(prices):
    """Annual drift mu and volatility sigma from log returns."""
    lr = np.log(prices / prices.shift(1)).dropna()
    sigma = float(lr.std(ddof=1) * np.sqrt(TD))
    mu = float(lr.mean() * TD + 0.5 * sigma**2)
    return mu, sigma


def simulate(s0, mu, sigma, days, n_paths, seed=None):
    """All paths at once: returns shape (n_paths, days + 1) with s0 as column 0."""
    dt = 1.0 / TD
    z = np.random.default_rng(seed).standard_normal((n_paths, days))
    steps = (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * z
    paths = float(s0) * np.exp(np.cumsum(steps, axis=1))
    return np.hstack([np.full((n_paths, 1), float(s0)), paths])


def bands(paths, q=(5, 50, 95)):
    """Percentile across paths at every day. Rows follow q."""
    return np.percentile(paths, q, axis=0)


def summary(paths, s0):
    end = paths[:, -1]
    return {
        "Start price": float(s0),
        "5th pct": float(np.percentile(end, 5)),
        "Median": float(np.median(end)),
        "Mean": float(end.mean()),
        "95th pct": float(np.percentile(end, 95)),
        "P(end below start)": float((end < s0).mean()),
        "P(end down 20%+)": float((end < 0.8 * s0).mean()),
        "P(end up 20%+)": float((end > 1.2 * s0).mean()),
    }


def plot(hist, paths, b, path="outputs/monte_carlo_bands.png", n_show=60):
    h = len(hist)
    x_hist = np.arange(-h + 1, 1)
    x_fut = np.arange(paths.shape[1])

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(x_hist, hist.values, c="k", lw=1.2, label="History")
    ax.plot(x_fut, paths[:n_show].T, lw=0.5, alpha=0.25, c="tab:blue")
    ax.fill_between(x_fut, b[0], b[2], alpha=0.2, color="tab:orange", label="5th to 95th percentile")
    ax.plot(x_fut, b[1], c="tab:red", lw=2, label="Median")
    ax.plot(x_fut, b[0], c="tab:orange", lw=1)
    ax.plot(x_fut, b[2], c="tab:orange", lw=1)
    ax.set(
        title="Monte Carlo (GBM): 10,000 simulated paths, 1 year ahead",
        xlabel="Trading days from today",
        ylabel="Price",
    )
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    px, tag = resolve_prices(sys.argv, [], years=5, single_series=True)
    outdir = os.path.join(os.path.dirname(__file__), "outputs" if tag == "synthetic" else f"outputs_{tag}")
    os.makedirs(outdir, exist_ok=True)
    mu, sigma = estimate(px)
    s0 = float(px.iloc[-1])
    paths = simulate(s0, mu, sigma, 252, 10_000, seed=42)
    b = bands(paths)
    plot(px.iloc[-252:], paths, b, path=os.path.join(outdir, f"monte_carlo_bands_{tag}.png"))
    
    years = len(px) / TD
    se_mu = sigma / np.sqrt(years)
    print(f"Estimated drift {mu:.1%}, volatility {sigma:.1%} (annual), start price {s0:.2f}")
    print(f"Standard error of the drift estimate: about {se_mu:.1%} per year")
    for k, v in summary(paths, s0).items():
        print(f"  {k:>20}: {v:.3f}")
        
        