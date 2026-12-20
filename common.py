#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Dec 20 02:06:26 2026

@author: cotelo
"""

"""Shared data helpers: live prices via yfinance, or invented prices for offline testing."""
import numpy as np
import pandas as pd


def fetch_live(tickers, years=5):
    """Adjusted daily closes, one column per ticker. NOT run in the build environment."""
    import yfinance as yf

    tickers = list(tickers)
    px = yf.download(tickers, period=f"{years}y", auto_adjust=True, progress=False)["Close"]
    if isinstance(px, pd.Series):
        px = px.to_frame(tickers[0])
    px = px[tickers].dropna(how="all").ffill().dropna()
    if px.empty:
        raise ValueError("No price data returned. Check tickers and your connection.")
    return px


def synthetic_prices(seed=11, days=1260):
    """OFFLINE TESTING ONLY. Five invented assets with correlated random returns. Never present as real."""
    names = ["ROCKET", "STEADY", "CYCLIC", "DEFENS", "FLAT"]
    mu = np.array([0.22, 0.10, 0.13, 0.07, 0.03])
    vol = np.array([0.45, 0.12, 0.28, 0.15, 0.05])
    corr = np.array([
        [1.0, 0.2, 0.6, -0.2, 0.0],
        [0.2, 1.0, 0.3, 0.5, 0.1],
        [0.6, 0.3, 1.0, -0.3, 0.0],
        [-0.2, 0.5, -0.3, 1.0, 0.1],
        [0.0, 0.1, 0.0, 0.1, 1.0],
    ])
    cov_d = np.outer(vol, vol) * corr / 252
    rng = np.random.default_rng(seed)
    z = rng.multivariate_normal(mu / 252 - 0.5 * vol**2 / 252, cov_d, size=days)
    idx = pd.bdate_range(end="2026-12-04", periods=days)
    return pd.DataFrame(100 * np.exp(np.cumsum(z, axis=0)), index=idx, columns=names)

def fetch_live_chile(tickers, years=5, max_ffill_days=3):
    """Fetch adjusted daily closes for .SN tickers, dropping empty/dead series safely."""
    import yfinance as yf

    tickers = list(dict.fromkeys(tickers))
    raw = yf.download(
        tickers,
        period=f"{years}y",
        auto_adjust=True,
        progress=False,
        group_by="ticker",
    )
    if raw.empty:
        raise ValueError("No price data returned from yfinance.")

    series_dict = {}
    dropped = []
    for t in tickers:
        try:
            s = raw[t]["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw["Close"]
            s = s.dropna()
            if len(s) < 252:  # al menos ~1 año de historia útil
                dropped.append(t)
                continue
            series_dict[t] = s
        except Exception:
            dropped.append(t)

    if not series_dict:
        raise ValueError("All requested .SN tickers were empty or invalid.")

    px = pd.DataFrame(series_dict).sort_index()
    px = px.ffill(limit=max_ffill_days).dropna(how="any")
    if dropped:
        print(f"[warn] Dropped tickers (empty/short history): {', '.join(dropped)}")
    return px


def resolve_prices(argv, default_tickers, years=5, single_series=False):
    """Select price DataFrame/Series from CLI flags: --offline, --chile, or explicit tickers."""
    from tickers import CHILE_CORE, CHILE_GBM_TICKER

    flags = {a for a in argv[1:] if a.startswith("--")}
    tickers = [a for a in argv[1:] if not a.startswith("--")]

    if "--offline" in flags:
        px = synthetic_prices()
        tag = "synthetic"
        return (px["CYCLIC"] if single_series else px), tag

    if "--chile" in flags or not tickers:
        chosen = [CHILE_GBM_TICKER] if single_series else (tickers or default_tickers or CHILE_CORE)
        px = fetch_live_chile(chosen, years=years)
        tag = "chile"
        return (px.iloc[:, 0] if single_series else px), tag

    chosen = tickers[:1] if single_series else tickers
    px = fetch_live(chosen, years=years)
    tag = "live"
    return (px.iloc[:, 0] if single_series else px), tag

