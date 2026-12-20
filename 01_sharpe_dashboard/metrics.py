#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Dec 20 02:12:28 2026

@author: cotelo
"""

"""Project 1 core: return and risk metrics. Pure functions, no network, easy to test."""
import numpy as np
import pandas as pd

TRADING_DAYS = 252


def daily_returns(prices):
    """Simple daily returns: today's price / yesterday's price - 1."""
    return prices.pct_change().dropna()


def annual_return(r):
    """Compound annual growth rate implied by the daily returns."""
    years = len(r) / TRADING_DAYS
    return (1 + r).prod() ** (1 / years) - 1


def annual_vol(r):
    """Daily standard deviation scaled by sqrt(252)."""
    return r.std(ddof=1) * np.sqrt(TRADING_DAYS)


def sharpe(r, rf=0.0):
    """Annualised Sharpe: mean excess return / std of excess return. rf is an ANNUAL rate."""
    ex = r - rf / TRADING_DAYS
    return ex.mean() / ex.std(ddof=1) * np.sqrt(TRADING_DAYS)


def sortino(r, rf=0.0):
    """Like Sharpe but the denominator only counts returns BELOW the target (downside deviation)."""
    ex = r - rf / TRADING_DAYS
    downside = np.sqrt((np.minimum(ex, 0.0) ** 2).mean())
    return ex.mean() / downside * np.sqrt(TRADING_DAYS)


def equity_curve(r):
    """Growth of 1 unit invested. Starts at the first return, so prepend 1.0 when plotting."""
    return (1 + r).cumprod()


def drawdown_series(r):
    """Fall from the previous peak, as a negative fraction. The peak includes the starting value of 1."""
    eq = equity_curve(r)
    return eq / np.maximum(eq.cummax(), 1.0) - 1


def max_drawdown(r):
    """Worst peak-to-trough fall over the whole period (a negative number)."""
    return drawdown_series(r).min()


def calmar(r):
    """Annual return divided by the size of the worst drawdown."""
    return annual_return(r) / abs(max_drawdown(r))


def scorecard(prices, rf=0.04):
    """One row per ticker, ranked by Sharpe. This table replaces eyeballing equity curves."""
    r = daily_returns(prices)
    t = pd.DataFrame({
        "Ann. return": annual_return(r),
        "Ann. vol": annual_vol(r),
        "Sharpe": sharpe(r, rf),
        "Sortino": sortino(r, rf),
        "Max drawdown": max_drawdown(r),
        "Calmar": calmar(r),
    })
    t["Return rank"] = t["Ann. return"].rank(ascending=False).astype(int)
    t["Sharpe rank"] = t["Sharpe"].rank(ascending=False).astype(int)
    return t.sort_values("Sharpe", ascending=False)