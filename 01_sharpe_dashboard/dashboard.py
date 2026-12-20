#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Dec 20 02:14:06 2026

@author: cotelo
"""

"""Project 1: Sharpe Ratio Dashboard. Usage: python dashboard.py AAPL MSFT KO JNJ (or: python dashboard.py --offline)"""
import os
import sys

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PKG_DIR = os.path.dirname(__file__)
for p in (ROOT_DIR, PKG_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tickers import CHILE_CORE
from common import fetch_live, synthetic_prices, resolve_prices
from metrics import scorecard, daily_returns, equity_curve, drawdown_series

RF = 0.04  # PLACEHOLDER annual risk-free rate. Replace with FRED yield and note the date.


def charts(prices, card, outdir="outputs"):
    r = daily_returns(prices)
    eq = equity_curve(r)
    dd = drawdown_series(r)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for c in eq:
        ax[0].plot(eq.index, eq[c], lw=1.2, label=c)
    ax[0].set(title="Growth of 1 (equity curves)", ylabel="Multiple of start")
    ax[0].legend(fontsize=8)

    for c in dd:
        ax[1].plot(dd.index, dd[c], lw=1, label=c)
    ax[1].set(title="Drawdown from previous peak", ylabel="Drawdown")
    ax[1].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    fig.tight_layout()
    fig.savefig(f"{outdir}/equity_and_drawdown.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].scatter(card["Ann. vol"], card["Ann. return"], s=60)
    for t, row in card.iterrows():
        ax[0].annotate(
            t,
            (row["Ann. vol"], row["Ann. return"]),
            xytext=(5, 4),
            textcoords="offset points",
        )
    ax[0].set(title="Risk vs return", xlabel="Annual volatility", ylabel="Annual return")

    order = card["Sharpe"].sort_values()
    ax[1].barh(order.index, order.values)
    ax[1].set(title="Sharpe ratio (ranked)", xlabel="Sharpe")
    fig.tight_layout()
    fig.savefig(f"{outdir}/risk_return_and_sharpe.png", dpi=150)
    plt.close(fig)


def export(card, prices, path="outputs/scorecard.xlsx"):
    with pd.ExcelWriter(path) as w:
        card.round(4).to_excel(w, sheet_name="Scorecard")
        daily_returns(prices).round(6).to_excel(w, sheet_name="Daily returns")


if __name__ == "__main__":
    prices, tag = resolve_prices(sys.argv, CHILE_CORE, years=5, single_series=False)
    outdir = os.path.join(PKG_DIR, "outputs" if tag == "synthetic" else f"outputs_{tag}")
    os.makedirs(outdir, exist_ok=True)
    card = scorecard(prices, RF)
    charts(prices, card, outdir=outdir)
    export(card, prices, path=os.path.join(outdir, f"scorecard_{tag}.xlsx"))


    pd.options.display.float_format = "{:.3f}".format
    print(f"Period {prices.index[0].date()} to {prices.index[-1].date()}, risk-free {RF:.1%}\n")
    print(card.to_string())