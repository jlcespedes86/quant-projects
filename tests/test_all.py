#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Dec 20 02:15:09 2026

@author: cotelo
"""

import os
import sys
import numpy as np
import pandas as pd
import pytest

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path[:0] = [
    ROOT_DIR,
    os.path.join(ROOT_DIR, "01_sharpe_dashboard"),
    os.path.join(ROOT_DIR, "02_efficient_frontier"),
    os.path.join(ROOT_DIR, "03_monte_carlo"),
]

import common as C
import metrics as M

PX = C.synthetic_prices()


def test_sharpe_matches_hand_calc():
    r = pd.Series([0.01, -0.005, 0.02, 0.0, 0.004])
    expected = r.mean() / r.std(ddof=1) * np.sqrt(252)
    assert M.sharpe(r) == pytest.approx(expected)


def test_sharpe_subtracts_risk_free():
    r = pd.Series(np.random.default_rng(0).normal(0.001, 0.01, 500))
    assert M.sharpe(r, rf=0.05) < M.sharpe(r, rf=0.0)


def test_sortino_ignores_upside_volatility():
    base = pd.Series([0.01, -0.01] * 100)
    spiky = base.copy()
    spiky[spiky > 0] = 0.03
    assert M.sortino(spiky) > M.sortino(base)


def test_max_drawdown_hand_case():
    r = pd.Series([0.10, -0.20, 0.05])
    assert M.max_drawdown(r) == pytest.approx(0.88 / 1.1 - 1.0)


def test_drawdown_counts_loss_from_day_one():
    assert M.max_drawdown(pd.Series([-0.10, 0.02])) == pytest.approx(-0.10)


def test_drawdown_never_positive():
    dd = M.drawdown_series(M.daily_returns(PX))
    assert (dd <= 1e-12).all().all()


def test_annual_return_of_constant_growth():
    r = pd.Series([0.0005] * 252)
    assert M.annual_return(r) == pytest.approx(1.0005**252 - 1.0)


def test_scorecard_ranks_are_a_permutation():
    t = M.scorecard(PX, 0.04)
    assert sorted(t["Sharpe rank"]) == list(range(1, len(t) + 1))
    assert t["Sharpe"].is_monotonic_decreasing
    
    
import frontier as FR
import gbm as G

MU, COV = FR.annualise(M.daily_returns(PX))


# Project 2: efficient frontier
def test_two_asset_variance_by_hand():
    cov = pd.DataFrame([[0.04, 0.006], [0.006, 0.01]])
    w = np.array([0.5, 0.5])
    _, vol, _ = FR.stats(w, pd.Series([0.1, 0.06]), cov, rf=0.0)
    assert vol**2 == pytest.approx(0.25 * 0.04 + 0.25 * 0.01 + 2 * 0.25 * 0.006)


def test_random_weights_sum_to_one():
    cloud = FR.random_portfolios(MU, COV, n=500)
    assert np.allclose(cloud[MU.index].sum(axis=1), 1.0)
    assert (cloud[MU.index].values >= 0.0).all()


def test_optimiser_beats_every_random_portfolio():
    cloud = FR.random_portfolios(MU, COV, n=5000)
    assert FR.stats(FR.max_sharpe(MU, COV), MU, COV)[2] >= cloud["Sharpe"].max() - 1e-9


def test_min_vol_is_lowest_volatility():
    cloud = FR.random_portfolios(MU, COV, n=5000)
    assert FR.stats(FR.min_vol(MU, COV), MU, COV)[1] <= cloud["Vol"].min() + 1e-9


def test_optimal_weights_are_valid():
    w = FR.max_sharpe(MU, COV)
    assert w.sum() == pytest.approx(1.0)
    assert (w >= -1e-9).all()


def test_frontier_vol_rises_with_return():
    f = FR.frontier(MU, COV, points=15)
    assert f["Vol"].is_monotonic_increasing


# Project 3: Monte Carlo
def test_paths_shape_start_and_positive():
    p = G.simulate(100, 0.08, 0.2, 50, 300, seed=1)
    assert p.shape == (300, 51)
    assert (p[:, 0] == 100).all()
    assert (p > 0).all()


def test_seed_reproducible():
    a = G.simulate(100, 0.08, 0.2, 30, 50, seed=5)
    b = G.simulate(100, 0.08, 0.2, 30, 50, seed=5)
    assert np.array_equal(a, b)


def test_zero_volatility_is_deterministic():
    p = G.simulate(100, 0.10, 0.0, 252, 3, seed=0)
    assert p[:, -1] == pytest.approx(100 * np.exp(0.10), rel=1e-9)


def test_terminal_mean_matches_theory():
    p = G.simulate(100, 0.08, 0.20, 252, 20_000, seed=2)
    assert p[:, -1].mean() == pytest.approx(100 * np.exp(0.08), rel=0.01)


def test_terminal_median_matches_theory():
    p = G.simulate(100, 0.08, 0.20, 252, 20_000, seed=3)
    assert np.median(p[:, -1]) == pytest.approx(100 * np.exp(0.08 - 0.5 * 0.20**2), rel=0.01)


def test_percentile_bands_are_ordered():
    b = G.bands(G.simulate(100, 0.08, 0.25, 100, 5000, seed=4))
    assert (b[0, 1:] < b[1, 1:]).all() and (b[1, 1:] < b[2, 1:]).all()


def test_volatility_is_recovered():
    p = pd.Series(G.simulate(100, 0.08, 0.25, 252 * 20, 1, seed=6)[0])
    assert G.estimate(p)[1] == pytest.approx(0.25, rel=0.05)