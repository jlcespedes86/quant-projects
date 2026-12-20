#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Dec 20 04:03:34 2026

@author: cotelo
"""

"""Dashboard interactivo en Streamlit para los 3 proyectos cuantitativos."""
import os
import sys
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT_DIR = os.path.abspath(os.path.dirname(__file__))
for p in (
    ROOT_DIR,
    os.path.join(ROOT_DIR, "01_sharpe_dashboard"),
    os.path.join(ROOT_DIR, "02_efficient_frontier"),
    os.path.join(ROOT_DIR, "03_monte_carlo"),
):
    if p not in sys.path:
        sys.path.insert(0, p)

from common import fetch_live_chile, synthetic_prices
from tickers import CHILE_CORE
import metrics as M
import frontier as FR
import gbm as G

st.set_page_config(page_title="Quant Finance Dashboard", layout="wide")
st.title("Quant Finance Dashboard — Análisis Interactivo")

# --- Panel lateral de controles ---
with st.sidebar:
    st.header("Parámetros")
    modo = st.radio("Fuente de datos", ["Acciones Chilenas (.SN)", "Sintético (offline)"])
    tickers_sel = st.multiselect(
        "Tickers",
        options=CHILE_CORE + ["LTM.SN", "MALLPLAZA.SN", "CCU.SN", "ENELAM.SN", "CHILE.SN"],
        default=CHILE_CORE,
        disabled=(modo == "Sintético (offline)"),
    )
    years = st.slider("Años de historia", min_value=1, max_value=10, value=5)
    rf = st.number_input("Tasa libre de riesgo anual (RF)", value=0.04, step=0.005, format="%.3f")
    n_ports = st.slider("Portafolios aleatorios (Proy. 2)", 2000, 20000, 10000, step=2000)
    n_paths = st.slider("Caminos Monte Carlo (Proy. 3)", 1000, 10000, 5000, step=1000)

    if st.button("Actualizar datos ahora"):
        st.cache_data.clear()


@st.cache_data(ttl=300, show_spinner="Descargando precios desde Yahoo Finance...")
def load_prices(modo_sel, tickers_tuple, n_years):
    if modo_sel == "Sintético (offline)":
        return synthetic_prices()
    return fetch_live_chile(list(tickers_tuple), years=n_years)


if modo != "Sintético (offline)" and len(tickers_sel) < 2:
    st.warning("Selecciona al menos 2 tickers para calcular la frontera eficiente.")
    st.stop()

try:
    prices = load_prices(modo, tuple(tickers_sel), years)
except Exception as e:
    st.error(f"Error al cargar datos: {e}")
    st.stop()

st.caption(
    f"Periodo: **{prices.index[0].date()}** a **{prices.index[-1].date()}** | "
    f"Observaciones: **{len(prices)}** | RF: **{rf:.1%}** | "
    "Uso educativo, no es asesoría de inversión."
)

tab1, tab2, tab3 = st.tabs([
    "1. Sharpe & Riesgo",
    "2. Frontera Eficiente",
    "3. Monte Carlo (GBM)",
])

# --- TAB 1: SHARPE DASHBOARD ---
with tab1:
    r = M.daily_returns(prices)
    card = M.scorecard(prices, rf=rf)
    st.subheader("Scorecard (ordenado por Sharpe)")
    st.dataframe(card.round(4), use_container_width=True)

    c1, c2 = st.columns(2)
    eq = M.equity_curve(r)
    dd = M.drawdown_series(r)
    with c1:
        st.plotly_chart(px.line(eq, title="Crecimiento de $1 invertido (Equity Curve)"), use_container_width=True)
    with c2:
        fig_dd = px.line(dd, title="Drawdown desde máximos")
        fig_dd.update_yaxes(tickformat=".0%")
        st.plotly_chart(fig_dd, use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        fig_sc = px.scatter(
            card.reset_index(),
            x="Ann. vol",
            y="Ann. return",
            text="index",
            color="Sharpe",
            title="Riesgo vs. Retorno Anualizado",
        )
        fig_sc.update_traces(textposition="top center", marker=dict(size=12))
        st.plotly_chart(fig_sc, use_container_width=True)
    with c4:
        order = card["Sharpe"].sort_values()
        st.plotly_chart(
            px.bar(x=order.values, y=order.index, orientation="h", title="Sharpe Ratio (Ranking)",
                   labels={"x": "Sharpe", "y": "Ticker"}),
            use_container_width=True,
        )

# --- TAB 2: EFFICIENT FRONTIER ---
with tab2:
    mu, cov = FR.annualise(M.daily_returns(prices))
    cloud = FR.random_portfolios(mu, cov, rf=rf, n=n_ports)
    front = FR.frontier(mu, cov, points=30)
    w_ms = FR.max_sharpe(mu, cov, rf=rf)
    w_mv = FR.min_vol(mu, cov)

    r_ms, v_ms, s_ms = FR.stats(w_ms, mu, cov, rf=rf)
    r_mv, v_mv, s_mv = FR.stats(w_mv, mu, cov, rf=rf)
    ew = np.full(len(mu), 1.0 / len(mu))
    r_ew, v_ew, s_ew = FR.stats(ew, mu, cov, rf=rf)

    m1, m2, m3 = st.columns(3)
    m1.metric("Max Sharpe (SLSQP)", f"{s_ms:.3f}", f"Ret {r_ms:.1%} | Vol {v_ms:.1%}")
    m2.metric("Mínima Volatilidad", f"{s_mv:.3f}", f"Ret {r_mv:.1%} | Vol {v_mv:.1%}")
    m3.metric("Equiponderado (1/N)", f"{s_ew:.3f}", f"Ret {r_ew:.1%} | Vol {v_ew:.1%}")

    fig_f = go.Figure()
    fig_f.add_trace(go.Scatter(
        x=cloud["Vol"], y=cloud["Return"], mode="markers",
        marker=dict(size=3, color=cloud["Sharpe"], colorscale="Viridis", showscale=True, opacity=0.6),
        name="Portafolios aleatorios",
    ))
    fig_f.add_trace(go.Scatter(x=front["Vol"], y=front["Return"], mode="lines", line=dict(color="red", width=3), name="Frontera eficiente"))
    fig_f.add_trace(go.Scatter(x=[v_ms], y=[r_ms], mode="markers", marker=dict(symbol="star", size=16, color="black"), name="Max Sharpe"))
    fig_f.add_trace(go.Scatter(x=[v_mv], y=[r_mv], mode="markers", marker=dict(symbol="diamond", size=13, color="black"), name="Min Vol"))
    fig_f.update_layout(title="Frontera Eficiente vs. Nube Aleatoria (in-sample)", xaxis_title="Volatilidad anual", yaxis_title="Retorno anual")
    st.plotly_chart(fig_f, use_container_width=True)

    w_df = pd.DataFrame({"Max Sharpe": w_ms, "Min Volatilidad": w_mv, "Equiponderado": ew}, index=mu.index)
    st.dataframe((w_df * 100).round(2).astype(str) + "%", use_container_width=True)
    
    with st.expander("Test out-of-sample (60% train / 40% test)"):
        split_idx = int(len(prices) * 0.6)
        train_px = prices.iloc[:split_idx]
        test_px = prices.iloc[split_idx:]

        if len(train_px) < 60 or len(test_px) < 30:
            st.info("No hay suficientes observaciones en la ventana seleccionada para dividir 60/40.")
        else:
            r_train = M.daily_returns(train_px)
            r_test = M.daily_returns(test_px)
            mu_tr, cov_tr = FR.annualise(r_train)

            try:
                w_ms_oos = FR.max_sharpe(mu_tr, cov_tr, rf=rf)
                w_mv_oos = FR.min_vol(mu_tr, cov_tr)
                w_ew_oos = np.full(len(mu_tr), 1.0 / len(mu_tr))

                def eval_oos(weights):
                    r_port = r_test.dot(weights)
                    return (
                        M.annual_return(r_port),
                        M.annual_vol(r_port),
                        M.sharpe(r_port, rf=rf),
                        M.max_drawdown(r_port),
                    )

                oos_rows = {
                    "Max Sharpe (train SLSQP)": eval_oos(w_ms_oos),
                    "Min Vol (train SLSQP)": eval_oos(w_mv_oos),
                    "Equiponderado (1/N)": eval_oos(w_ew_oos),
                }
                oos_df = pd.DataFrame.from_dict(
                    oos_rows,
                    orient="index",
                    columns=["Ann. return (test)", "Ann. vol (test)", "Sharpe (test)", "Max DD (test)"],
                )

                st.caption(
                    f"Optimización: {train_px.index[0].date()} a {train_px.index[-1].date()} | "
                    f"Evaluación: {test_px.index[0].date()} a {test_px.index[-1].date()}"
                )
                st.dataframe(oos_df.round(4), use_container_width=True)

                weights_oos_df = pd.DataFrame(
                    {"Max Sharpe (train)": w_ms_oos, "Min Vol (train)": w_mv_oos},
                    index=mu_tr.index,
                )
                st.dataframe((weights_oos_df * 100).round(2).astype(str) + "%", use_container_width=True)

                eq_oos = pd.DataFrame({
                    "Max Sharpe (train)": M.equity_curve(r_test.dot(w_ms_oos)),
                    "Min Vol (train)": M.equity_curve(r_test.dot(w_mv_oos)),
                    "Equiponderado (1/N)": M.equity_curve(r_test.dot(w_ew_oos)),
                })
                st.plotly_chart(
                    px.line(eq_oos, title="Curva de equidad out-of-sample (40% final)"),
                    use_container_width=True,
                )
            except Exception as e:
                st.warning(f"No se pudo completar la optimización out-of-sample: {e}")


# --- TAB 3: MONTE CARLO ---
with tab3:
    ticker_mc = st.selectbox("Activo a simular", options=list(prices.columns))
    px_mc = prices[ticker_mc].dropna()
    mu_mc, sigma_mc = G.estimate(px_mc)
    s0 = float(px_mc.iloc[-1])
    paths = G.simulate(s0, mu_mc, sigma_mc, 252, n_paths, seed=42)
    b = G.bands(paths)
    summ = G.summary(paths, s0)
    se_mu = sigma_mc / np.sqrt(len(px_mc) / 252)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Precio actual", f"{s0:,.2f}")
    k2.metric("Mediana 1 año", f"{summ['Median']:,.2f}")
    k3.metric("P(terminar bajo actual)", f"{summ['P(end below start)']:.1%}")
    k4.metric("Error est. del drift", f"{se_mu:.1%}", f"Drift est. {mu_mc:.1%}")

    x_fut = np.arange(paths.shape[1])
    fig_mc = go.Figure()
    fig_mc.add_trace(go.Scatter(x=x_fut, y=b[2], mode="lines", line=dict(width=0), showlegend=False))
    fig_mc.add_trace(go.Scatter(
        x=x_fut, y=b[0], mode="lines", line=dict(width=0),
        fill="tonexty", fillcolor="rgba(255,165,0,0.25)", name="Banda 5%–95%"
    ))
    fig_mc.add_trace(go.Scatter(x=x_fut, y=b[1], mode="lines", line=dict(color="red", width=2.5), name="Mediana"))
    fig_mc.update_layout(
        title=f"Monte Carlo (GBM) — {ticker_mc} ({n_paths:,} trayectorias, 1 año)",
        xaxis_title="Días hábiles desde hoy", yaxis_title="Precio",
    )
    st.plotly_chart(fig_mc, use_container_width=True)
    st.json({k: round(v, 3) for k, v in summ.items()})