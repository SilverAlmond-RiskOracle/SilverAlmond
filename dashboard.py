"""
Silver Almond Risk Systems — Dashboard
Run with: uv run streamlit run dashboard.py
"""

import json
import math
import os
import pathlib
import sys
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from fpdf import FPDF

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from simulation_engine import AlmondRiskEngine

# ── Streamlit Cloud: load secrets into env vars ───────────────────────────────
try:
    for _k in ["DUNE_API_KEY", "THEGRAPH_API_KEY", "SILVER_ALMOND_API_KEYS"]:
        if _k in st.secrets:
            os.environ.setdefault(_k, st.secrets[_k])
except Exception:
    pass  # running locally without secrets configured — that's fine

st.set_page_config(
    page_title="Silver Almond Risk Oracle",
    page_icon="🌰",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
.block-container { padding-top: 1.5rem; }
.stTabs [data-baseweb="tab"] { font-size: 0.95rem; }
div[data-testid="metric-container"] > div { background: #1a1a2e; border-radius: 8px; padding: 8px; }
</style>
""",
    unsafe_allow_html=True,
)


# ── Engine (cached) ───────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Warming up simulation engine...")
def get_engine():
    return AlmondRiskEngine(num_paths=10_000, chunk_size=200)


engine = get_engine()

# ── Portfolio storage (session state — works locally and on Streamlit Cloud) ───
# Portfolios persist within a session. On Streamlit Cloud there is no
# persistent filesystem, so we keep them in session_state only.

_EXAMPLE_PORTFOLIOS = {
    "ETH/WBTC Crash Stress": {
        "positions": [
            {
                "asset": "WETH",
                "current_price": 5_000_000,
                "annual_vol": 0.82,
                "borrowed_usd": 1_600_000,
                "venue": "aave_v3",
                "weight": 1.0,
                "portfolio_id": "example",
            },
            {
                "asset": "WBTC",
                "current_price": 3_000_000,
                "annual_vol": 0.75,
                "borrowed_usd": 1_050_000,
                "venue": "morpho_blue",
                "weight": 1.0,
                "portfolio_id": "example",
            },
        ],
        "regime": "2022_crash",
        "notes": "Two-asset blue-chip portfolio under 2022 crash scenario",
    },
    "High-Risk Altcoin": {
        "positions": [
            {
                "asset": "CRV",
                "current_price": 2_000_000,
                "annual_vol": 1.20,
                "borrowed_usd": 1_200_000,
                "venue": "aave_v3",
                "weight": 1.0,
                "portfolio_id": "example",
            },
            {
                "asset": "UNI",
                "current_price": 1_000_000,
                "annual_vol": 1.00,
                "borrowed_usd": 550_000,
                "venue": "morpho_blue",
                "weight": 1.0,
                "portfolio_id": "example",
            },
        ],
        "regime": "black_swan",
        "notes": "Altcoin positions with high vol — tail event scenario",
    },
}


def _store() -> dict:
    if "_portfolios" not in st.session_state:
        st.session_state["_portfolios"] = dict(_EXAMPLE_PORTFOLIOS)
    return st.session_state["_portfolios"]


def list_portfolios():
    return [type("P", (), {"name": k})() for k in _store().keys()]


def save_portfolio(name, positions, regime, notes=""):
    _store()[name] = {"positions": positions, "regime": regime, "notes": notes}


def load_portfolio(name):
    p = _store().get(name)
    if p:
        return p["positions"], p["regime"], p.get("notes", "")
    return None, None, ""


def delete_portfolio(name):
    _store().pop(name, None)


# ── PDF export ────────────────────────────────────────────────────────────────
def build_pdf(result, positions, regime, bt_data=None) -> bytes:
    pdf = FPDF()
    pdf.add_page()
    pdf.set_auto_page_break(auto=True, margin=15)

    # Header
    pdf.set_font("Helvetica", "B", 18)
    pdf.set_text_color(30, 30, 60)
    pdf.cell(0, 10, "Silver Almond Risk Oracle", ln=True)
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(100, 100, 100)
    pdf.cell(0, 6, f"Generated: {datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')}  |  Regime: {regime}", ln=True)
    pdf.ln(4)

    # Risk metrics
    pdf.set_font("Helvetica", "B", 13)
    pdf.set_text_color(30, 30, 60)
    pdf.cell(0, 8, "Risk Metrics", ln=True)
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(50, 50, 50)
    metrics = [
        ("Liquidation Probability 24h", f"{result['liquidation_probability_24h']:.2%}"),
        ("Liquidation Probability 7d", f"{result['liquidation_probability_7d']:.2%}"),
        ("Expected Loss (USD)", f"${result['expected_loss_usd']:,.2f}"),
        ("Value at Risk 95%", f"${result['value_at_risk_95']:,.2f}"),
        ("Conditional VaR 95%", f"${result['conditional_var_95']:,.2f}"),
        ("Expected Shortfall 97.5%", f"${result['expected_shortfall_95']:,.2f}"),
        ("95% CI on 7d Liq Prob", str(result["confidence_interval_95"])),
    ]
    for label, val in metrics:
        pdf.cell(90, 7, label, border="B")
        pdf.cell(0, 7, val, border="B", ln=True)
    pdf.ln(4)

    # Portfolio
    pdf.set_font("Helvetica", "B", 13)
    pdf.set_text_color(30, 30, 60)
    pdf.cell(0, 8, "Portfolio Positions", ln=True)
    pdf.set_font("Helvetica", "B", 9)
    pdf.set_text_color(80, 80, 80)
    headers = ["Asset", "Collateral USD", "Borrowed USD", "LTV %", "Vol %", "Venue"]
    widths = [20, 38, 38, 18, 18, 34]
    for h, w in zip(headers, widths):
        pdf.cell(w, 7, h, border=1)
    pdf.ln()
    pdf.set_font("Helvetica", "", 9)
    for p in positions:
        ltv = p["borrowed_usd"] / p["current_price"] * 100
        row = [
            p["asset"],
            f"${p['current_price']:,.0f}",
            f"${p['borrowed_usd']:,.0f}",
            f"{ltv:.1f}%",
            f"{p['annual_vol'] * 100:.0f}%",
            p["venue"],
        ]
        for val, w in zip(row, widths):
            pdf.cell(w, 7, val, border=1)
        pdf.ln()
    pdf.ln(4)

    # Shapley
    explain = result["explainability"]
    if "shapley_cvar_contribution" in explain:
        pdf.set_font("Helvetica", "B", 13)
        pdf.set_text_color(30, 30, 60)
        pdf.cell(0, 8, "Shapley CVaR Attribution", ln=True)
        pdf.set_font("Helvetica", "", 10)
        pdf.set_text_color(50, 50, 50)
        for asset, val in explain["shapley_cvar_contribution"].items():
            pdf.cell(60, 7, asset, border="B")
            pdf.cell(0, 7, f"${val:,.2f}", border="B", ln=True)
        pdf.ln(4)

    # Sensitivity
    pdf.set_font("Helvetica", "B", 13)
    pdf.set_text_color(30, 30, 60)
    pdf.cell(0, 8, "Sensitivity Analysis", ln=True)
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(50, 50, 50)
    for shock, delta in result["sensitivity"].items():
        pdf.cell(80, 7, shock, border="B")
        pdf.cell(0, 7, delta, border="B", ln=True)
    pdf.ln(4)

    # Backtest summary
    if bt_data:
        pdf.set_font("Helvetica", "B", 13)
        pdf.set_text_color(30, 30, 60)
        pdf.cell(0, 8, "Backtest Validation Summary (5 real crash events)", ln=True)
        pdf.set_font("Helvetica", "", 10)
        pdf.set_text_color(50, 50, 50)
        scenario_labels = {
            "may_2021": "May 2021 - BTC -50% ETH -60%",
            "june_2022": "June 2022 - ETH -55% BTC -74%",
            "nov_2022": "Nov 2022 - FTX Collapse",
            "mar_2023": "Mar 2023 - USDC Depeg",
            "aug_2024": "Aug 2024 - Black Monday",
        }
        for key, label in scenario_labels.items():
            if key in bt_data and key != "_meta":
                sc = bt_data[key]
                spear = sc.get("spearman_engine", float("nan"))
                spear_str = f"{spear:+.3f}" if not math.isnan(spear) else "low signal"
                pdf.cell(0, 7, f"{label}: Spearman r={spear_str}  Brier={sc.get('brier_engine', 0):.4f}", ln=True)
        pdf.ln(2)
        pdf.set_font("Helvetica", "I", 9)
        pdf.set_text_color(100, 100, 100)
        pdf.cell(
            0,
            6,
            "Spearman r = rank correlation vs observed liq rates. Static threshold: undefined on all events.",
            ln=True,
        )

    # Footer
    pdf.set_font("Helvetica", "I", 8)
    pdf.set_text_color(150, 150, 150)
    meta = result["simulation_metadata"]
    pdf.cell(
        0,
        6,
        f"Model: {meta['model']}  |  Paths: {meta['paths_used']:,}  |  "
        f"Latency: {meta['latency_ms']:.0f}ms  |  Backend: {meta['backend']}",
        ln=True,
    )

    return bytes(pdf.output())


# ── Sidebar ───────────────────────────────────────────────────────────────────
st.sidebar.title("🌰 Silver Almond")
st.sidebar.caption("DeFi Credit Risk Oracle")
st.sidebar.divider()

# Portfolio save/load
st.sidebar.subheader("Portfolios")
saved = list_portfolios()
saved_names = [p.name for p in saved]

col_load, col_del = st.sidebar.columns([3, 1])
selected_saved = col_load.selectbox("Load saved", ["— new —"] + saved_names, label_visibility="collapsed")
if col_del.button("🗑", help="Delete selected portfolio") and selected_saved != "— new —":
    delete_portfolio(selected_saved)
    st.rerun()

# Pre-fill from saved if selected
_loaded_positions, _loaded_regime, _loaded_notes = None, None, ""
if selected_saved != "— new —":
    _loaded_positions, _loaded_regime, _loaded_notes = load_portfolio(selected_saved)

st.sidebar.divider()

regime = st.sidebar.selectbox(
    "Regime",
    ["2022_crash", "2025_correction", "black_swan"],
    index=["2022_crash", "2025_correction", "black_swan"].index(_loaded_regime) if _loaded_regime else 0,
)

VENUES = ["aave_v3", "morpho_blue", "spark", "rwa", "cefi_custom"]
DEFAULTS = [
    {"asset": "WETH", "col": 5_000_000, "ltv": 32, "vol": 82, "venue": "aave_v3", "w": 1.0},
    {"asset": "WBTC", "col": 3_000_000, "ltv": 35, "vol": 75, "venue": "morpho_blue", "w": 1.0},
    {"asset": "CRV", "col": 2_000_000, "ltv": 40, "vol": 120, "venue": "spark", "w": 1.0},
    {"asset": "LINK", "col": 1_500_000, "ltv": 38, "vol": 90, "venue": "aave_v3", "w": 1.0},
    {"asset": "UNI", "col": 1_000_000, "ltv": 45, "vol": 100, "venue": "morpho_blue", "w": 1.0},
    {"asset": "AAVE", "col": 800_000, "ltv": 42, "vol": 110, "venue": "aave_v3", "w": 1.0},
]

st.sidebar.subheader("Positions")
n_positions = st.sidebar.number_input("Number", min_value=1, max_value=6, value=2)

positions = []
for i in range(n_positions):
    pre = _loaded_positions[i] if _loaded_positions and i < len(_loaded_positions) else None
    d = DEFAULTS[i % 6]
    with st.sidebar.expander(f"Position {i + 1} — {pre['asset'] if pre else d['asset']}", expanded=(i == 0)):
        asset = st.text_input("Asset", value=pre["asset"] if pre else d["asset"], key=f"a_{i}")
        collateral = st.number_input(
            "Collateral $",
            value=float(pre["current_price"] if pre else d["col"]),
            min_value=1_000.0,
            step=100_000.0,
            key=f"c_{i}",
        )
        ltv_pct = st.slider(
            "LTV %",
            5,
            90,
            value=int(round(pre["borrowed_usd"] / pre["current_price"] * 100)) if pre else d["ltv"],
            key=f"l_{i}",
        )
        vol_pct = st.slider("Vol %", 5, 200, value=int(pre["annual_vol"] * 100) if pre else d["vol"], key=f"v_{i}")
        venue_idx = VENUES.index(pre["venue"]) if pre and pre.get("venue") in VENUES else VENUES.index(d["venue"])
        venue = st.selectbox("Venue", VENUES, index=venue_idx, key=f"ve_{i}")
        weight = st.slider(
            "Weight", 0.1, 2.0, value=float(pre.get("weight", 1.0)) if pre else d["w"], step=0.1, key=f"w_{i}"
        )

        positions.append(
            {
                "asset": asset,
                "current_price": float(collateral),
                "annual_vol": vol_pct / 100.0,
                "borrowed_usd": float(collateral) * ltv_pct / 100.0,
                "venue": venue,
                "weight": weight,
                "portfolio_id": "dashboard_run",
            }
        )

st.sidebar.divider()
run = st.sidebar.button("▶  Run Simulation", type="primary", use_container_width=True)

# Save controls
with st.sidebar.expander("💾 Save portfolio"):
    save_name = st.text_input("Name", value=selected_saved if selected_saved != "— new —" else "")
    save_notes = st.text_area("Notes", value=_loaded_notes or "", height=60)
    if st.button("Save", use_container_width=True) and save_name:
        save_portfolio(save_name, positions, regime, save_notes)
        st.success(f"Saved '{save_name}'")
        st.rerun()

# ── Main tabs ─────────────────────────────────────────────────────────────────
st.title("Silver Almond Risk Oracle")
tab_risk, tab_wallet, tab_paths, tab_backtest, tab_valid, tab_data = st.tabs(
    ["📊 Risk Score", "🔗 Wallet Score", "📉 Path Timeline", "🔬 Backtest", "🧪 Validation", "📈 Liquidation Data"]
)

# ════════════════════════════════════════════════════════════════════════════════
# TAB 1 — Risk Score
# ════════════════════════════════════════════════════════════════════════════════
with tab_risk:
    if not run:
        st.info("Configure your portfolio in the sidebar and click **▶ Run Simulation**.")
    else:
        with st.spinner(f"Running {engine.num_paths:,} paths · {regime}..."):
            engine.set_regime(regime)
            result = engine.run_risk_score(positions)

        st.session_state["last_result"] = result
        st.session_state["last_positions"] = positions
        st.session_state["last_regime"] = regime

        liq_24h = result["liquidation_probability_24h"]
        liq_7d = result["liquidation_probability_7d"]
        el = result["expected_loss_usd"]
        cvar = result["conditional_var_95"]
        var_95 = result["value_at_risk_95"]
        es = result["expected_shortfall_95"]

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Liq Prob 24h", f"{liq_24h:.1%}")
        c2.metric("Liq Prob 7d", f"{liq_7d:.1%}")
        c3.metric("Expected Loss", f"${el:,.0f}")
        c4.metric("CVaR 95%", f"${cvar:,.0f}")

        st.divider()
        col_l, col_r = st.columns([1.2, 1])

        with col_l:
            st.subheader("Loss Distribution")
            fig = go.Figure(
                go.Bar(
                    x=["Expected Loss", "VaR 95%", "CVaR 95%", "ES 97.5%"],
                    y=[el, var_95, cvar, es],
                    marker_color=["#4CAF50", "#FF9800", "#F44336", "#9C27B0"],
                    text=[f"${v:,.0f}" for v in [el, var_95, cvar, es]],
                    textposition="outside",
                )
            )
            fig.update_layout(
                height=300,
                plot_bgcolor="#0e1117",
                paper_bgcolor="#0e1117",
                font_color="#fafafa",
                showlegend=False,
                margin=dict(t=10, b=10),
            )
            st.plotly_chart(fig, use_container_width=True)
            ci = result["confidence_interval_95"]
            st.caption(
                f"7d CI: [{ci[0]:.3f}, {ci[1]:.3f}]  ·  regime: {regime}  ·  {engine.num_paths:,} paths  ·  {result['simulation_metadata']['latency_ms']:.0f}ms"
            )

        with col_r:
            st.subheader("Risk Attribution")
            explain = result["explainability"]
            if "shapley_cvar_contribution" in explain:
                shapley = explain["shapley_cvar_contribution"]
                labels, values = list(shapley.keys()), list(shapley.values())
                method = f"Exact Shapley · {explain['coalitions_evaluated']} coalitions"
            else:
                fi = explain["feature_importance"]
                labels = list(fi.keys())
                values = [v * cvar for v in fi.values()]
                method = "Heuristic"

            fig2 = go.Figure(
                go.Bar(
                    x=values,
                    y=labels,
                    orientation="h",
                    marker_color=px.colors.qualitative.Pastel[: len(labels)],
                    text=[f"${v:,.0f}" for v in values],
                    textposition="outside",
                )
            )
            fig2.update_layout(
                height=300,
                plot_bgcolor="#0e1117",
                paper_bgcolor="#0e1117",
                font_color="#fafafa",
                margin=dict(t=10, b=10),
                xaxis_title="CVaR Contribution (USD)",
            )
            st.plotly_chart(fig2, use_container_width=True)
            st.caption(method)

        st.divider()
        col_s, col_e = st.columns(2)

        with col_s:
            st.subheader("Sensitivity")
            st.dataframe(
                pd.DataFrame([{"Shock": k, "CVaR Impact": v} for k, v in result["sensitivity"].items()]),
                use_container_width=True,
                hide_index=True,
            )

        with col_e:
            st.subheader("Top Exposures")
            exp_df = pd.DataFrame(result["highest_risk_exposures"])
            exp_df["liq_prob"] = exp_df["liq_prob"].map("{:.1%}".format)
            exp_df["exposure_usd"] = exp_df["exposure_usd"].map("${:,.0f}".format)
            st.dataframe(exp_df, use_container_width=True, hide_index=True)

        st.divider()

        # PDF export
        bt_data = None
        bt_path = pathlib.Path("data/backtest_v3_results.json")
        if bt_path.exists():
            with open(bt_path) as f:
                bt_data = json.load(f)

        pdf_bytes = build_pdf(result, positions, regime, bt_data)
        st.download_button(
            "⬇  Download Grant-Ready Report (PDF)",
            data=pdf_bytes,
            file_name=f"silver_almond_risk_{datetime.utcnow().strftime('%Y%m%d_%H%M')}.pdf",
            mime="application/pdf",
            use_container_width=True,
        )

# ════════════════════════════════════════════════════════════════════════════════
# TAB 2 — Wallet Score
# ════════════════════════════════════════════════════════════════════════════════
with tab_wallet:
    import asyncio as _asyncio

    st.subheader("Live Wallet Risk Score")
    st.caption(
        "Fetches active Aave V3 positions directly from on-chain state (no API key required) "
        "then runs the full Monte Carlo risk score."
    )

    w_col1, w_col2 = st.columns([3, 1])
    with w_col1:
        wallet_addr = st.text_input(
            "Ethereum wallet address",
            placeholder="0x...",
            label_visibility="collapsed",
        )
    with w_col2:
        wallet_regime = st.selectbox(
            "Regime",
            ["2025_correction", "2022_crash", "black_swan"],
            label_visibility="collapsed",
            key="wallet_regime",
        )

    fetch_btn = st.button("Fetch & Score", type="primary", use_container_width=False)

    if fetch_btn:
        if not wallet_addr or not wallet_addr.startswith("0x") or len(wallet_addr) != 42:
            st.error("Enter a valid 42-character Ethereum address (0x...).")
        else:
            with st.spinner("Fetching on-chain positions and running simulation..."):
                try:
                    import httpx as _httpx

                    from data_feed import get_aave_v3_positions as _get_positions

                    try:
                        loop = _asyncio.get_event_loop()
                        if loop.is_closed():
                            loop = _asyncio.new_event_loop()
                            _asyncio.set_event_loop(loop)
                    except RuntimeError:
                        loop = _asyncio.new_event_loop()
                        _asyncio.set_event_loop(loop)

                    positions_raw = loop.run_until_complete(_get_positions(wallet_addr, "aave_v3"))

                    # Map collateral_usd → current_price for engine
                    engine_portfolio = []
                    for p in positions_raw:
                        d = dict(p)
                        d["current_price"] = d.pop("collateral_usd")
                        engine_portfolio.append(d)

                    orig_regime = engine.current_regime
                    engine.set_regime(wallet_regime)
                    try:
                        w_result = engine.run_risk_score(engine_portfolio)
                    finally:
                        engine.set_regime(orig_regime)

                    st.session_state["wallet_result"] = w_result
                    st.session_state["wallet_positions"] = positions_raw
                    st.session_state["wallet_addr"] = wallet_addr
                    st.session_state["wallet_regime"] = wallet_regime

                except ValueError as e:
                    st.error(f"Invalid input: {e}")
                    st.session_state.pop("wallet_result", None)
                except RuntimeError as e:
                    msg = str(e)
                    if "No active" in msg or "no debt" in msg.lower():
                        st.warning(
                            f"No active borrows found for `{wallet_addr}`. "
                            "This wallet may have no open debt positions on Aave V3 Ethereum mainnet."
                        )
                    elif "RPC" in msg or "eth_call" in msg.lower():
                        st.error(
                            "Could not read on-chain state via Ethereum RPC. "
                            "All fallback nodes failed — try again in a few seconds or check your network. "
                            f"Detail: {msg}"
                        )
                    elif "THEGRAPH_API_KEY" in msg or "thegraph" in msg.lower():
                        st.error(
                            "RPC fetch failed and no TheGraph API key is configured. "
                            "Set `THEGRAPH_API_KEY` in `.env` to enable the subgraph fallback. "
                            f"Detail: {msg}"
                        )
                    else:
                        st.error(f"Position fetch failed: {msg}")
                    st.session_state.pop("wallet_result", None)
                except _httpx.TimeoutException:
                    st.error(
                        "Network timeout while fetching on-chain data. "
                        "The Ethereum RPC or price feed did not respond in time — try again."
                    )
                    st.session_state.pop("wallet_result", None)
                except _httpx.ConnectError as e:
                    st.error(f"Could not connect to the data source: {e}. Check your network connection.")
                    st.session_state.pop("wallet_result", None)
                except Exception as e:
                    st.error(
                        f"Unexpected error ({type(e).__name__}): {e}. If this persists, please open an issue on GitHub."
                    )
                    st.session_state.pop("wallet_result", None)

    if "wallet_result" in st.session_state:
        wr = st.session_state["wallet_result"]
        wps = st.session_state["wallet_positions"]
        waddr = st.session_state["wallet_addr"]
        wreg = st.session_state.get("wallet_regime", "—")

        st.divider()
        st.markdown(f"**Wallet** `{waddr}` · **Regime** `{wreg}`")

        # ── Headline metrics ─────────────────────────────────────────────────
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("24h Liq Prob", f"{wr['liquidation_probability_24h']:.1%}")
        m2.metric("7d Liq Prob", f"{wr['liquidation_probability_7d']:.1%}")
        m3.metric("CVaR 95", f"${wr['conditional_var_95']:,.0f}")
        m4.metric("Expected Loss", f"${wr['expected_loss_usd']:,.0f}")

        # ── Positions fetched ─────────────────────────────────────────────────
        st.subheader("Positions fetched on-chain")
        pos_rows = []
        for p in wps:
            pos_rows.append(
                {
                    "Asset": p["asset"],
                    "Collateral": f"${p['collateral_usd']:,.0f}",
                    "Debt": f"${p['borrowed_usd']:,.0f}",
                    "LTV": f"{p['borrowed_usd'] / p['collateral_usd']:.1%}",
                    "LT": f"{p['liquidation_threshold']:.2%}",
                    "Ann. Vol": f"{p['annual_vol']:.1%}",
                    "Venue": p["venue"],
                }
            )
        st.dataframe(pd.DataFrame(pos_rows), use_container_width=True, hide_index=True)

        # ── Shapley attribution ───────────────────────────────────────────────
        if "shapley_cvar_contribution" in wr.get("explainability", {}):
            shap = wr["explainability"]["shapley_cvar_contribution"]
            st.subheader("CVaR Attribution (Shapley)")
            shap_df = pd.DataFrame([{"Asset": k, "CVaR Contribution ($)": v} for k, v in shap.items()]).sort_values(
                "CVaR Contribution ($)", ascending=False
            )
            fig_shap = px.bar(
                shap_df,
                x="Asset",
                y="CVaR Contribution ($)",
                color_discrete_sequence=["#00b4d8"],
            )
            fig_shap.update_layout(
                height=280,
                plot_bgcolor="#0e1117",
                paper_bgcolor="#0e1117",
                font_color="#fafafa",
                margin=dict(t=20, b=20),
            )
            st.plotly_chart(fig_shap, use_container_width=True)

        # ── Metadata ──────────────────────────────────────────────────────────
        meta = wr.get("simulation_metadata", {})
        st.caption(
            f"Paths: {meta.get('paths_used', '—')} · "
            f"Latency: {meta.get('latency_ms', 0):.0f} ms · "
            f"Model: {meta.get('model', '—')}"
        )


# ════════════════════════════════════════════════════════════════════════════════
# TAB 3 — Path Timeline
# ════════════════════════════════════════════════════════════════════════════════
with tab_paths:
    result_available = "last_result" in st.session_state
    if not result_available:
        st.info("Run a simulation first (Risk Score tab).")
    else:
        st.subheader("Simulated Price Paths (80 sample paths)")

        pos_for_viz = st.session_state["last_positions"]
        reg_for_viz = st.session_state["last_regime"]
        asset_names = [p["asset"] for p in pos_for_viz]
        selected_asset = st.selectbox("Asset", asset_names)
        asset_idx = asset_names.index(selected_asset)

        with st.spinner("Generating path visualisation..."):
            engine.set_regime(reg_for_viz)
            viz = engine.sample_paths_for_viz(pos_for_viz, n_paths=80)

        paths = viz["paths"]  # (80, T+1, A)
        liq_price = viz["liq_price"]  # (A,)
        init_price = viz["init_price"]  # (A,)
        hours = viz["hours"]

        fig = go.Figure()

        # Normalise paths to % of initial price
        init_p = init_price[asset_idx]
        liq_p = liq_price[asset_idx]
        liq_pct = liq_p / init_p

        n_paths_viz = paths.shape[0]
        liquidated = 0

        for i in range(n_paths_viz):
            path_pct = paths[i, :, asset_idx] / init_p
            was_liquidated = bool(np.any(path_pct <= liq_pct))
            if was_liquidated:
                liquidated += 1
            fig.add_trace(
                go.Scatter(
                    x=hours,
                    y=path_pct,
                    mode="lines",
                    line=dict(
                        color="rgba(255,75,75,0.25)" if was_liquidated else "rgba(0,180,216,0.18)",
                        width=1,
                    ),
                    showlegend=False,
                    hoverinfo="skip",
                )
            )

        # Liquidation threshold line
        fig.add_hline(
            y=liq_pct,
            line_dash="dash",
            line_color="#ff4b4b",
            line_width=2,
            annotation_text=f"Liquidation threshold ({liq_pct:.1%} of initial)",
            annotation_position="bottom right",
        )

        # Initial price line
        fig.add_hline(y=1.0, line_dash="dot", line_color="#aaaaaa", line_width=1)

        fig.update_layout(
            title=f"{selected_asset} — {n_paths_viz} paths over 7 days ({reg_for_viz})",
            xaxis_title="Hours",
            yaxis_title="Price (normalised to initial = 1.0)",
            height=480,
            plot_bgcolor="#0e1117",
            paper_bgcolor="#0e1117",
            font_color="#fafafa",
            margin=dict(t=50, b=40),
        )
        st.plotly_chart(fig, use_container_width=True)

        liq_rate = liquidated / n_paths_viz
        col1, col2, col3 = st.columns(3)
        col1.metric("Paths liquidated", f"{liquidated} / {n_paths_viz}")
        col2.metric("Sample liq rate", f"{liq_rate:.1%}")
        col3.metric("Liq threshold", f"{liq_pct:.1%} of initial collateral")

# ════════════════════════════════════════════════════════════════════════════════
# TAB 4 — Backtest
# ════════════════════════════════════════════════════════════════════════════════
with tab_backtest:
    bt3_path = pathlib.Path("data/backtest_v3_results.json")
    bt2_path = pathlib.Path("data/backtest_v2_results.json")

    if bt3_path.exists():
        with open(bt3_path) as f:
            bt3 = json.load(f)

        # ── Summary table ────────────────────────────────────────────────────
        st.subheader("5-Event Validation Summary")
        meta = bt3.get("_meta", {})
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Avg Spearman ρ (3 signal OOS)", f"{meta.get('oos_avg_spearman_signal_only', 0):.3f}")
        m2.metric("Avg Spearman ρ (all 4 OOS)", f"{meta.get('oos_avg_spearman_raw', 0):.3f}")
        m3.metric("Total positions (5 events)", f"{meta.get('total_positions', 0):,}")
        m4.metric("Events tested", "5 (1 train + 4 OOS)")

        st.divider()

        # ── Per-scenario curves ───────────────────────────────────────────────
        st.subheader("Predicted vs Observed — All 5 Events")

        SCENARIO_META = {
            "may_2021": ("May 2021 — BTC -50% ETH -60% [TRAIN]", "Aave V2"),
            "june_2022": ("June 2022 — ETH -55% BTC -74% [TEST]", "Aave V2"),
            "nov_2022": ("Nov 2022 — FTX Collapse [TEST]", "Aave V2"),
            "mar_2023": ("Mar 2023 — USDC Depeg [TEST]", "Aave V2"),
            "aug_2024": ("Aug 2024 — Black Monday [TEST]", "Aave V3"),
        }

        cols = st.columns(2)
        for idx, (key, (label, protocol)) in enumerate(SCENARIO_META.items()):
            if key not in bt3 or key == "_meta":
                continue
            sc = bt3[key]
            ltvs = [lv * 100 for lv in sc["ltvs"]]
            col = cols[idx % 2]

            spear_raw = sc.get("spearman_engine", float("nan"))
            role = sc["role"].upper()

            fig = go.Figure()
            fig.add_trace(
                go.Scatter(
                    x=ltvs,
                    y=sc["observed"],
                    name="Observed",
                    mode="lines+markers",
                    line=dict(color="#ff6b6b", width=2, dash="dash"),
                    marker=dict(size=7),
                )
            )
            if "calibrated_preds" in sc:
                fig.add_trace(
                    go.Scatter(
                        x=ltvs,
                        y=sc["calibrated_preds"],
                        name="Engine (calibrated)",
                        mode="lines+markers",
                        line=dict(color="#00b4d8", width=2),
                        marker=dict(size=7),
                    )
                )
            fig.add_trace(
                go.Scatter(
                    x=ltvs,
                    y=sc["threshold_preds"],
                    name="Static threshold",
                    mode="lines",
                    line=dict(color="#888888", width=1, dash="dot"),
                )
            )
            if "logistic_preds" in sc:
                fig.add_trace(
                    go.Scatter(
                        x=ltvs,
                        y=sc["logistic_preds"],
                        name="Logistic baseline",
                        mode="lines",
                        line=dict(color="#ffa500", width=1, dash="dash"),
                    )
                )
            spear_str = f"{spear_raw:+.3f}" if not math.isnan(spear_raw) else "low signal"
            fig.update_layout(
                title=f"{label}<br><sup>{protocol}  ·  Spearman ρ={spear_str}  ·  threshold=undefined</sup>",
                xaxis_title="LTV (%)",
                yaxis_title="7d Liq Probability",
                yaxis_range=[0, 1.05],
                height=320,
                plot_bgcolor="#0e1117",
                paper_bgcolor="#0e1117",
                font_color="#fafafa",
                legend=dict(x=0.01, y=0.99, font_size=10),
                margin=dict(t=60, b=30, l=40, r=10),
            )
            col.plotly_chart(fig, use_container_width=True)

        # ── Head-to-head comparison bar chart ────────────────────────────────
        st.divider()
        st.subheader("Engine vs Baselines — Spearman ρ by Event")
        st.caption(
            "Rank correlation between predicted risk scores and observed liquidation rates per LTV bucket. "
            "Higher ρ = better ranking. Static threshold omitted (undefined on all events — predicts 0 everywhere). "
            "Mar 2023 low-signal event shown for completeness; excluded from signal-event averages."
        )

        method_cols = {
            "Engine (raw)": "spearman_engine",
            "Engine (Platt)": "spearman_calibrated",
            "Logistic": "spearman_logistic",
            "LTV rank": "spearman_ltv_rank",
        }
        method_colors = {
            "Engine (raw)": "#00b4d8",
            "Engine (Platt)": "#0077b6",
            "Logistic": "#ffa500",
            "LTV rank": "#888888",
        }

        event_labels = []
        method_spear = {m: [] for m in method_cols}
        for key, (label, _) in SCENARIO_META.items():
            if key not in bt3:
                continue
            short = label.split(" [")[0]
            event_labels.append(short)
            sc = bt3[key]
            for method, field in method_cols.items():
                val = sc.get(field)
                method_spear[method].append(val if val is not None else float("nan"))

        fig_cmp = go.Figure()
        for method, values in method_spear.items():
            fig_cmp.add_trace(
                go.Bar(
                    name=method,
                    x=event_labels,
                    y=values,
                    marker_color=method_colors[method],
                    text=[f"{v:+.3f}" if v is not None and not math.isnan(v) else "n/a" for v in values],
                    textposition="outside",
                    textfont=dict(size=10),
                )
            )
        fig_cmp.update_layout(
            barmode="group",
            yaxis=dict(title="Spearman ρ", range=[-0.3, 1.25]),
            xaxis=dict(tickangle=-20),
            height=420,
            plot_bgcolor="#0e1117",
            paper_bgcolor="#0e1117",
            font_color="#fafafa",
            legend=dict(x=0.01, y=1.02, orientation="h", font_size=11),
            margin=dict(t=40, b=80, l=50, r=10),
        )
        # Add a dashed line at ρ=0 for reference
        fig_cmp.add_hline(y=0, line_dash="dot", line_color="#444444", line_width=1)
        st.plotly_chart(fig_cmp, use_container_width=True)

        # Show average Spearman per method
        cmp_meta = bt3.get("_meta", {})
        mc1, mc2, mc3, mc4 = st.columns(4)
        mc1.metric("Engine (raw) avg ρ (OOS)", f"{cmp_meta.get('oos_avg_spearman_raw', 0):.3f}")
        mc2.metric("Logistic avg ρ (OOS)", f"{cmp_meta.get('oos_avg_spearman_logistic', 0):.3f}")
        mc3.metric("LTV rank avg ρ (OOS)", f"{cmp_meta.get('oos_avg_spearman_ltv_rank', 0):.3f}")
        mc4.metric("Threshold Spearman ρ", "undefined")

        # ── Grant summary table ───────────────────────────────────────────────
        st.divider()
        st.subheader("Grant-Ready Summary Table")

        summary_rows = []
        for key, (label, protocol) in SCENARIO_META.items():
            if key not in bt3:
                continue
            sc = bt3[key]
            raw_spear = sc.get("spearman_engine", float("nan"))
            low_signal = key == "mar_2023"
            summary_rows.append(
                {
                    "Event": label.split(" [")[0],
                    "Role": sc["role"],
                    "Protocol": protocol,
                    "N positions": sc.get("n_positions", "—"),
                    "Engine (raw)": ("low signal" if low_signal else f"{raw_spear:+.3f}"),
                    "Engine (Platt)": f"{sc.get('spearman_calibrated', 0):+.3f}",
                    "Logistic": f"{sc.get('spearman_logistic', 0):+.3f}",
                    "LTV rank": f"{sc.get('spearman_ltv_rank', 0):+.3f}",
                    "Threshold": "undefined",
                    "Source": sc.get("source", "—"),
                }
            )

        df_sum = pd.DataFrame(summary_rows)
        st.dataframe(df_sum, use_container_width=True, hide_index=True)
        st.caption(
            "Spearman ρ = rank correlation between engine predictions and observed liquidation rates per LTV bucket. "
            "Threshold predicts 0 for all positions in 0–70% LTV range → undefined rank correlation. "
            "Mar 2023 excluded from avg: only 17 liquidations in range (insufficient signal)."
        )

        # Download summary CSV
        csv = df_sum.to_csv(index=False).encode()
        st.download_button("⬇  Download backtest summary CSV", csv, "silver_almond_backtest_summary.csv", "text/csv")

    elif bt2_path.exists():
        st.info("Showing v2 backtest results. Run `backtest_v3.py` for full 5-event comparison.")
        with open(bt2_path) as f:
            bt = json.load(f)
        # minimal v2 display
        for k in ["june22_ltv_sweep", "may21_ltv_sweep"]:
            if k in bt:
                st.write(f"**{k}**: Brier={bt[k]['brier']}  AUC={bt[k]['auc']}")
    else:
        st.warning("No backtest results found. Run `backtest_v3.py` first.")

# ════════════════════════════════════════════════════════════════════════════════
# TAB 4 — Validation Tests
# ════════════════════════════════════════════════════════════════════════════════
with tab_valid:
    rd_path = pathlib.Path("data/regime_diff_results.json")
    sh_path = pathlib.Path("data/shapley_demo_results.json")
    missing = [p.name for p in [rd_path, sh_path] if not p.exists()]

    if missing:
        st.warning(f"Missing result files: {missing}. Run `validation_tests.py` first.")
    else:
        with open(rd_path) as f:
            rd = json.load(f)
        with open(sh_path) as f:
            sh = json.load(f)

        # ── Section 1: Regime Differentiation ────────────────────────────────
        st.subheader("Test 1 — Regime Differentiation")
        st.caption(
            "Same WETH position swept across 7 LTV points × 3 regimes. "
            "Static threshold (dotted) is flat-0 below 75% regardless of regime."
        )

        regime_labels = rd["regimes"]
        ltv_points = [float(x) for x in rd["results"][list(rd["results"].keys())[0]]]
        ltv_pcts = [lv * 100 for lv in ltv_points]
        static_vals = [rd["static_threshold"][str(lv)] * 100 for lv in ltv_points]

        colors = {"2025_correction": "#4fc3f7", "2022_crash": "#ff7043", "black_swan": "#ab47bc"}

        fig_rd = go.Figure()
        fig_rd.add_trace(
            go.Scatter(
                x=ltv_pcts,
                y=static_vals,
                name="Static threshold",
                mode="lines",
                line=dict(color="#888888", width=2, dash="dot"),
            )
        )
        for regime, label in regime_labels.items():
            probs = [rd["results"][regime][str(lv)]["liq_prob_7d"] * 100 for lv in ltv_points]
            fig_rd.add_trace(
                go.Scatter(
                    x=ltv_pcts,
                    y=probs,
                    name=label,
                    mode="lines+markers",
                    line=dict(color=colors[regime], width=2),
                    marker=dict(size=7),
                )
            )
        fig_rd.update_layout(
            xaxis_title="Initial LTV (%)",
            yaxis_title="7d Liquidation Probability (%)",
            yaxis_range=[0, 105],
            height=380,
            plot_bgcolor="#0e1117",
            paper_bgcolor="#0e1117",
            font_color="#fafafa",
            legend=dict(x=0.02, y=0.98, font_size=11),
            margin=dict(t=20, b=40),
        )
        st.plotly_chart(fig_rd, use_container_width=True)

        focus = rd["focus_ltv"]
        fprobs = rd["focus_probs"]
        fspread = rd["focus_spread"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Focus LTV", f"{focus:.0%}")
        c2.metric("Correction prob", f"{fprobs['2025_correction']:.1%}")
        c3.metric("Crash prob", f"{fprobs['2022_crash']:.1%}")
        c4.metric("Regime spread", f"{fspread:.1%} vs 0% static")

        st.divider()

        # ── Section 2: Shapley Attribution ───────────────────────────────────
        st.subheader("Test 2 — Shapley CVaR Attribution")
        st.caption(
            "Three portfolios. Static threshold silent on all (aggregate LTV < 75%). "
            "Shapley attribution reveals hidden concentration risk. "
            "The **×Col%** column = Shapley share ÷ collateral share — values >1.0 "
            "mean that asset punches above its collateral weight in tail risk."
        )

        PORT_ORDER = ["A_balanced", "B_hidden_driver", "C_quiet_bomb"]
        PORT_COLS = st.columns(len(PORT_ORDER))

        for col_idx, pkey in enumerate(PORT_ORDER):
            if pkey not in sh["portfolios"]:
                continue
            pdata = sh["portfolios"][pkey]
            col = PORT_COLS[col_idx]
            assets = [p["asset"] for p in pdata["positions"]]
            sh_pct = [pdata["shapley_cvar_share"].get(a, 0) * 100 for a in assets]
            cl_pct = [pdata["collateral_weights"].get(a, 0) * 100 for a in assets]
            mult = [pdata["shapley_vs_col_weight"].get(a, 1.0) for a in assets]

            with col:
                st.markdown(f"**{pdata['label'].split('—')[0].strip()}**")
                st.caption(
                    f"Agg LTV: {pdata['aggregate_ltv']:.0%}  |  "
                    f"Static threshold: {pdata['static_threshold']:.0%}  |  "
                    f"Liq Prob 7d: {pdata['liq_prob_7d']:.0%}  |  "
                    f"CVaR: ${pdata['cvar_95']:,.0f}"
                )

                bar_colors = px.colors.qualitative.Pastel[: len(assets)]
                fig_sh = go.Figure()
                fig_sh.add_trace(
                    go.Bar(
                        name="Collateral %",
                        x=assets,
                        y=cl_pct,
                        marker_color=bar_colors,
                        opacity=0.45,
                        text=[f"{v:.0f}%" for v in cl_pct],
                        textposition="inside",
                    )
                )
                fig_sh.add_trace(
                    go.Bar(
                        name="Shapley CVaR %",
                        x=assets,
                        y=sh_pct,
                        marker_color=bar_colors,
                        text=[f"{v:.0f}% ({m:.1f}×)" for v, m in zip(sh_pct, mult)],
                        textposition="outside",
                    )
                )
                fig_sh.update_layout(
                    barmode="group",
                    height=300,
                    yaxis_title="Share (%)",
                    yaxis_range=[0, 110],
                    plot_bgcolor="#0e1117",
                    paper_bgcolor="#0e1117",
                    font_color="#fafafa",
                    showlegend=(col_idx == 0),
                    legend=dict(orientation="h", y=1.15, font_size=9),
                    margin=dict(t=30, b=10, l=20, r=10),
                )
                st.plotly_chart(fig_sh, use_container_width=True)

        st.caption(
            "Portfolio B headline: CRV is 10% of collateral at 70% LTV "
            "(near-threshold) but drives 2.37× its proportional share of tail CVaR. "
            "A static LTV threshold at 30% aggregate LTV produces no signal whatsoever."
        )

        st.divider()
        if st.button("▶  Re-run validation tests (takes ~2 min)", use_container_width=True):
            with st.spinner("Running validation tests..."):
                import subprocess
                import sys

                subprocess.run([sys.executable, "-m", "uv", "run", "python", "validation_tests.py"], check=False)
            st.success("Done — reload the page to see updated results.")


# ════════════════════════════════════════════════════════════════════════════════
# TAB 5 — Liquidation Data
# ════════════════════════════════════════════════════════════════════════════════
with tab_data:
    for fname, label in [
        ("data/aave_june2022_daily.csv", "June 2022 — Aave V2 Liquidations"),
        ("data/aave_may2021_daily.csv", "May 2021 — Aave V2 Liquidations"),
        ("data/aave_v2_nov2022_daily.csv", "Nov 2022 — Aave V2 (FTX Collapse)"),
        ("data/aave_v3_mar2023_daily.csv", "Mar 2023 — Aave V3 (USDC Depeg)"),
        ("data/aave_v3_aug2024_daily.csv", "Aug 2024 — Aave V3 (Black Monday)"),
        ("data/morpho_aug2024_daily.csv", "Aug 2024 — Morpho Blue (Black Monday)"),
        ("data/compound_v2_aug2024_daily.csv", "Aug 2024 — Compound V2 (Black Monday)"),
    ]:
        path = pathlib.Path(fname)
        if not path.exists():
            continue

        df = pd.read_csv(path)
        df["day"] = pd.to_datetime(df["day"]).dt.date
        st.subheader(label)

        daily = df.groupby("day")["liquidation_count"].sum().reset_index()
        fig = px.bar(
            daily, x="day", y="liquidation_count", title="Daily Liquidation Events", color_discrete_sequence=["#00b4d8"]
        )
        fig.update_layout(
            height=280, plot_bgcolor="#0e1117", paper_bgcolor="#0e1117", font_color="#fafafa", margin=dict(t=40, b=20)
        )
        st.plotly_chart(fig, use_container_width=True)

        col_a, col_b = st.columns(2)
        with col_a:
            top_col = (
                df.groupby("collateral_symbol")["liquidation_count"]
                .sum()
                .sort_values(ascending=False)
                .head(8)
                .reset_index()
            )
            fig2 = px.bar(
                top_col,
                x="liquidation_count",
                y="collateral_symbol",
                orientation="h",
                title="Top Collateral Seized",
                color_discrete_sequence=["#ff6b6b"],
            )
            fig2.update_layout(
                height=280,
                plot_bgcolor="#0e1117",
                paper_bgcolor="#0e1117",
                font_color="#fafafa",
                margin=dict(t=40, b=20),
            )
            st.plotly_chart(fig2, use_container_width=True)

        with col_b:
            top_debt = (
                df.groupby("debt_symbol")["liquidation_count"].sum().sort_values(ascending=False).head(8).reset_index()
            )
            fig3 = px.bar(
                top_debt,
                x="liquidation_count",
                y="debt_symbol",
                orientation="h",
                title="Top Debt Repaid",
                color_discrete_sequence=["#ffa500"],
            )
            fig3.update_layout(
                height=280,
                plot_bgcolor="#0e1117",
                paper_bgcolor="#0e1117",
                font_color="#fafafa",
                margin=dict(t=40, b=20),
            )
            st.plotly_chart(fig3, use_container_width=True)

        with st.expander("Raw data"):
            st.dataframe(df, use_container_width=True, hide_index=True)
        st.divider()
