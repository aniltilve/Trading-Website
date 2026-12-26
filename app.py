"""Crypto & Stock LTCG Max Returns — Standalone Streamlit App."""

from __future__ import annotations

import re
from datetime import date

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ltcg_engine import (
    analyze_ltcg_by_day,
    build_summary_table,
    completed_calendar_years,
    fetch_all_prices,
    get_bitcoin_years,
    get_eligible_community_assets,
)
from stock_engine import (
    STOCK_START_DATE,
    TOP_LARGE_CAP,
    fetch_all_stock_prices,
    get_russell_2000_universe,
    get_russell_3000_universe,
    get_sp500_universe,
    get_wilshire_5000_universe,
)

st.set_page_config(
    page_title="Crypto & Stock LTCG Max Returns — Scanner",
    page_icon="📅",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .stApp { background-color: #0B0E14; color: #E8ECF2; }
        div[data-testid="stMetric"] {
            background-color: #131822;
            border: 1px solid #1E2534;
            border-radius: 10px;
            padding: 12px 16px;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(ttl=86400, show_spinner=False)
def cached_bitcoin_years() -> int:
    return get_bitcoin_years()


@st.cache_data(ttl=86400, show_spinner="Discovering CoinMetrics Community assets...")
def cached_eligible_assets(min_samples: int = 2) -> dict[str, str]:
    return get_eligible_community_assets(min_samples=min_samples)


@st.cache_data(ttl=21600, show_spinner=False)
def load_prices_with_progress(asset_tuple: tuple[str, ...]) -> dict[str, pd.DataFrame]:
    prog = st.progress(0, text="Fetching CoinMetrics batches: 0 / ?...")

    def _on_progress(completed: int, total: int) -> None:
        pct = int(completed * 100 / max(total, 1))
        prog.progress(pct, text=f"Fetching CoinMetrics batches: {completed} / {total}...")

    data = fetch_all_prices(list(asset_tuple), progress_cb=_on_progress)
    prog.empty()
    return data


@st.cache_data(ttl=86400, show_spinner="Loading S&P 500 & ETF universe...")
def cached_sp500_universe() -> dict[str, str]:
    return get_sp500_universe()


@st.cache_data(ttl=86400, show_spinner="Loading Russell 2000 (~2,000) universe...")
def cached_russell_2000_universe() -> dict[str, str]:
    return get_russell_2000_universe()


@st.cache_data(ttl=86400, show_spinner="Loading Russell 3000 (~3,000) universe...")
def cached_russell_3000_universe() -> dict[str, str]:
    return get_russell_3000_universe()


@st.cache_data(ttl=86400, show_spinner="Loading Wilshire 5000 (~5,000) universe...")
def cached_wilshire_5000_universe() -> dict[str, str]:
    return get_wilshire_5000_universe()


@st.cache_data(ttl=21600, show_spinner=False)
def load_stock_prices_with_progress(
    ticker_tuple: tuple[str, ...],
    cache_ver: str = "v6_broad_universes",
) -> tuple[dict[str, pd.DataFrame], dict[str, int]]:
    prog = st.progress(0, text=f"Fetching {len(ticker_tuple):,d} stock histories (yfinance + fallbacks)...")

    def _on_progress(completed: int, total: int, msg: str) -> None:
        pct = int(completed * 100 / max(total, 1))
        prog.progress(pct, text=f"Fetching stocks ({completed}/{total}): {msg}")

    data, counts = fetch_all_stock_prices(list(ticker_tuple), progress_cb=_on_progress)
    prog.empty()
    return data, counts


@st.cache_data(ttl=21600, show_spinner=False)
def cached_summary_table(
    asset_class: str,
    universe_key: str,
    ltcg_tax_rate: float,
    min_samples: int,
    decay_lambda: float,
    ref_date_iso: str,
    _assets_map: dict[str, str],
    _prices_map: dict[str, pd.DataFrame],
    cache_ver: str = "v6_broad_universes",
) -> pd.DataFrame:
    return build_summary_table(
        assets_map=_assets_map,
        prices_map=_prices_map,
        ltcg_tax_rate=ltcg_tax_rate,
        min_samples=min_samples,
        decay_lambda=decay_lambda,
        ref_date=date.fromisoformat(ref_date_iso),
    )


with st.sidebar:
    asset_class = st.radio("Asset Class", ["Crypto", "Stocks"], index=0, horizontal=True)

    stock_universe = "Top 100 Large Cap & ETFs"
    custom_tickers_raw = ""
    STOCK_UNIVERSES = [
        "Top 100 Large Cap & ETFs",
        "S&P 500 + ETFs (~515)",
        "Russell 2000 (~2,000)",
        "Russell 3000 (~3,000)",
        "Wilshire 5000 (~5,000)",
    ]
    if asset_class == "Stocks":
        stock_universe = st.selectbox(
            "Stock Universe",
            STOCK_UNIVERSES,
            index=0,
        )
        if stock_universe in ("Russell 2000 (~2,000)", "Russell 3000 (~3,000)", "Wilshire 5000 (~5,000)"):
            st.caption("First uncached download takes ~1-3 min, then stays cached for 6 hours.")
        custom_tickers_raw = st.text_input(
            "Add Custom Tickers",
            placeholder="e.g. RIVN, SOFI, ARM",
            help="Comma or space separated US stock/ETF tickers to include in the scan.",
        )

    st.divider()
    st.markdown("## Strategy Parameters")
    ltcg_tax_pct = st.selectbox(
        "IRS LTCG Tax Bracket",
        options=[0, 15, 20],
        index=1,
        format_func=lambda x: f"{x}%",
    )
    ltcg_tax_rate = ltcg_tax_pct / 100.0

    if asset_class == "Crypto":
        max_cycles = max(3, int(cached_bitcoin_years()))
    else:
        max_cycles = max(3, int(completed_calendar_years(date(1998, 1, 1), date.today())))

    min_samples = st.slider(
        "Min Historical Cycles (Years)",
        min_value=2,
        max_value=max_cycles,
        value=min(3, max_cycles),
        key=f"min_samples_{asset_class}",
        help=f"Minimum completed 1-year+1-day LTCG cycles required (max {max_cycles} yrs for {asset_class}).",
    )
    decay_lambda = st.slider(
        "Exp. Decay Factor (λ)",
        min_value=0.50,
        max_value=1.00,
        value=0.95,
        step=0.01,
        help="Normalized exponential decay factor per year (λ=0.95 ≈ 13.5-year half-life; weights sum to 1).",
    )

    st.divider()
    st.markdown("### Sorting Controls")
    SORTABLE_COLS = [
        "Days Until Buy",
        "Next Buy Date",
        "Next Sell Date",
        "Avg After-Tax Return (%)",
        "Weighted Avg After-Tax Return (%)",
        "Median After-Tax Return (%)",
        "Win Rate (%)",
        "Cycles Tested (Yrs)",
        "Avg Hold (Days)",
        "Min Hold (Days)",
        "Max Hold (Days)",
        "Latest Price (USD)",
        "History Start",
        "History End",
    ]
    sort_col = st.selectbox("Sort Table By", SORTABLE_COLS, index=0)
    sort_dir = st.radio("Sort Order", ["Min -> Max (Ascending)", "Max -> Min (Descending)"], index=0)
    ascending = sort_dir.startswith("Min")

    st.divider()
    if st.button(f"Refresh {asset_class} Data", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

today = date.today()
st.title("Crypto & Stock LTCG Optimal Buy & Sell Date Scanner")

if asset_class == "Crypto":
    assets_map = cached_eligible_assets(min_samples=2)
    if not assets_map:
        st.error("No eligible CoinMetrics Community assets were returned. Please try again.")
        st.stop()

    asset_list = tuple(assets_map.keys())
    universe_key = "coinmetrics"
    prices_map = load_prices_with_progress(asset_list)
    caption_text = (
        f"All eligible CoinMetrics Community API crypto assets · Minimum-hold IRS LTCG (+1 year + 1 day) · "
        f"Tax rate: {ltcg_tax_pct}% · Reference date: {today.isoformat()}"
    )
else:
    if stock_universe == "S&P 500 + ETFs (~515)":
        assets_map = dict(cached_sp500_universe())
    elif stock_universe == "Russell 2000 (~2,000)":
        assets_map = dict(cached_russell_2000_universe())
    elif stock_universe == "Russell 3000 (~3,000)":
        assets_map = dict(cached_russell_3000_universe())
    elif stock_universe == "Wilshire 5000 (~5,000)":
        assets_map = dict(cached_wilshire_5000_universe())
    else:
        assets_map = dict(sorted(TOP_LARGE_CAP.items(), key=lambda kv: kv[0]))

    custom_syms = [
        t.strip().upper().replace(".", "-")
        for t in re.split(r"[\s,;]+", custom_tickers_raw.strip())
        if t.strip()
    ]
    for sym in custom_syms:
        assets_map.setdefault(sym, sym)

    if not assets_map:
        st.error("No stock tickers available. Please check the universe or custom tickers.")
        st.stop()

    asset_list = tuple(sorted(assets_map.keys()))
    universe_key = f"{stock_universe}|{','.join(asset_list)}"
    prices_map, source_counts = load_stock_prices_with_progress(asset_list, cache_ver="v6_broad_universes")
    src_breakdown = (
        f"yfinance: {source_counts.get('yfinance', 0)}, "
        f"Stooq: {source_counts.get('stooq', 0)}, "
        f"Yahoo v8: {source_counts.get('yahoo_v8', 0)}"
    )
    caption_text = (
        f"{stock_universe} ({len(assets_map)} tickers) · Start >= {STOCK_START_DATE} · Minimum-hold IRS LTCG (+1 year + 1 day) · "
        f"Tax rate: {ltcg_tax_pct}% · Reference date: {today.isoformat()} · Sources ({src_breakdown})"
    )

st.caption(caption_text)

with st.spinner("Computing LTCG optimal buy & sell dates..."):
    df_all = cached_summary_table(
        asset_class=asset_class,
        universe_key=universe_key,
        ltcg_tax_rate=ltcg_tax_rate,
        min_samples=min_samples,
        decay_lambda=decay_lambda,
        ref_date_iso=today.isoformat(),
        _assets_map=assets_map,
        _prices_map=prices_map,
        cache_ver="v6_broad_universes",
    )

if df_all.empty:
    st.warning("No assets satisfied the minimum historical cycles filter. Try lowering Min Historical Cycles.")
    st.stop()

soonest = df_all.sort_values("Days Until Buy", ascending=True).iloc[0]
top_ret = df_all.sort_values("Avg After-Tax Return (%)", ascending=False).iloc[0]

k1, k2, k3, k4 = st.columns(4)
k1.metric("Eligible Assets Analyzed", f"{len(df_all):,d}")
k2.metric("Soonest Optimal Buy", f"{soonest['Asset']} ({soonest['Next Buy Date']})", f"In {int(soonest['Days Until Buy'])} days")
k3.metric("Highest Avg After-Tax Return", f"{top_ret['Asset']} ({top_ret['Avg After-Tax Return (%)']:+,.1f}%)", f"Buy {top_ret['Buy Day (MM-DD)']}")
k4.metric("Median Avg Return (All)", f"{df_all['Avg After-Tax Return (%)'].median():+,.1f}%")

search_placeholder = (
    "e.g. BTC, Solana, ETH, DOGE..."
    if asset_class == "Crypto"
    else "e.g. AAPL, NVDA, SPY, Apple..."
)
search_q = st.text_input("Search Asset or Name", placeholder=search_placeholder).strip().lower()

with st.expander("Min / Max Column Range Filters (Dates & Numbers)", expanded=False):
    f1, f2, f3 = st.columns(3)
    min_days, max_days = int(df_all["Days Until Buy"].min()), int(df_all["Days Until Buy"].max())
    days_range = f1.slider(
        "Days Until Buy Date",
        min_value=min_days,
        max_value=max(max_days, min_days + 1),
        value=(min_days, max_days),
    )

    min_buy_dt, max_buy_dt = df_all["Next Buy Date"].min(), df_all["Next Buy Date"].max()
    buy_dt_range = f2.date_input("Next Buy Date Range", value=(min_buy_dt, max_buy_dt), min_value=min_buy_dt, max_value=max_buy_dt)

    min_sell_dt, max_sell_dt = df_all["Next Sell Date"].min(), df_all["Next Sell Date"].max()
    sell_dt_range = f3.date_input("Next Sell Date Range", value=(min_sell_dt, max_sell_dt), min_value=min_sell_dt, max_value=max_sell_dt)

    f4, f5, f6 = st.columns(3)
    ret_lo, ret_hi = float(df_all["Avg After-Tax Return (%)"].min()), float(df_all["Avg After-Tax Return (%)"].max())
    avg_ret_range = f4.slider(
        "Avg After-Tax Return (%)",
        min_value=float(round(ret_lo - 1.0, 1)),
        max_value=float(round(ret_hi + 1.0, 1)),
        value=(float(round(ret_lo - 1.0, 1)), float(round(ret_hi + 1.0, 1))),
    )
    win_range = f5.slider("Win Rate (%)", min_value=0.0, max_value=100.0, value=(0.0, 100.0))
    cyc_lo, cyc_hi = int(df_all["Cycles Tested (Yrs)"].min()), int(df_all["Cycles Tested (Yrs)"].max())
    cyc_range = f6.slider(
        "Historical Cycles Tested (Yrs)",
        min_value=cyc_lo,
        max_value=max(cyc_hi, cyc_lo + 1),
        value=(cyc_lo, cyc_hi),
    )

filtered = df_all.copy()
if search_q:
    filtered = filtered[
        filtered["Asset"].str.lower().str.contains(search_q, na=False)
        | filtered["Name"].str.lower().str.contains(search_q, na=False)
    ]

filtered = filtered[
    (filtered["Days Until Buy"] >= days_range[0])
    & (filtered["Days Until Buy"] <= days_range[1])
    & (filtered["Avg After-Tax Return (%)"] >= avg_ret_range[0])
    & (filtered["Avg After-Tax Return (%)"] <= avg_ret_range[1])
    & (filtered["Win Rate (%)"] >= win_range[0])
    & (filtered["Win Rate (%)"] <= win_range[1])
    & (filtered["Cycles Tested (Yrs)"] >= cyc_range[0])
    & (filtered["Cycles Tested (Yrs)"] <= cyc_range[1])
]
if isinstance(buy_dt_range, tuple) and len(buy_dt_range) == 2:
    filtered = filtered[(filtered["Next Buy Date"] >= buy_dt_range[0]) & (filtered["Next Buy Date"] <= buy_dt_range[1])]
if isinstance(sell_dt_range, tuple) and len(sell_dt_range) == 2:
    filtered = filtered[(filtered["Next Sell Date"] >= sell_dt_range[0]) & (filtered["Next Sell Date"] <= sell_dt_range[1])]

filtered = filtered.sort_values(sort_col, ascending=ascending, na_position="last").reset_index(drop=True)

st.markdown(f"### Optimal Buy & Sell Dates ({len(filtered):,d} assets)")
st.caption("Click any column header to sort Min <-> Max directly, or use the Sort Controls in the sidebar.")

st.dataframe(
    filtered,
    use_container_width=True,
    hide_index=True,
    height=560,
    column_config={
        "Asset": st.column_config.TextColumn("Asset", width="small"),
        "Name": st.column_config.TextColumn("Name", width="medium"),
        "Next Buy Date": st.column_config.DateColumn("Next Buy Date", format="YYYY-MM-DD"),
        "Days Until Buy": st.column_config.NumberColumn("Days Until Buy", format="%d days"),
        "Next Sell Date": st.column_config.DateColumn("Next Sell Date", format="YYYY-MM-DD"),
        "Avg After-Tax Return (%)": st.column_config.NumberColumn("Avg After-Tax Return (%)", format="%.2f%%"),
        "Weighted Avg After-Tax Return (%)": st.column_config.NumberColumn("Weighted Avg After-Tax Return (%)", format="%.2f%%"),
        "Median After-Tax Return (%)": st.column_config.NumberColumn("Median After-Tax Return (%)", format="%.2f%%"),
        "Win Rate (%)": st.column_config.NumberColumn("Win Rate (%)", format="%.1f%%"),
        "Cycles Tested (Yrs)": st.column_config.NumberColumn("Cycles Tested", format="%d yrs"),
        "Avg Hold (Days)": st.column_config.NumberColumn("Avg Hold", format="%.1f d"),
        "Min Hold (Days)": st.column_config.NumberColumn("Min Hold", format="%d d"),
        "Max Hold (Days)": st.column_config.NumberColumn("Max Hold", format="%d d"),
        "Latest Price (USD)": st.column_config.NumberColumn("Latest Price", format="$%.4f"),
        "History Start": st.column_config.DateColumn("History Start", format="YYYY-MM-DD"),
        "History End": st.column_config.DateColumn("History End", format="YYYY-MM-DD"),
    },
)

csv_prefix = "crypto" if asset_class == "Crypto" else "stocks"
st.download_button(
    "Download Table as CSV",
    data=filtered.to_csv(index=False).encode("utf-8"),
    file_name=f"{csv_prefix}_ltcg_optimal_dates_{today.isoformat()}.csv",
    mime="text/csv",
)

if not filtered.empty:
    st.divider()
    st.markdown("### Calendar Return Drill-Down (All 365 Buy Days)")
    selected_asset = st.selectbox(
        "Inspect full calendar return profile for:",
        options=filtered["Asset"].tolist(),
        format_func=lambda s: f"{s} — {assets_map.get(s, s)}",
    )
    best_row, all_days_df = analyze_ltcg_by_day(
        prices_map[selected_asset],
        ltcg_tax_rate=ltcg_tax_rate,
        min_samples=min_samples,
        decay_lambda=decay_lambda,
    )
    if not all_days_df.empty:
        colors = ["#00C896" if d == best_row["buy_day"] else "#2962FF" for d in all_days_df["buy_day"]]
        fig = go.Figure(
            go.Bar(
                x=all_days_df["buy_day"],
                y=all_days_df["avg_after_tax_return_pct"],
                marker_color=colors,
                hovertemplate="Buy %{x} -> Avg After-Tax Return: %{y:.2f}%<extra></extra>",
            )
        )
        fig.update_layout(
            title=f"{selected_asset} — Avg After-Tax LTCG Return by Buy Day (Best: {best_row['buy_day']} -> {best_row['avg_after_tax_return_pct']:+.2f}%)",
            height=380,
            paper_bgcolor="#131822",
            plot_bgcolor="#0E131D",
            font=dict(color="#E8ECF2"),
            xaxis=dict(title="Buy Day (MM-DD)", gridcolor="#1E2534"),
            yaxis=dict(title="Avg After-Tax Return (%)", ticksuffix="%", gridcolor="#1E2534", side="right"),
            margin=dict(l=16, r=64, t=52, b=40),
        )
        st.plotly_chart(fig, use_container_width=True, config={"displaylogo": False})
