"""Crypto & Stock LTCG Max Returns — Standalone Streamlit App."""

from __future__ import annotations

import json
import math
import os
import re
from datetime import date

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ltcg_engine import (
    EQUITY_START_DATE,
    EXCLUDED_EQUITY_SELL_WINDOWS,
    STALE_DAYS_THRESHOLD,
    analyze_ltcg_by_day,
    build_summary_table,
    completed_calendar_years,
    compute_next_buy_sell_dates,
    fetch_all_prices,
    get_bitcoin_years,
    get_eligible_community_assets,
    max_equity_ltcg_cycles,
)
from stock_engine import (
    FLAGSHIP_MUTUAL_FUNDS,
    STOCK_START_DATE,
    fetch_all_mutual_fund_prices,
    fetch_all_stock_prices,
    get_sp500_universe,
)

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT_DIR, "data")
CRYPTO_PARQUET = os.path.join(DATA_DIR, "crypto_snapshot.parquet")
STOCKS_PARQUET = os.path.join(DATA_DIR, "stocks_snapshot.parquet")
MUTUAL_FUNDS_PARQUET = os.path.join(DATA_DIR, "mutual_funds_snapshot.parquet")
METADATA_PATH = os.path.join(DATA_DIR, "metadata.json")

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
        [data-testid="stDataFrame"] th,
        [data-testid="stDataFrame"] [role="columnheader"],
        [data-testid="stTable"] th {
            white-space: normal !important;
            word-wrap: break-word !important;
            overflow-wrap: break-word !important;
            line-height: 1.2 !important;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


def fmt_pct(v) -> str:
    if pd.isna(v):
        return ""
    r = round(float(v), 2)
    if r == 0.0:
        r = 0.0
    if r == int(r):
        return f"{int(r)}%"
    return f"{r:.2f}".rstrip("0").rstrip(".") + "%"


def fmt_num(v, decimals: int = 2) -> str:
    if pd.isna(v):
        return ""
    r = round(float(v), decimals)
    if r == 0.0:
        r = 0.0
    if r == int(r):
        return f"{int(r)}"
    return f"{r:.{decimals}f}".rstrip("0").rstrip(".")


def fmt_price(v) -> str:
    if pd.isna(v):
        return ""
    fv = float(v)
    if fv == 0.0:
        return "$" + "0.00"
    if abs(fv) >= 0.01:
        return "$" + f"{fv:,.2f}"
    decimals = -int(math.floor(math.log10(abs(fv)))) + 2
    return ("$" + f"{fv:.{decimals}f}").rstrip("0").rstrip(".")


def _autofit_col_width(
    header: str,
    formatted_series: pd.Series | None = None,
    min_px: int = 68,
    max_px: int = 260,
) -> int:
    max_len = len(header) + 1
    if formatted_series is not None and not formatted_series.empty:
        sample = formatted_series.iloc[:500].astype(str)
        if not sample.empty:
            max_len = max(max_len, int(sample.str.len().max()))
    return int(min(max_px, max(min_px, round(max_len * 6.7 + 24))))


@st.cache_data(ttl=3600, show_spinner=False)
def load_snapshot_metadata(cat_key: str, mtime: float) -> dict:
    cat_path = os.path.join(DATA_DIR, f"metadata_{cat_key}.json")
    if os.path.exists(cat_path):
        try:
            with open(cat_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    if os.path.exists(METADATA_PATH):
        try:
            with open(METADATA_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


@st.cache_data(ttl=300, show_spinner=False)
def load_delisted_stale_assets(cat_key: str, mtime: float) -> list[dict]:
    cat_path = os.path.join(DATA_DIR, f"delisted_{cat_key}.json")
    if os.path.exists(cat_path):
        try:
            with open(cat_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return list(data.get("assets", []))
        except Exception:
            return []
    legacy_path = os.path.join(DATA_DIR, "delisted_stale_assets.json")
    if os.path.exists(legacy_path):
        try:
            with open(legacy_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return list(data.get(cat_key, []))
        except Exception:
            return []
    return []


@st.cache_data(ttl=3600, show_spinner=False)
def load_parquet_snapshot(path: str, mtime: float) -> pd.DataFrame:
    return pd.read_parquet(path)


@st.cache_data(ttl=21600, show_spinner=False)
def load_single_asset_history(asset_class: str, symbol: str) -> pd.DataFrame | None:
    if asset_class == "Crypto":
        data = fetch_all_prices([symbol])
        return data.get(symbol)
    if asset_class == "Mutual Funds":
        data, _ = fetch_all_mutual_fund_prices([symbol])
        return data.get(symbol)
    data, _ = fetch_all_stock_prices([symbol])
    return data.get(symbol)


@st.cache_data(ttl=21600, show_spinner=False)
def load_custom_stock_prices(ticker_tuple: tuple[str, ...]) -> tuple[dict[str, pd.DataFrame], dict[str, int]]:
    return fetch_all_stock_prices(list(ticker_tuple))


@st.cache_data(ttl=86400, show_spinner="Discovering CoinMetrics Community assets...")
def cached_eligible_assets(min_samples: int = 2) -> dict[str, str]:
    return get_eligible_community_assets(min_samples=min_samples)


@st.cache_data(ttl=86400, show_spinner=False)
def cached_bitcoin_years() -> int:
    return get_bitcoin_years()


@st.cache_data(ttl=86400, show_spinner="Loading S&P 500 + ETFs universe...")
def cached_sp500_universe() -> dict[str, str]:
    return get_sp500_universe()


@st.cache_data(ttl=21600, show_spinner=False)
def load_prices_with_progress(asset_tuple: tuple[str, ...]) -> dict[str, pd.DataFrame]:
    prog = st.progress(0, text=f"Fetching daily CoinMetrics PriceUSD for {len(asset_tuple):,d} assets...")

    def _on_progress(completed: int, total: int) -> None:
        pct = int(completed * 100 / max(total, 1))
        prog.progress(pct, text=f"Fetching CoinMetrics batches: {completed}/{total} ({pct}%)")

    data = fetch_all_prices(list(asset_tuple), progress_cb=_on_progress)
    prog.empty()
    return data


@st.cache_data(ttl=21600, show_spinner=False)
def load_stock_prices_with_progress(
    ticker_tuple: tuple[str, ...],
    cache_ver: str = "v8_hsm",
) -> tuple[dict[str, pd.DataFrame], dict[str, int]]:
    prog = st.progress(0, text=f"Fetching {len(ticker_tuple):,d} stock histories (yfinance + fallbacks)...")

    def _on_progress(completed: int, total: int, msg: str) -> None:
        pct = int(completed * 100 / max(total, 1))
        prog.progress(pct, text=f"Fetching stocks ({completed}/{total}): {msg}")

    data, counts = fetch_all_stock_prices(list(ticker_tuple), progress_cb=_on_progress)
    prog.empty()
    return data, counts


@st.cache_data(ttl=21600, show_spinner=False)
def load_mutual_fund_prices_with_progress(
    ticker_tuple: tuple[str, ...],
    cache_ver: str = "v8_mf_parquet",
) -> tuple[dict[str, pd.DataFrame], dict[str, int]]:
    prog = st.progress(0, text=f"Fetching {len(ticker_tuple):,d} mutual fund histories (yfinance + fallbacks)...")

    def _on_progress(completed: int, total: int, msg: str) -> None:
        pct = int(completed * 100 / max(total, 1))
        prog.progress(pct, text=f"Fetching mutual funds ({completed}/{total}): {msg}")

    data, counts = fetch_all_mutual_fund_prices(list(ticker_tuple), progress_cb=_on_progress)
    prog.empty()
    return data, counts


@st.cache_data(ttl=3600, show_spinner=False)
def cached_summary_table(
    asset_class: str,
    universe_key: str,
    min_samples: int,
    ref_date_iso: str,
    _assets_map: dict[str, str],
    _prices_map: dict[str, pd.DataFrame],
    cache_ver: str = "v10_pretax",
    excluded_sell_windows: tuple[tuple[str, str], ...] | None = None,
    min_buy_date: str | None = None,
) -> pd.DataFrame:
    return build_summary_table(
        _assets_map,
        _prices_map,
        min_samples=min_samples,
        ref_date=date.fromisoformat(ref_date_iso),
        excluded_sell_windows=excluded_sell_windows,
        min_buy_date=min_buy_date,
    )


def prepare_snapshot_table(
    snap_df: pd.DataFrame,
    min_samples: int,
    today: date,
) -> pd.DataFrame:
    _cyc_col = "Number of Cycles Tested" if "Number of Cycles Tested" in snap_df.columns else "Cycles Tested (Yrs)"
    if "Tax Rate" in snap_df.columns:
        sub = snap_df[(snap_df["Tax Rate"] == 0.0) & (snap_df[_cyc_col] >= min_samples)].copy()
    else:
        sub = snap_df[snap_df[_cyc_col] >= min_samples].copy()
    if sub.empty:
        return pd.DataFrame()
    sub = sub.rename(
        columns={
            "Avg After-Tax Return (%)": "Avg Return (%)",
            "Median After-Tax Return (%)": "Median Return (%)",
            "Modal After-Tax Return (%)": "Modal Return (%)",
        }
    )

    unique_days = sub["Buy Day (MM-DD)"].dropna().unique()
    date_lookup = {mmdd: compute_next_buy_sell_dates(str(mmdd), ref_date=today) for mmdd in unique_days}
    mapped = sub["Buy Day (MM-DD)"].map(date_lookup)
    sub["Next Buy Date"] = [m[0] for m in mapped]
    sub["Next Sell Date"] = [m[1] for m in mapped]
    sub["Days Until Buy"] = [int(m[2]) for m in mapped]

    for dt_col in ("History Start", "History End"):
        if dt_col in sub.columns:
            sub[dt_col] = pd.to_datetime(sub[dt_col], errors="coerce").dt.date

    if "Tax Rate" in sub.columns:
        sub = sub.drop(columns=["Tax Rate"])

    return sub.sort_values("Days Until Buy", ascending=True).reset_index(drop=True)


today = date.today()
with st.sidebar:
    asset_class = st.radio("Asset Class", ["Crypto", "Stocks", "Mutual Funds"], index=0, horizontal=True)
    excluded_sell_windows = None if asset_class == "Crypto" else EXCLUDED_EQUITY_SELL_WINDOWS
    min_buy_date = None if asset_class == "Crypto" else EQUITY_START_DATE

    _cat_key = (
        "crypto"
        if asset_class == "Crypto"
        else ("mutual_funds" if asset_class == "Mutual Funds" else "stocks")
    )
    _cat_meta_path = os.path.join(DATA_DIR, f"metadata_{_cat_key}.json")
    _meta_file = _cat_meta_path if os.path.exists(_cat_meta_path) else METADATA_PATH
    meta_mtime = os.path.getmtime(_meta_file) if os.path.exists(_meta_file) else 0.0
    metadata = load_snapshot_metadata(_cat_key, meta_mtime)

    custom_tickers_raw = ""
    if asset_class in ("Stocks", "Mutual Funds"):
        custom_placeholder = "e.g. VFIAX, FXAIX, VTSAX" if asset_class == "Mutual Funds" else "e.g. RIVN, SOFI, ARM"
        custom_help = (
            "Precomputed US mutual funds load automatically. Add extra symbols here to fetch on-demand."
            if asset_class == "Mutual Funds"
            else "All precomputed US stocks load automatically. Add extra symbols here to fetch on-demand."
        )
        custom_tickers_raw = st.text_input(
            "Add Custom Tickers (Optional)",
            placeholder=custom_placeholder,
            help=custom_help,
        )

    st.divider()
    st.markdown("## Strategy Parameters")

    if asset_class == "Crypto":
        if os.path.exists(CRYPTO_PARQUET):
            _c_snap = load_parquet_snapshot(CRYPTO_PARQUET, os.path.getmtime(CRYPTO_PARQUET))
            _btc_col = "Ticker" if "Ticker" in _c_snap.columns else "Asset"
            _cyc_col = "Number of Cycles Tested" if "Number of Cycles Tested" in _c_snap.columns else "Cycles Tested (Yrs)"
            _btc_rows = _c_snap[_c_snap[_btc_col] == "BTC"]
            max_cycles = max(3, int(_btc_rows[_cyc_col].max())) if not _btc_rows.empty else max(3, int(cached_bitcoin_years()))
        else:
            max_cycles = max(3, int(cached_bitcoin_years()))
    else:
        max_cycles = max(3, int(max_equity_ltcg_cycles(today)))

    min_samples = st.slider(
        "Min Historical Cycles (Years)",
        min_value=2,
        max_value=max_cycles,
        value=min(3, max_cycles),
        key=f"min_samples_{asset_class}",
        help=f"Minimum completed 1-year+1-day LTCG cycles required for a buy day (max {max_cycles} yrs for {asset_class}).",
    )


    st.divider()
    st.markdown("### Sorting Controls")
    SORTABLE_COLS = [
        "Days Until Buy",
        "Next Buy Date",
        "Next Sell Date",
        "Composite Score",
        "Avg Return (%)",
        "Median Return (%)",
        "Modal Return (%)",
        "Win Rate (%)",
        "Number of Cycles Tested",
        "Avg Hold (Days)",
        "Latest Price (USD)",
        "History Start",
        "History End",
    ]
    sort_col = st.selectbox("Sort Table By", SORTABLE_COLS, index=0)
    sort_dir = st.radio("Sort Order", ["Min -> Max (Ascending)", "Max -> Min (Descending)"], index=0)
    ascending = sort_dir.startswith("Min")

    st.divider()
    if st.button("Refresh Data", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

st.title("Crypto, Stock & Mutual Fund LTCG Optimal Buy & Sell Date Scanner")

prices_map: dict[str, pd.DataFrame] = {}
assets_map: dict[str, str] = {}
df_all = pd.DataFrame()
snapshot_path = (
    CRYPTO_PARQUET
    if asset_class == "Crypto"
    else (MUTUAL_FUNDS_PARQUET if asset_class == "Mutual Funds" else STOCKS_PARQUET)
)
use_snapshot = os.path.exists(snapshot_path)
snap_raw = pd.DataFrame()
if use_snapshot:
    snap_raw = load_parquet_snapshot(snapshot_path, os.path.getmtime(snapshot_path))
    if snap_raw.empty or (
        "Modal Return (%)" not in snap_raw.columns
        and "Modal After-Tax Return (%)" not in snap_raw.columns
    ):
        use_snapshot = False
        if not snap_raw.empty:
            st.info(
                "Precomputed snapshot uses a legacy schema; computing pre-tax LTCG returns live until the nightly snapshot refreshes."
            )

if use_snapshot:
    df_all = prepare_snapshot_table(snap_raw, min_samples=min_samples, today=today)

    if asset_class == "Crypto":
        updated_str = metadata.get("updated_utc") or metadata.get("crypto_updated_utc", "N/A")
        caption_text = (
            f"Precomputed nightly snapshot \u00b7 Updated: {updated_str} \u00b7 "
            f"CoinMetrics Community API crypto assets \u00b7 Pre-Tax LTCG (> 1 year, exact IRS leap-year rule) \u00b7 "
            f"Reference date: {today.isoformat()}"
        )
    else:
        custom_syms = [
            t.strip().upper().replace(".", "-")
            for t in re.split(r"[\s,;]+", custom_tickers_raw.strip())
            if t.strip()
        ]
        _raw_ticker_col = "Ticker" if "Ticker" in snap_raw.columns else "Asset"
        existing_syms = set(snap_raw[_raw_ticker_col].unique())
        extra_syms = [s for s in dict.fromkeys(custom_syms) if s not in existing_syms]
        if extra_syms:
            with st.spinner(f"Fetching custom tickers ({', '.join(extra_syms)})..."):
                extra_prices, _ = load_custom_stock_prices(tuple(extra_syms))
                extra_map = {s: s for s in extra_syms}
                df_extra = build_summary_table(
                    assets_map=extra_map,
                    prices_map=extra_prices,
                    min_samples=min_samples,
                    ref_date=today,
                    excluded_sell_windows=excluded_sell_windows,
                    min_buy_date=min_buy_date,
                )
                prices_map.update(extra_prices)
                if not df_extra.empty:
                    df_all = pd.concat([df_all, df_extra], ignore_index=True) if not df_all.empty else df_extra
                    df_all = df_all.sort_values("Days Until Buy", ascending=True).reset_index(drop=True)

        if asset_class == "Mutual Funds":
            updated_str = metadata.get("updated_utc") or metadata.get("mutual_funds_updated_utc", "N/A")
            universe_desc = "SEC + flagship US mutual funds"
        else:
            updated_str = metadata.get("updated_utc") or metadata.get("stocks_updated_utc", "N/A")
            universe_desc = "All US Equities & Major ETFs"
        caption_text = (
            f"Precomputed nightly snapshot ({universe_desc}) \u00b7 Updated: {updated_str} \u00b7 "
            f"Start >= {STOCK_START_DATE} \u00b7 Excludes sales 1997-07-29 to 1997-12-31 \u00b7 Pre-Tax LTCG (> 1 year, exact IRS leap-year rule) \u00b7 "
            f"Reference date: {today.isoformat()}"
        )

    st.caption(caption_text)
    if not df_all.empty:
        _t_col = "Ticker" if "Ticker" in df_all.columns else "Asset"
        assets_map = dict(zip(df_all[_t_col], df_all["Name"]))

else:
    if asset_class == "Crypto":
        assets_map = cached_eligible_assets(min_samples=2)
        if not assets_map:
            st.error("No eligible CoinMetrics Community assets were returned. Please try again.")
            st.stop()
        asset_list = tuple(assets_map.keys())
        universe_key = "coinmetrics"
        prices_map = load_prices_with_progress(asset_list)
        caption_text = (
            f"Live CoinMetrics Community API fetch \u00b7 Pre-Tax LTCG (> 1 year, exact IRS leap-year rule) \u00b7 "
            f"Reference date: {today.isoformat()}"
        )
    elif asset_class == "Mutual Funds":
        assets_map = dict(FLAGSHIP_MUTUAL_FUNDS)
        custom_syms = [
            t.strip().upper().replace(".", "-")
            for t in re.split(r"[\s,;]+", custom_tickers_raw.strip())
            if t.strip()
        ]
        for sym in custom_syms:
            assets_map.setdefault(sym, sym)
        if not assets_map:
            st.error("No mutual fund tickers selected.")
            st.stop()
        asset_list = tuple(assets_map.keys())
        universe_key = "flagship_mf_live"
        prices_map, source_counts = load_mutual_fund_prices_with_progress(asset_list, cache_ver="v8_mf_parquet")
        src_breakdown = ", ".join(f"{k}: {v}" for k, v in source_counts.items())
        caption_text = (
            f"Live Mutual Fund fetch ({len(asset_list):,d} funds) \u00b7 Start >= {STOCK_START_DATE} \u00b7 "
            f"Excludes sales 1997-07-29 to 1997-12-31 \u00b7 Pre-Tax LTCG (> 1 year, exact IRS leap-year rule) \u00b7 "
            f"Reference date: {today.isoformat()} \u00b7 "
            f"Sources ({src_breakdown})"
        )
    else:
        assets_map = dict(cached_sp500_universe())
        custom_syms = [
            t.strip().upper().replace(".", "-")
            for t in re.split(r"[\s,;]+", custom_tickers_raw.strip())
            if t.strip()
        ]
        for sym in custom_syms:
            assets_map.setdefault(sym, sym)
        if not assets_map:
            st.error("No stock tickers selected.")
            st.stop()
        asset_list = tuple(assets_map.keys())
        universe_key = "sp500_live"
        prices_map, source_counts = load_stock_prices_with_progress(asset_list, cache_ver="v8_hsm")
        src_breakdown = ", ".join(f"{k}: {v}" for k, v in source_counts.items())
        caption_text = (
            f"Live Stock fetch ({len(asset_list):,d} tickers) \u00b7 Start >= {STOCK_START_DATE} \u00b7 "
            f"Excludes sales 1997-07-29 to 1997-12-31 \u00b7 Pre-Tax LTCG (> 1 year, exact IRS leap-year rule) \u00b7 "
            f"Reference date: {today.isoformat()} \u00b7 "
            f"Sources ({src_breakdown})"
        )

    st.caption(caption_text)
    with st.spinner("Computing LTCG optimal buy & sell dates..."):
        df_all = cached_summary_table(
            asset_class=asset_class,
            universe_key=universe_key,
            min_samples=min_samples,
            ref_date_iso=today.isoformat(),
            _assets_map=assets_map,
            _prices_map=prices_map,
            cache_ver="v10_pretax",
            excluded_sell_windows=excluded_sell_windows,
            min_buy_date=min_buy_date,
        )

if df_all.empty:
    st.warning("No assets satisfied the minimum historical cycles filter. Try lowering Min Historical Cycles.")
    st.stop()

df_all = df_all.rename(
    columns={
        "Asset": "Ticker",
        "Cycles Tested (Yrs)": "Number of Cycles Tested",
        "Avg After-Tax Return (%)": "Avg Return (%)",
        "Median After-Tax Return (%)": "Median Return (%)",
        "Modal After-Tax Return (%)": "Modal Return (%)",
    }
)
for _dcol in ("Next Buy Date", "Next Sell Date", "History Start", "History End"):
    if _dcol in df_all.columns:
        df_all[_dcol] = pd.to_datetime(df_all[_dcol], errors="coerce").dt.date

_cat_delisted_path = os.path.join(DATA_DIR, f"delisted_{_cat_key}.json")
_delisted_file = (
    _cat_delisted_path
    if os.path.exists(_cat_delisted_path)
    else os.path.join(DATA_DIR, "delisted_stale_assets.json")
)
_delisted_mtime = os.path.getmtime(_delisted_file) if os.path.exists(_delisted_file) else 0.0
_stale_records = load_delisted_stale_assets(_cat_key, _delisted_mtime)

if "History End" in df_all.columns and not df_all.empty:
    _days_stale = df_all["History End"].apply(
        lambda d: (today - d).days if pd.notna(d) else 0
    )
    _is_stale = _days_stale > STALE_DAYS_THRESHOLD
    if _is_stale.any():
        _existing_stale_syms = {str(r.get("ticker", "")) for r in _stale_records}
        for _, _srow in df_all.loc[_is_stale].iterrows():
            _sym = str(_srow.get("Ticker", ""))
            if _sym and _sym not in _existing_stale_syms:
                _hs = _srow.get("History Start")
                _he = _srow.get("History End")
                _stale_records.append(
                    {
                        "ticker": _sym,
                        "name": str(_srow.get("Name", _sym)),
                        "history_start": _hs.isoformat() if pd.notna(_hs) else "",
                        "history_end": _he.isoformat() if pd.notna(_he) else "",
                        "days_stale": int((today - _he).days) if pd.notna(_he) else 0,
                    }
                )
        df_all = df_all[~_is_stale].copy()
        if df_all.empty:
            st.warning(f"All matching {asset_class.lower()} were stale (> {STALE_DAYS_THRESHOLD} days since last price).")
            st.stop()

if _stale_records:
    stale_df = pd.DataFrame(_stale_records).rename(
        columns={
            "ticker": "Ticker",
            "name": "Name",
            "history_start": "History Start",
            "history_end": "History End",
            "days_stale": "Days Stale",
        }
    )
    for _sdcol in ("History Start", "History End"):
        if _sdcol in stale_df.columns:
            stale_df[_sdcol] = pd.to_datetime(stale_df[_sdcol], errors="coerce").dt.date
    stale_df["Days Stale"] = pd.to_numeric(stale_df["Days Stale"], errors="coerce").fillna(0).astype(int)
    stale_df = stale_df.drop_duplicates(subset=["Ticker"]).sort_values("Ticker").reset_index(drop=True)
else:
    stale_df = pd.DataFrame(columns=["Ticker", "Name", "History Start", "History End", "Days Stale"])

_M = np.maximum(0.0, df_all["Modal Return (%)"].to_numpy(dtype=float))
_W = np.clip(df_all["Win Rate (%)"].to_numpy(dtype=float) / 100.0, 0.0, 1.0)
_N = np.maximum(1.0, df_all["Number of Cycles Tested"].to_numpy(dtype=float))
df_all["Composite Score"] = np.round(
    100.0 * np.log1p(_M / 100.0) * ((_N * _W + 2.0) / (_N + 4.0)) * np.sqrt(_N / (_N + 10.0)),
    2,
)

df_all = df_all[
    (df_all["Avg Return (%)"] >= 0.0)
    & (df_all["Median Return (%)"] >= 0.0)
    & (df_all["Modal Return (%)"] >= 0.0)
].copy()
if df_all.empty:
    st.warning("No assets have non-negative mean, median, and modal returns under the selected filters.")
    st.stop()

soonest = df_all.sort_values("Days Until Buy", ascending=True).iloc[0]
top_ret = df_all.sort_values("Avg Return (%)", ascending=False).iloc[0]

k1, k2, k3, k4 = st.columns(4)
k1.metric("Eligible Assets Analyzed", f"{len(df_all):,d}")
soonest_buy_str = (
    soonest["Next Buy Date"].strftime("%m/%d/%Y")
    if hasattr(soonest["Next Buy Date"], "strftime")
    else str(soonest["Next Buy Date"])
)
k2.metric("Soonest Optimal Buy", f"{soonest['Ticker']} ({soonest_buy_str})", f"In {int(soonest['Days Until Buy'])} days")
k3.metric("Highest Avg Return", f"{top_ret['Ticker']} ({fmt_pct(top_ret['Avg Return (%)'])})", f"Buy {top_ret['Buy Day (MM-DD)']}")
k4.metric("Median Avg Return (All)", fmt_pct(df_all["Avg Return (%)"].median()))

search_placeholder = (
    "e.g. BTC, Solana, ETH, DOGE..."
    if asset_class == "Crypto"
    else "e.g. AAPL, NVDA, SPY, Apple..."
)
search_q = st.text_input("Search Asset or Name", placeholder=search_placeholder).strip().lower()

with st.expander("Min / Max Column Range Filters (Dates & Numbers)", expanded=False):
    f1, f2, f3 = st.columns(3)
    min_days, max_days = int(df_all["Days Until Buy"].min()), int(df_all["Days Until Buy"].max())
    days_range = f1.slider("Days Until Buy Date", min_value=min_days, max_value=max(max_days, min_days + 1), value=(min_days, max_days))

    min_buy_dt, max_buy_dt = df_all["Next Buy Date"].min(), df_all["Next Buy Date"].max()
    buy_dt_range = f2.date_input("Next Buy Date Range", value=(min_buy_dt, max_buy_dt), min_value=min_buy_dt, max_value=max_buy_dt)

    min_sell_dt, max_sell_dt = df_all["Next Sell Date"].min(), df_all["Next Sell Date"].max()
    sell_dt_range = f3.date_input("Next Sell Date Range", value=(min_sell_dt, max_sell_dt), min_value=min_sell_dt, max_value=max_sell_dt)

    f4, f5, f6 = st.columns(3)
    max_ret = float(df_all["Avg Return (%)"].max())
    hi_ret = max(1.0, float(np.ceil(max_ret)))
    avg_ret_range = f4.slider(
        "Avg Return (%)",
        min_value=0.0,
        max_value=hi_ret,
        value=(0.0, hi_ret),
    )
    win_range = f5.slider("Win Rate (%)", min_value=0.0, max_value=100.0, value=(0.0, 100.0))
    cyc_lo, cyc_hi = int(df_all["Number of Cycles Tested"].min()), int(df_all["Number of Cycles Tested"].max())
    cyc_range = f6.slider("Number of Cycles Tested", min_value=cyc_lo, max_value=max(cyc_hi, cyc_lo + 1), value=(cyc_lo, cyc_hi))

filtered = df_all.copy()
if search_q:
    filtered = filtered[filtered["Ticker"].str.lower().str.contains(search_q, na=False) | filtered["Name"].str.lower().str.contains(search_q, na=False)]

filtered = filtered[
    (filtered["Days Until Buy"] >= days_range[0]) & (filtered["Days Until Buy"] <= days_range[1])
    & (filtered["Avg Return (%)"] >= avg_ret_range[0]) & (filtered["Avg Return (%)"] <= avg_ret_range[1])
    & (filtered["Win Rate (%)"] >= win_range[0]) & (filtered["Win Rate (%)"] <= win_range[1])
    & (filtered["Number of Cycles Tested"] >= cyc_range[0]) & (filtered["Number of Cycles Tested"] <= cyc_range[1])
]
if isinstance(buy_dt_range, tuple) and len(buy_dt_range) == 2:
    filtered = filtered[(filtered["Next Buy Date"] >= buy_dt_range[0]) & (filtered["Next Buy Date"] <= buy_dt_range[1])]
if isinstance(sell_dt_range, tuple) and len(sell_dt_range) == 2:
    filtered = filtered[(filtered["Next Sell Date"] >= sell_dt_range[0]) & (filtered["Next Sell Date"] <= sell_dt_range[1])]

filtered = filtered.sort_values(sort_col, ascending=ascending, na_position="last").reset_index(drop=True)

st.markdown(f"### Optimal Buy & Sell Dates ({len(filtered):,d} assets)")
st.caption("Click any column header to sort Min <-> Max directly, or use the Sort Controls in the sidebar.")

column_order = [
    "Ticker",
    "Name",
    "Next Buy Date",
    "Days Until Buy",
    "Next Sell Date",
    "Avg Return (%)",
    "Median Return (%)",
    "Modal Return (%)",
    "Win Rate (%)",
    "Composite Score",
    "Number of Cycles Tested",
    "Avg Hold (Days)",
    "Latest Price (USD)",
    "History Start",
    "History End",
]
visible_cols = [c for c in column_order if c in filtered.columns]
display_df = filtered[visible_cols].copy()

_fmt_price = fmt_price
_fmt_hold = lambda v: fmt_num(v, 1)
_fmt_score = lambda v: fmt_num(v, 2)

styled_df = display_df.style.format(
    {
        "Avg Return (%)": fmt_pct,
        "Median Return (%)": fmt_pct,
        "Modal Return (%)": fmt_pct,
        "Win Rate (%)": fmt_pct,
        "Composite Score": _fmt_score,
        "Avg Hold (Days)": _fmt_hold,
        "Latest Price (USD)": _fmt_price,
    }
)

_w = {
    "Ticker": _autofit_col_width("Ticker", display_df["Ticker"] if "Ticker" in display_df else None, min_px=68, max_px=140),
    "Name": _autofit_col_width("Name", display_df["Name"] if "Name" in display_df else None, min_px=120, max_px=260),
    "Next Buy Date": _autofit_col_width("Next Buy Date", pd.Series(["12/31/2026"])),
    "Days Until Buy": _autofit_col_width("Days Until Buy", display_df["Days Until Buy"].astype(str) if "Days Until Buy" in display_df else None),
    "Next Sell Date": _autofit_col_width("Next Sell Date", pd.Series(["12/31/2027"])),
    "Avg Return (%)": _autofit_col_width("Avg Return (%)", display_df["Avg Return (%)"].map(fmt_pct) if "Avg Return (%)" in display_df else None),
    "Median Return (%)": _autofit_col_width("Median Return (%)", display_df["Median Return (%)"].map(fmt_pct) if "Median Return (%)" in display_df else None),
    "Modal Return (%)": _autofit_col_width("Modal Return (%)", display_df["Modal Return (%)"].map(fmt_pct) if "Modal Return (%)" in display_df else None),
    "Win Rate (%)": _autofit_col_width("Win Rate (%)", display_df["Win Rate (%)"].map(fmt_pct) if "Win Rate (%)" in display_df else None),
    "Composite Score": _autofit_col_width("Composite Score", display_df["Composite Score"].map(_fmt_score) if "Composite Score" in display_df else None),
    "Number of Cycles Tested": _autofit_col_width("Number of Cycles Tested", display_df["Number of Cycles Tested"].astype(str) if "Number of Cycles Tested" in display_df else None),
    "Avg Hold (Days)": _autofit_col_width("Avg Hold (Days)", display_df["Avg Hold (Days)"].map(_fmt_hold) if "Avg Hold (Days)" in display_df else None),
    "Latest Price (USD)": _autofit_col_width("Latest Price (USD)", display_df["Latest Price (USD)"].map(_fmt_price) if "Latest Price (USD)" in display_df else None),
    "History Start": _autofit_col_width("History Start", pd.Series(["12/31/2026"])),
    "History End": _autofit_col_width("History End", pd.Series(["12/31/2026"])),
}

st.dataframe(
    styled_df,
    use_container_width=True,
    hide_index=True,
    height=560,
    column_order=visible_cols,
    column_config={
        "Ticker": st.column_config.TextColumn("Ticker", width=_w["Ticker"]),
        "Name": st.column_config.TextColumn("Name", width=_w["Name"]),
        "Next Buy Date": st.column_config.DateColumn("Next Buy Date", format="MM/DD/YYYY", width=_w["Next Buy Date"]),
        "Days Until Buy": st.column_config.NumberColumn("Days Until Buy", format="%d", width=_w["Days Until Buy"]),
        "Next Sell Date": st.column_config.DateColumn("Next Sell Date", format="MM/DD/YYYY", width=_w["Next Sell Date"]),
        "Avg Return (%)": st.column_config.NumberColumn("Avg Return (%)", width=_w["Avg Return (%)"]),
        "Median Return (%)": st.column_config.NumberColumn("Median Return (%)", width=_w["Median Return (%)"]),
        "Modal Return (%)": st.column_config.NumberColumn(
            "Modal Return (%)",
            help="Half-Sample Mode (HSM) of historical pre-tax returns for this optimal buy day",
            width=_w["Modal Return (%)"],
        ),
        "Win Rate (%)": st.column_config.NumberColumn("Win Rate (%)", width=_w["Win Rate (%)"]),
        "Composite Score": st.column_config.NumberColumn(
            "Composite Score",
            help="Credibility-weighted log modal pre-tax return score: 100 * ln(1 + M/100) * ((N*W + 2)/(N + 4)) * sqrt(N/(N + 10))",
            width=_w["Composite Score"],
        ),
        "Number of Cycles Tested": st.column_config.NumberColumn("Number of Cycles Tested", format="%d", width=_w["Number of Cycles Tested"]),
        "Avg Hold (Days)": st.column_config.NumberColumn("Avg Hold (Days)", width=_w["Avg Hold (Days)"]),
        "Latest Price (USD)": st.column_config.NumberColumn("Latest Price (USD)", width=_w["Latest Price (USD)"]),
        "History Start": st.column_config.DateColumn("History Start", format="MM/DD/YYYY", width=_w["History Start"]),
        "History End": st.column_config.DateColumn("History End", format="MM/DD/YYYY", width=_w["History End"]),
    },
)

csv_prefix = "crypto" if asset_class == "Crypto" else ("mutual_funds" if asset_class == "Mutual Funds" else "stocks")
st.download_button(
    "Download Table as CSV",
    data=filtered.to_csv(index=False).encode("utf-8"),
    file_name=f"{csv_prefix}_ltcg_optimal_dates_{today.isoformat()}.csv",
    mime="text/csv",
)

with st.expander(
    f"Delisted / Stale Assets Excluded (> {STALE_DAYS_THRESHOLD} days since last price) — {len(stale_df)} {asset_class.lower()}",
    expanded=False,
):
    if stale_df.empty:
        st.info(f"No stale or delisted {asset_class.lower()} found (> {STALE_DAYS_THRESHOLD} days since last price).")
    else:
        st.dataframe(
            stale_df[["Ticker", "Name", "History Start", "History End", "Days Stale"]],
            use_container_width=True,
            hide_index=True,
            column_config={
                "Ticker": st.column_config.TextColumn("Ticker"),
                "Name": st.column_config.TextColumn("Name"),
                "History Start": st.column_config.DateColumn("History Start", format="MM/DD/YYYY"),
                "History End": st.column_config.DateColumn("History End", format="MM/DD/YYYY"),
                "Days Stale": st.column_config.NumberColumn("Days Stale", format="%d"),
            },
        )
        st.download_button(
            "Download Delisted / Stale Assets as CSV",
            data=stale_df.to_csv(index=False).encode("utf-8"),
            file_name=f"{csv_prefix}_delisted_stale_{today.isoformat()}.csv",
            mime="text/csv",
            key=f"dl_stale_{csv_prefix}",
        )

if not filtered.empty:
    st.divider()
    st.markdown("### Calendar Return Drill-Down (All 365 Buy Days)")
    selected_asset = st.selectbox(
        "Inspect full calendar return profile for:",
        options=filtered["Ticker"].tolist(),
        format_func=lambda s: f"{s} \u2014 {assets_map.get(s, s)}",
    )
    df_sel = prices_map.get(selected_asset)
    if df_sel is None:
        with st.spinner(f"Loading 365-day return profile for {selected_asset}..."):
            df_sel = load_single_asset_history(asset_class, selected_asset)

    if df_sel is not None and not df_sel.empty:
        best_row, all_days_df = analyze_ltcg_by_day(
            df_sel,
            min_samples=min_samples,
            excluded_sell_windows=excluded_sell_windows,
            min_buy_date=min_buy_date,
        )
        if not all_days_df.empty:
            colors = ["#00C896" if d == best_row["buy_day"] else "#2962FF" for d in all_days_df["buy_day"]]
            fig = go.Figure(
                go.Bar(
                    x=all_days_df["buy_day"],
                    y=all_days_df["avg_return_pct"],
                    marker_color=colors,
                    hovertemplate="Buy %{x} -> Avg Return: %{y:.2f}%<extra></extra>",
                )
            )
            fig.update_layout(
                title=f"{selected_asset} \u2014 Pre-Tax LTCG Return by Buy Day (Best: {best_row['buy_day']} -> {fmt_pct(best_row['avg_return_pct'])})",
                height=380,
                paper_bgcolor="#131822",
                plot_bgcolor="#0E131D",
                font=dict(color="#E8ECF2"),
                xaxis=dict(title="Buy Day (MM-DD)", gridcolor="#1E2534"),
                yaxis=dict(title="Avg Return (%)", ticksuffix="%", gridcolor="#1E2534", side="right"),
                margin=dict(l=16, r=64, t=52, b=40),
            )
            st.plotly_chart(fig, use_container_width=True, config={"displaylogo": False})
    else:
        st.info(f"Historical price series for {selected_asset} is temporarily unavailable for drill-down.")
