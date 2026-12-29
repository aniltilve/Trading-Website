from __future__ import annotations

import json
import math
import os
from datetime import date

import numpy as np
import pandas as pd
import streamlit as st

from ltcg_engine import (
    EQUITY_START_DATE,
    EXCLUDED_EQUITY_SELL_WINDOWS,
    STALE_DAYS_THRESHOLD,
    build_summary_table,
    compute_composite_score,
    compute_next_buy_sell_dates,
    fetch_all_prices,
    get_eligible_community_assets,
)
from stock_engine import (
    FLAGSHIP_MUTUAL_FUNDS,
    MAJOR_ETFS,
    STOCK_START_DATE,
    fetch_all_mutual_fund_prices,
    fetch_all_stock_prices,
    get_sp500_universe,
)

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
CRYPTO_PARQUET = os.path.join(DATA_DIR, "crypto_snapshot.parquet")
STOCKS_PARQUET = os.path.join(DATA_DIR, "stocks_snapshot.parquet")
MUTUAL_FUNDS_PARQUET = os.path.join(DATA_DIR, "mutual_funds_snapshot.parquet")
METADATA_PATH = os.path.join(DATA_DIR, "metadata.json")
MIN_SAMPLES = 3

st.set_page_config(
    page_title="Optimal Buy & Sell Date Scanner and Scorer",
    page_icon="📅",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.4rem; padding-bottom: 2rem; }
    div[data-testid="stDataFrame"] [role="columnheader"],
    div[data-testid="stDataFrame"] [role="columnheader"] * {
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


def fmt_num(v, decimals: int = 1) -> str:
    if pd.isna(v):
        return ""
    r = round(float(v), decimals)
    if r == 0.0:
        r = 0.0
    if r == int(r):
        return str(int(r))
    return f"{r:.{decimals}f}".rstrip("0").rstrip(".")


def fmt_price(v) -> str:
    if pd.isna(v):
        return ""
    fv = float(v)
    if fv == 0.0:
        return "$0.00"
    if abs(fv) >= 0.01:
        return "$" + f"{fv:,.2f}"
    decimals = -int(math.floor(math.log10(abs(fv)))) + 2
    return ("$" + f"{fv:.{decimals}f}").rstrip("0").rstrip(".")


def _autofit_col_width(header: str, formatted_series: pd.Series | None = None) -> int:
    max_len = len(header) + 1
    if formatted_series is not None and not formatted_series.empty:
        sample = formatted_series.dropna().astype(str).head(250)
        if not sample.empty:
            max_len = max(max_len, int(sample.str.len().max()))
    return int(min(260, max(68, round(max_len * 6.7 + 24))))


@st.cache_data(ttl=300, show_spinner=False)
def load_parquet_snapshot(path: str, mtime: float) -> pd.DataFrame:
    return pd.read_parquet(path)


@st.cache_data(ttl=300, show_spinner=False)
def load_cat_meta(cat_key: str, mtime: float) -> dict:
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
    return []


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
    cache_ver: str = "v10_pretax",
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
    cache_ver: str = "v10_pretax",
) -> tuple[dict[str, pd.DataFrame], dict[str, int]]:
    prog = st.progress(0, text=f"Fetching {len(ticker_tuple):,d} mutual fund histories (yfinance)...")

    def _on_progress(completed: int, total: int, msg: str) -> None:
        pct = int(completed * 100 / max(total, 1))
        prog.progress(pct, text=f"Fetching mutual funds ({completed}/{total}): {msg}")

    data, counts = fetch_all_mutual_fund_prices(list(ticker_tuple), progress_cb=_on_progress, allow_fallback=False)
    prog.empty()
    return data, counts


@st.cache_data(ttl=21600, show_spinner=False)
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


def prepare_snapshot_table(snap_df: pd.DataFrame, ref_date: date) -> pd.DataFrame:
    df = snap_df.copy()
    if df.empty:
        return df

    buy_days = df["Buy Day (MM-DD)"].astype(str).tolist()
    next_buys = []
    next_sells = []
    days_until = []
    for mmdd in buy_days:
        nb, ns, du = compute_next_buy_sell_dates(mmdd, ref_date=ref_date)
        next_buys.append(nb)
        next_sells.append(ns)
        days_until.append(int(du))
    df["Next Buy Date"] = next_buys
    df["Next Sell Date"] = next_sells
    df["Days Until Buy"] = days_until
    return df


# ---------------------------------------------------------------------------
# Main UI
# ---------------------------------------------------------------------------
st.title("Optimal Buy & Sell Date Scanner and Scorer")

asset_class = st.radio(
    "Asset Class",
    ["Crypto", "Stocks", "Mutual Funds"],
    index=0,
    horizontal=True,
)

today = date.today()
excluded_sell_windows = None if asset_class == "Crypto" else EXCLUDED_EQUITY_SELL_WINDOWS
min_buy_date = None if asset_class == "Crypto" else EQUITY_START_DATE

cat_key = {"Crypto": "crypto", "Stocks": "stocks", "Mutual Funds": "mutual_funds"}[asset_class]
parquet_map = {
    "Crypto": CRYPTO_PARQUET,
    "Stocks": STOCKS_PARQUET,
    "Mutual Funds": MUTUAL_FUNDS_PARQUET,
}
parquet_path = parquet_map[asset_class]

cat_meta_path = os.path.join(DATA_DIR, f"metadata_{cat_key}.json")
_meta_mtime = os.path.getmtime(cat_meta_path) if os.path.exists(cat_meta_path) else (
    os.path.getmtime(METADATA_PATH) if os.path.exists(METADATA_PATH) else 0.0
)
meta = load_cat_meta(cat_key, _meta_mtime)

_delisted_path = os.path.join(DATA_DIR, f"delisted_{cat_key}.json")
_delisted_mtime = os.path.getmtime(_delisted_path) if os.path.exists(_delisted_path) else 0.0
delisted_records = list(load_delisted_stale_assets(cat_key, _delisted_mtime))

df_all: pd.DataFrame | None = None
caption_text = ""

if os.path.exists(parquet_path):
    snap_raw = load_parquet_snapshot(parquet_path, os.path.getmtime(parquet_path))
    if not snap_raw.empty and "Modal Return (%)" in snap_raw.columns:
        df_all = prepare_snapshot_table(snap_raw, ref_date=today)
        updated_str = meta.get(f"{cat_key}_updated_utc") or meta.get("updated_utc") or "Precomputed snapshot"
        if asset_class == "Crypto":
            caption_text = (
                f"Updated: {updated_str} · Pre-Tax LTCG (> 1 year, exact IRS leap-year rule) · "
                f"Mode: Half-Sample Mode (HSM) · Min cycles: {MIN_SAMPLES}"
            )
        elif asset_class == "Mutual Funds":
            caption_text = (
                f"Updated: {updated_str} · Start >= {STOCK_START_DATE} · "
                f"Excludes sales 1997-07-29 to 1997-12-31 · Pre-Tax LTCG (> 1 year, exact IRS leap-year rule) · "
                f"Mode: Half-Sample Mode (HSM) · Min cycles: {MIN_SAMPLES}"
            )
        else:
            universe_desc = meta.get("stock_universe", "All US Equities & Major ETFs")
            caption_text = (
                f"{universe_desc} · Updated: {updated_str} · Start >= {STOCK_START_DATE} · "
                f"Excludes sales 1997-07-29 to 1997-12-31 · Pre-Tax LTCG (> 1 year, exact IRS leap-year rule) · "
                f"Mode: Half-Sample Mode (HSM) · Min cycles: {MIN_SAMPLES}"
            )

if df_all is None:
    if asset_class == "Crypto":
        with st.spinner("Discovering CoinMetrics Community assets..."):
            assets_map = get_eligible_community_assets(min_samples=MIN_SAMPLES)
        if not assets_map:
            st.error("Unable to fetch eligible assets from CoinMetrics Community API.")
            st.stop()
        prices_map = load_prices_with_progress(tuple(assets_map.keys()))
        universe_key = "coinmetrics"
        caption_text = (
            f"Live CoinMetrics Community fetch ({len(assets_map):,d} assets) · "
            f"Pre-Tax LTCG (> 1 year, exact IRS leap-year rule) · Reference date: {today.isoformat()}"
        )
    elif asset_class == "Mutual Funds":
        assets_map = dict(FLAGSHIP_MUTUAL_FUNDS)
        asset_list = tuple(assets_map.keys())
        universe_key = "flagship_mf_live"
        prices_map, source_counts = load_mutual_fund_prices_with_progress(asset_list)
        src_breakdown = ", ".join(f"{k}: {v}" for k, v in source_counts.items())
        caption_text = (
            f"Live Mutual Fund fetch ({len(asset_list):,d} funds) · Start >= {STOCK_START_DATE} · "
            f"Excludes sales 1997-07-29 to 1997-12-31 · Pre-Tax LTCG (> 1 year, exact IRS leap-year rule) · "
            f"Reference date: {today.isoformat()} · Sources ({src_breakdown})"
        )
    else:
        assets_map = dict(MAJOR_ETFS)
        assets_map.update(get_sp500_universe())
        asset_list = tuple(assets_map.keys())
        universe_key = "sp500_live"
        prices_map, source_counts = load_stock_prices_with_progress(asset_list)
        src_breakdown = ", ".join(f"{k}: {v}" for k, v in source_counts.items())
        caption_text = (
            f"Live Stock fetch ({len(asset_list):,d} tickers) · Start >= {STOCK_START_DATE} · "
            f"Excludes sales 1997-07-29 to 1997-12-31 · Pre-Tax LTCG (> 1 year, exact IRS leap-year rule) · "
            f"Reference date: {today.isoformat()} · Sources ({src_breakdown})"
        )

    with st.spinner("Computing LTCG optimal buy & sell dates..."):
        df_all = cached_summary_table(
            asset_class=asset_class,
            universe_key=universe_key,
            min_samples=MIN_SAMPLES,
            ref_date_iso=today.isoformat(),
            _assets_map=assets_map,
            _prices_map=prices_map,
            excluded_sell_windows=excluded_sell_windows,
            min_buy_date=min_buy_date,
        )

if caption_text:
    st.caption(caption_text)

if df_all.empty:
    st.warning("No assets matched the minimum historical cycles requirement.")
    st.stop()

df_all = df_all.rename(
    columns={
        "Asset": "Ticker",
        "Cycles Tested (Yrs)": "Number of Cycles Tested",
    }
)

for _dcol in ("Next Buy Date", "Next Sell Date", "History Start", "History End"):
    if _dcol in df_all.columns:
        df_all[_dcol] = pd.to_datetime(df_all[_dcol]).dt.date

if "History End" in df_all.columns and not df_all.empty:
    _days_stale = df_all["History End"].apply(
        lambda d: (today - d).days if pd.notna(d) and hasattr(d, "year") else 0
    )
    _stale_mask = _days_stale > STALE_DAYS_THRESHOLD
    if _stale_mask.any():
        _existing_stale = {str(r.get("ticker", "")).upper() for r in delisted_records}
        for _, _srow in df_all.loc[_stale_mask].iterrows():
            _tkr = str(_srow["Ticker"]).upper()
            if _tkr not in _existing_stale:
                _hs = _srow.get("History Start")
                _he = _srow.get("History End")
                delisted_records.append(
                    {
                        "ticker": _srow["Ticker"],
                        "name": _srow["Name"],
                        "history_start": _hs.isoformat() if hasattr(_hs, "isoformat") else str(_hs),
                        "history_end": _he.isoformat() if hasattr(_he, "isoformat") else str(_he),
                        "days_stale": int((today - _he).days) if hasattr(_he, "year") else STALE_DAYS_THRESHOLD + 1,
                    }
                )
        df_all = df_all.loc[~_stale_mask].copy()

if df_all.empty:
    st.warning("No active assets available after excluding stale/delisted tickers.")
    st.stop()

df_all["Composite Score"] = np.round(
    compute_composite_score(
        df_all["Avg Return (%)"].to_numpy(dtype=float),
        df_all["Median Return (%)"].to_numpy(dtype=float),
        df_all["Modal Return (%)"].to_numpy(dtype=float),
        df_all["Win Rate (%)"].to_numpy(dtype=float),
        df_all["Number of Cycles Tested"].to_numpy(dtype=float),
    ),
    2,
)

df_all = df_all[
    (df_all["Avg Return (%)"] >= 0.0)
    & (df_all["Median Return (%)"] >= 0.0)
    & (df_all["Modal Return (%)"] >= 0.0)
    & (df_all["Composite Score"] > 0.0)
    & (df_all["Number of Cycles Tested"] >= MIN_SAMPLES)
].copy()

df_all = df_all.sort_values(by="Composite Score", ascending=False, na_position="last").reset_index(drop=True)

if df_all.empty:
    st.info("No assets passed the positive return and positive Composite Score filters.")
    st.stop()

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
visible_cols = [c for c in column_order if c in df_all.columns]
display_df = df_all[visible_cols].copy()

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
        "Latest Price (USD)": fmt_price,
    }
)

_w = {
    "Ticker": _autofit_col_width("Ticker", display_df["Ticker"]),
    "Name": int(min(280, max(150, _autofit_col_width("Name", display_df["Name"])))),
    "Next Buy Date": _autofit_col_width("Next Buy Date", pd.Series(["12/31/2026"])),
    "Days Until Buy": _autofit_col_width("Days Until Buy", display_df["Days Until Buy"].astype(str)),
    "Next Sell Date": _autofit_col_width("Next Sell Date", pd.Series(["12/31/2027"])),
    "Avg Return (%)": _autofit_col_width("Avg Return (%)", display_df["Avg Return (%)"].map(fmt_pct)),
    "Median Return (%)": _autofit_col_width("Median Return (%)", display_df["Median Return (%)"].map(fmt_pct)),
    "Modal Return (%)": _autofit_col_width("Modal Return (%)", display_df["Modal Return (%)"].map(fmt_pct)),
    "Win Rate (%)": _autofit_col_width("Win Rate (%)", display_df["Win Rate (%)"].map(fmt_pct)),
    "Composite Score": _autofit_col_width("Composite Score", display_df["Composite Score"].map(_fmt_score)),
    "Number of Cycles Tested": _autofit_col_width("Number of Cycles Tested", display_df["Number of Cycles Tested"].astype(str)),
    "Avg Hold (Days)": _autofit_col_width("Avg Hold (Days)", display_df["Avg Hold (Days)"].map(_fmt_hold)),
    "Latest Price (USD)": _autofit_col_width("Latest Price (USD)", display_df["Latest Price (USD)"].map(fmt_price)),
    "History Start": _autofit_col_width("History Start", pd.Series(["12/31/2026"])),
    "History End": _autofit_col_width("History End", pd.Series(["12/31/2026"])),
}

st.dataframe(
    styled_df,
    use_container_width=True,
    hide_index=True,
    height=640,
    column_order=visible_cols,
    column_config={
        "Ticker": st.column_config.TextColumn("Ticker", width=_w["Ticker"]),
        "Name": st.column_config.TextColumn("Name", width=_w["Name"]),
        "Next Buy Date": st.column_config.DateColumn("Next Buy Date", format="MM/DD/YYYY", width=_w["Next Buy Date"]),
        "Days Until Buy": st.column_config.NumberColumn("Days Until Buy", format="%d", width=_w["Days Until Buy"]),
        "Next Sell Date": st.column_config.DateColumn("Next Sell Date", format="MM/DD/YYYY", width=_w["Next Sell Date"]),
        "Avg Return (%)": st.column_config.NumberColumn(
            "Avg Return (%)",
            width=_w["Avg Return (%)"],
            help="Mean historical pre-tax return on this optimal buy day",
        ),
        "Median Return (%)": st.column_config.NumberColumn(
            "Median Return (%)",
            width=_w["Median Return (%)"],
            help="Median historical pre-tax return on this optimal buy day",
        ),
        "Modal Return (%)": st.column_config.NumberColumn(
            "Modal Return (%)",
            width=_w["Modal Return (%)"],
            help="Half-Sample Mode (HSM) of historical pre-tax returns for this optimal buy day",
        ),
        "Win Rate (%)": st.column_config.NumberColumn("Win Rate (%)", width=_w["Win Rate (%)"]),
        "Composite Score": st.column_config.NumberColumn(
            "Composite Score",
            width=_w["Composite Score"],
            help="50% Median / 30% Mode / 20% Mean log-return blend × Bayesian-shrunk Win Rate × Cycle Credibility",
        ),
        "Number of Cycles Tested": st.column_config.NumberColumn("Number of Cycles Tested", format="%d", width=_w["Number of Cycles Tested"]),
        "Avg Hold (Days)": st.column_config.NumberColumn("Avg Hold (Days)", width=_w["Avg Hold (Days)"]),
        "Latest Price (USD)": st.column_config.NumberColumn("Latest Price (USD)", width=_w["Latest Price (USD)"]),
        "History Start": st.column_config.DateColumn("History Start", format="MM/DD/YYYY", width=_w["History Start"]),
        "History End": st.column_config.DateColumn("History End", format="MM/DD/YYYY", width=_w["History End"]),
    },
)

csv_bytes = display_df.to_csv(index=False).encode("utf-8")
st.download_button(
    "Download Table (CSV)",
    data=csv_bytes,
    file_name=f"{cat_key}_ltcg_optimal_dates_{today.isoformat()}.csv",
    mime="text/csv",
)

stale_df = pd.DataFrame(delisted_records)
with st.expander(
    f"Delisted / Stale Assets Excluded (> {STALE_DAYS_THRESHOLD} days since last price) — {len(stale_df):,d} {asset_class.lower()}",
    expanded=False,
):
    if stale_df.empty:
        st.caption(f"No {asset_class.lower()} were excluded for stale or delisted price history (> {STALE_DAYS_THRESHOLD} days old).")
    else:
        stale_df = stale_df.rename(
            columns={
                "ticker": "Ticker",
                "name": "Name",
                "history_start": "History Start",
                "history_end": "History End",
                "days_stale": "Days Stale",
            }
        )
        for _sc in ("History Start", "History End"):
            if _sc in stale_df.columns:
                stale_df[_sc] = pd.to_datetime(stale_df[_sc], errors="coerce").dt.date
        stale_cols = [c for c in ["Ticker", "Name", "History Start", "History End", "Days Stale"] if c in stale_df.columns]
        stale_df = stale_df[stale_cols].sort_values("Ticker", ascending=True).reset_index(drop=True)
        st.dataframe(
            stale_df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Ticker": st.column_config.TextColumn("Ticker", width=90),
                "Name": st.column_config.TextColumn("Name", width=240),
                "History Start": st.column_config.DateColumn("History Start", format="MM/DD/YYYY", width=120),
                "History End": st.column_config.DateColumn("History End", format="MM/DD/YYYY", width=120),
                "Days Stale": st.column_config.NumberColumn("Days Stale", format="%d", width=100),
            },
        )
        st.download_button(
            "Download Delisted / Stale List (CSV)",
            data=stale_df.to_csv(index=False).encode("utf-8"),
            file_name=f"{cat_key}_delisted_stale_assets_{today.isoformat()}.csv",
            mime="text/csv",
            key=f"dl_stale_{cat_key}",
        )
