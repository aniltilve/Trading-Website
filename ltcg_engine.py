"""
CoinMetrics Community API + IRS Minimum-Hold LTCG Optimal Buy/Sell Engine
=========================================================================
Fast vectorized IRS LTCG optimizer + rate-limit-safe CoinMetrics batch fetcher.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date
from typing import Callable

import numpy as np
import pandas as pd
import requests
from coinmetrics.api_client import CoinMetricsClient

CM_TIMESERIES_URL = "https://community-api.coinmetrics.io/v4/timeseries/asset-metrics"


def get_eligible_community_assets(min_samples: int = 2) -> dict[str, str]:
    """Return ``{SYMBOL: full_name}`` for all CoinMetrics Community assets with
    enough daily ``PriceUSD`` history to test at least ``min_samples`` LTCG cycles.
    """
    client = CoinMetricsClient()
    ref_names: dict[str, str] = {}
    for row in client.reference_data_assets(page_size=10000):
        code = str(row.get("asset", "")).strip().upper()
        if code:
            ref_names[code] = str(row.get("full_name") or code).strip()

    min_span_days = (min_samples + 1) * 365 - 10
    eligible: dict[str, str] = {}

    for entry in client.catalog_asset_metrics_v2(metrics=["PriceUSD"], page_size=10000):
        code = str(entry.get("asset", "")).strip().upper()
        if not code:
            continue
        for m in entry.get("metrics") or []:
            if m.get("metric") != "PriceUSD":
                continue
            for freq_info in m.get("frequencies") or []:
                if freq_info.get("frequency") == "1d" and freq_info.get("community", True):
                    min_t = freq_info.get("min_time")
                    max_t = freq_info.get("max_time")
                    if min_t and max_t:
                        span = (pd.Timestamp(max_t) - pd.Timestamp(min_t)).days
                        if span >= min_span_days:
                            eligible[code] = ref_names.get(code, code)
                    break

    return dict(sorted(eligible.items(), key=lambda kv: kv[0]))


def _fetch_price_batch(assets: list[str], max_retries: int = 3) -> dict[str, pd.DataFrame]:
    """Fetch daily PriceUSD history for a batch of assets with 429 backoff."""
    params: dict | None = {
        "assets": ",".join(a.lower() for a in assets),
        "metrics": "PriceUSD",
        "frequency": "1d",
        "page_size": 10000,
    }
    url: str | None = CM_TIMESERIES_URL
    rows: list[dict] = []

    while url:
        payload = None
        for attempt in range(max_retries):
            resp = requests.get(url, params=params, timeout=25)
            if resp.status_code == 429:
                time.sleep(1.5 * (attempt + 1))
                continue
            resp.raise_for_status()
            payload = resp.json()
            break
        if payload is None:
            break
        rows.extend(payload.get("data", []))
        url = payload.get("next_page_url")
        params = None

    if not rows:
        return {}

    df = pd.DataFrame(rows)
    df["asset"] = df["asset"].astype(str).str.upper()
    df["date"] = pd.to_datetime(df["time"], utc=True).dt.tz_localize(None).dt.normalize()
    df["price"] = pd.to_numeric(df["PriceUSD"], errors="coerce")
    df = df.dropna(subset=["date", "price"])
    df = df[df["price"] > 0]

    out: dict[str, pd.DataFrame] = {}
    for sym, grp in df.groupby("asset", sort=False):
        clean = (
            grp[["date", "price"]]
            .drop_duplicates(subset=["date"], keep="last")
            .sort_values("date")
            .set_index("date")
        )
        if not clean.empty:
            out[str(sym)] = clean
    return out


def fetch_all_prices(
    assets: list[str],
    batch_size: int = 25,
    max_workers: int = 3,
    progress_cb: Callable[[int, int], None] | None = None,
) -> dict[str, pd.DataFrame]:
    """Rate-limit-safe concurrent batch fetch of daily PriceUSD DataFrames."""
    batches = [assets[i : i + batch_size] for i in range(0, len(assets), batch_size)]
    total = len(batches)
    all_prices: dict[str, pd.DataFrame] = {}
    completed = 0

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(_fetch_price_batch, b): b for b in batches}
        for fut in as_completed(futures):
            try:
                all_prices.update(fut.result())
            except Exception:
                pass
            completed += 1
            if progress_cb:
                progress_cb(completed, total)

    return all_prices


def compute_next_buy_sell_dates(buy_mmdd: str, ref_date: date | None = None) -> tuple[date, date, int]:
    """Compute upcoming buy date, earliest IRS LTCG sell date (+1yr+1d), and days until buy."""
    today = ref_date or date.today()
    month, day = (int(x) for x in buy_mmdd.split("-"))
    candidate = date(today.year, month, day)
    if candidate < today:
        candidate = date(today.year + 1, month, day)

    next_sell = (pd.Timestamp(candidate) + pd.DateOffset(years=1) + pd.Timedelta(days=1)).date()
    days_until = (candidate - today).days
    return candidate, next_sell, days_until


def analyze_ltcg_by_day(
    df: pd.DataFrame,
    ltcg_tax_rate: float = 0.15,
    min_samples: int = 3,
) -> tuple[dict, pd.DataFrame]:
    """Vectorized IRS minimum-hold LTCG return optimizer across all calendar buy days (MM-DD)."""
    if df.empty or len(df) < 370:
        return {}, pd.DataFrame()

    all_dates = df.index
    prices = df["price"].to_numpy(dtype=np.float64)
    n = len(all_dates)

    years = all_dates.year.to_numpy()
    months = all_dates.month.to_numpy()
    days = all_dates.day.to_numpy()

    # Exclude Feb 29 as a buy day
    valid_mask = ~((months == 2) & (days == 29))
    buy_idx = np.flatnonzero(valid_mask)
    if len(buy_idx) == 0:
        return {}, pd.DataFrame()

    # Vectorized earliest IRS LTCG-eligible sell date: buy_date + 1 year + 1 day
    by = years[buy_idx]
    bm = months[buy_idx]
    add_366 = (
        (((by % 4 == 0) & ((by % 100 != 0) | (by % 400 == 0))) & (bm < 3))
        | ((((by + 1) % 4 == 0) & (((by + 1) % 100 != 0) | ((by + 1) % 400 == 0))) & (bm >= 3))
    )
    offset_days = np.where(add_366, 367, 366).astype("timedelta64[D]")
    d_np = all_dates.to_numpy(dtype="datetime64[D]")
    sell_idx = np.searchsorted(d_np, d_np[buy_idx] + offset_days)

    bp = prices[buy_idx]
    in_bounds = (sell_idx < n) & (bp > 0)
    if not np.any(in_bounds):
        return {}, pd.DataFrame()

    buy_idx = buy_idx[in_bounds]
    sell_idx = sell_idx[in_bounds]
    bp = bp[in_bounds]
    sp = prices[sell_idx]

    hold_days = (d_np[sell_idx] - d_np[buy_idx]).astype(np.int64)
    valid_hold = hold_days <= 395
    if not np.any(valid_hold):
        return {}, pd.DataFrame()

    buy_idx = buy_idx[valid_hold]
    sell_idx = sell_idx[valid_hold]
    bp = bp[valid_hold]
    sp = sp[valid_hold]
    hold_days = hold_days[valid_hold]

    gross_ret = (sp - bp) / bp
    after_tax_ret = np.where(gross_ret > 0.0, gross_ret * (1.0 - ltcg_tax_rate), gross_ret)

    buy_code = months[buy_idx] * 100 + days[buy_idx]
    sell_code = months[sell_idx] * 100 + days[sell_idx]

    order = np.argsort(buy_code, kind="mergesort")
    bc_s = buy_code[order]
    sc_s = sell_code[order]
    ret_s = after_tax_ret[order]
    hold_s = hold_days[order]

    uniq_buy, starts, counts = np.unique(bc_s, return_index=True, return_counts=True)
    ret_sums = np.add.reduceat(ret_s, starts)
    win_sums = np.add.reduceat((ret_s > 0.0).astype(np.float64), starts)
    hold_sums = np.add.reduceat(hold_s, starts)
    hold_mins = np.minimum.reduceat(hold_s, starts)
    hold_maxs = np.maximum.reduceat(hold_s, starts)

    keep = np.flatnonzero(counts >= min_samples)
    if len(keep) == 0:
        return {}, pd.DataFrame()

    ret_list = ret_s.tolist()
    sc_list = sc_s.tolist()
    med_arr = np.empty(len(keep), dtype=np.float64)
    mode_arr = np.empty(len(keep), dtype=np.int64)

    for idx_out, gi in enumerate(keep):
        st = int(starts[gi])
        cnt = int(counts[gi])
        en = st + cnt
        sl = ret_list[st:en]
        sl.sort()
        mid = cnt >> 1
        med_arr[idx_out] = sl[mid] if (cnt & 1) else 0.5 * (sl[mid - 1] + sl[mid])

        scs = sc_list[st:en]
        s0 = scs[0]
        if all(x == s0 for x in scs):
            mode_arr[idx_out] = s0
        else:
            mode_arr[idx_out] = max(sorted(set(scs)), key=scs.count)

    kc = counts[keep]
    k_buy = uniq_buy[keep]
    summary = pd.DataFrame(
        {
            "buy_day": [f"{c // 100:02d}-{c % 100:02d}" for c in k_buy],
            "sell_day": [f"{c // 100:02d}-{c % 100:02d}" for c in mode_arr],
            "avg_after_tax_return_pct": np.round((ret_sums[keep] / kc) * 100.0, 2),
            "median_after_tax_return_pct": np.round(med_arr * 100.0, 2),
            "win_rate_pct": np.round((win_sums[keep] / kc) * 100.0, 1),
            "min_holding_days": hold_mins[keep].astype(int),
            "max_holding_days": hold_maxs[keep].astype(int),
            "avg_holding_days": np.round(hold_sums[keep] / kc, 2),
            "sample_years": kc.astype(int),
        }
    )

    best_idx = int(summary["avg_after_tax_return_pct"].idxmax())
    best_stats = summary.iloc[best_idx].to_dict()
    return best_stats, summary


def build_summary_table(
    assets_map: dict[str, str],
    prices_map: dict[str, pd.DataFrame],
    ltcg_tax_rate: float = 0.15,
    min_samples: int = 3,
    ref_date: date | None = None,
) -> pd.DataFrame:
    """Build the full sortable table of optimal LTCG buy/sell dates across all assets."""
    today = ref_date or date.today()
    rows: list[dict] = []

    for sym, full_name in assets_map.items():
        df = prices_map.get(sym)
        if df is None or df.empty:
            continue
        best, _ = analyze_ltcg_by_day(df, ltcg_tax_rate=ltcg_tax_rate, min_samples=min_samples)
        if not best:
            continue

        next_buy, next_sell, days_until = compute_next_buy_sell_dates(best["buy_day"], ref_date=today)
        rows.append(
            {
                "Asset": sym,
                "Name": full_name,
                "Next Buy Date": next_buy,
                "Days Until Buy": int(days_until),
                "Next Sell Date": next_sell,
                "Buy Day (MM-DD)": best["buy_day"],
                "Sell Day (MM-DD)": best["sell_day"],
                "Avg After-Tax Return (%)": best["avg_after_tax_return_pct"],
                "Median After-Tax Return (%)": best["median_after_tax_return_pct"],
                "Win Rate (%)": best["win_rate_pct"],
                "Cycles Tested (Yrs)": best["sample_years"],
                "Avg Hold (Days)": best["avg_holding_days"],
                "Min Hold (Days)": best["min_holding_days"],
                "Max Hold (Days)": best["max_holding_days"],
                "Latest Price (USD)": round(float(df["price"].iloc[-1]), 6),
                "History Start": df.index.min().date(),
                "History End": df.index.max().date(),
            }
        )

    if not rows:
        return pd.DataFrame()

    return pd.DataFrame(rows).sort_values("Days Until Buy", ascending=True).reset_index(drop=True)
