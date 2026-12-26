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

# Precompute (is_leap, doy) -> "MM-DD" lookup tables for fast O(1) formatting
def _build_mmdd_tables() -> tuple[np.ndarray, np.ndarray]:
    non_leap = pd.date_range("2023-01-01", "2023-12-31", freq="D").strftime("%m-%d").to_numpy()
    leap = pd.date_range("2024-01-01", "2024-12-31", freq="D").strftime("%m-%d").to_numpy()
    return non_leap, leap


_MMDD_NON_LEAP, _MMDD_LEAP = _build_mmdd_tables()


def completed_calendar_years(start_d: date, end_d: date) -> int:
    """Exact completed calendar years between start_d and end_d."""
    if end_d <= start_d:
        return 0
    return max(0, (end_d.year - start_d.year) - ((end_d.month, end_d.day) < (start_d.month, start_d.day)))


def get_bitcoin_years() -> int:
    """Return number of completed years of daily PriceUSD data available for BTC."""
    try:
        client = CoinMetricsClient()
        for entry in client.catalog_asset_metrics_v2(assets=["btc"], metrics=["PriceUSD"], page_size=10):
            for m in entry.get("metrics") or []:
                if m.get("metric") != "PriceUSD":
                    continue
                for freq_info in m.get("frequencies") or []:
                    if freq_info.get("frequency") == "1d" and freq_info.get("community", True):
                        min_t = freq_info.get("min_time")
                        max_t = freq_info.get("max_time")
                        if min_t and max_t:
                            yrs = completed_calendar_years(pd.Timestamp(min_t).date(), pd.Timestamp(max_t).date())
                            if yrs >= 2:
                                return yrs
    except Exception:
        pass
    return max(3, completed_calendar_years(date(2010, 7, 18), date.today()))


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


def _doy_and_leap(dates_d: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (year_int, is_leap, day_of_year_0idx) for datetime64[D] array."""
    y = dates_d.astype("datetime64[Y]")
    y_int = y.astype(np.int64) + 1970
    is_leap = (y_int % 4 == 0) & ((y_int % 100 != 0) | (y_int % 400 == 0))
    doy = (dates_d - y.astype("datetime64[D]")).astype(np.int64)
    return y_int, is_leap, doy


def analyze_ltcg_by_day(
    df: pd.DataFrame,
    ltcg_tax_rate: float = 0.15,
    min_samples: int = 3,
    decay_half_life: float = 4.0,
) -> tuple[dict, pd.DataFrame]:
    """Vectorized calendar-grid IRS minimum-hold LTCG return optimizer across all MM-DD buy days."""
    if df.empty or len(df) < 370:
        return {}, pd.DataFrame()

    all_dates_d = df.index.to_numpy(dtype="datetime64[D]")
    prices = df["price"].to_numpy(dtype=np.float64)
    n = len(all_dates_d)

    start_d = all_dates_d[0]
    end_d = all_dates_d[-1]
    end_cap_ts = pd.Timestamp(end_d) - pd.DateOffset(years=1)
    end_cap_d = np.datetime64(end_cap_ts.date(), "D")
    if end_cap_d < start_d:
        return {}, pd.DataFrame()

    cal_d = np.arange(start_d, end_cap_d + np.timedelta64(1, "D"), dtype="datetime64[D]")
    cal_y, cal_leap, cal_doy = _doy_and_leap(cal_d)
    # Exclude Feb 29 (doy == 59 in leap years)
    non_feb29 = ~(cal_leap & (cal_doy == 59))
    cal_d = cal_d[non_feb29]
    cal_y = cal_y[non_feb29]
    cal_leap = cal_leap[non_feb29]
    cal_doy = cal_doy[non_feb29]
    if len(cal_d) == 0:
        return {}, pd.DataFrame()

    # Map each calendar buy date to the exact trading day or next trading day within <= 5 days
    buy_idx = np.searchsorted(all_dates_d, cal_d, side="left")
    valid_buy = buy_idx < n
    cal_d = cal_d[valid_buy]
    cal_leap = cal_leap[valid_buy]
    cal_doy = cal_doy[valid_buy]
    buy_idx = buy_idx[valid_buy]

    actual_buy = all_dates_d[buy_idx]
    buy_gap = (actual_buy - cal_d).astype(np.int64)
    close_enough = (buy_gap >= 0) & (buy_gap <= 5)
    if not np.any(close_enough):
        return {}, pd.DataFrame()

    cal_y = cal_y[close_enough]
    cal_leap = cal_leap[close_enough]
    cal_doy = cal_doy[close_enough]
    actual_buy = actual_buy[close_enough]
    buy_prices = prices[buy_idx[close_enough]]

    # Exact vectorized earliest IRS LTCG sell date: actual_buy + 1 calendar year + 1 day
    ab_y, ab_leap, ab_doy = _doy_and_leap(actual_buy)
    y1 = ab_y + 1
    y1_leap = (y1 % 4 == 0) & ((y1 % 100 != 0) | (y1 % 400 == 0))
    add_days = 366 + (((ab_leap & (ab_doy < 59)) | (y1_leap & (ab_doy >= 59))).astype(np.int64))
    target_sell = actual_buy + add_days.astype("timedelta64[D]")

    sell_idx = np.searchsorted(all_dates_d, target_sell, side="left")
    in_bounds = (sell_idx < n) & (buy_prices > 0)
    if not np.any(in_bounds):
        return {}, pd.DataFrame()

    cal_y = cal_y[in_bounds]
    cal_leap = cal_leap[in_bounds]
    cal_doy = cal_doy[in_bounds]
    actual_buy = actual_buy[in_bounds]
    buy_prices = buy_prices[in_bounds]
    sell_idx = sell_idx[in_bounds]
    sell_dates = all_dates_d[sell_idx]
    sell_prices = prices[sell_idx]

    hold_days = (sell_dates - actual_buy).astype(np.int64)
    valid_hold = (hold_days > 365) & (hold_days <= 395)
    if not np.any(valid_hold):
        return {}, pd.DataFrame()

    cal_y = cal_y[valid_hold]
    cal_leap = cal_leap[valid_hold]
    cal_doy = cal_doy[valid_hold]
    buy_prices = buy_prices[valid_hold]
    sell_dates = sell_dates[valid_hold]
    sell_prices = sell_prices[valid_hold]
    hold_days = hold_days[valid_hold]

    gross_ret = (sell_prices - buy_prices) / buy_prices
    after_tax_ret = np.where(gross_ret > 0.0, gross_ret * (1.0 - ltcg_tax_rate), gross_ret)

    # Canonical non-leap day code 0..364 for cal_d
    buy_code = np.where(cal_leap & (cal_doy > 59), cal_doy - 1, cal_doy)

    # Sell day code 0..365 (preserving Feb 29 as code 365 if a sell falls on Feb 29)
    _, sd_leap, sd_doy = _doy_and_leap(sell_dates)
    sell_code = np.where(
        sd_leap & (sd_doy == 59),
        365,
        np.where(sd_leap & (sd_doy > 59), sd_doy - 1, sd_doy),
    )

    order = np.argsort(buy_code, kind="mergesort")
    b_sorted = buy_code[order]
    y_sorted = cal_y[order].astype(np.float64)
    r_sorted = after_tax_ret[order]
    h_sorted = hold_days[order]
    s_sorted = sell_code[order]

    uniq_b, starts, counts = np.unique(b_sorted, return_index=True, return_counts=True)
    keep = counts >= min_samples
    if not np.any(keep):
        return {}, pd.DataFrame()

    uniq_b = uniq_b[keep]
    starts = starts[keep]
    counts = counts[keep]

    m_days = len(uniq_b)
    decay_rate = np.log(2.0) / max(float(decay_half_life), 0.25)
    avg_rets = np.empty(m_days, dtype=np.float64)
    w_avg_rets = np.empty(m_days, dtype=np.float64)
    med_rets = np.empty(m_days, dtype=np.float64)
    win_rates = np.empty(m_days, dtype=np.float64)
    min_holds = np.empty(m_days, dtype=np.int64)
    max_holds = np.empty(m_days, dtype=np.int64)
    avg_holds = np.empty(m_days, dtype=np.float64)
    sell_codes_mode = np.empty(m_days, dtype=np.int64)

    for i in range(m_days):
        a = int(starts[i])
        b = a + int(counts[i])
        ys = y_sorted[a:b]
        rs = r_sorted[a:b]
        hs = h_sorted[a:b]
        ss = s_sorted[a:b]
        avg_rets[i] = float(rs.mean())
        ages = np.max(ys) - ys
        raw_w = np.exp(-decay_rate * ages)
        w = raw_w / np.sum(raw_w)
        w_avg_rets[i] = float(np.dot(w, rs))
        med_rets[i] = float(np.median(rs))
        win_rates[i] = float((rs > 0.0).mean() * 100.0)
        min_holds[i] = int(hs.min())
        max_holds[i] = int(hs.max())
        avg_holds[i] = float(hs.mean())
        vals, vcnts = np.unique(ss, return_counts=True)
        sell_codes_mode[i] = int(vals[int(np.argmax(vcnts))])

    buy_days_str = _MMDD_NON_LEAP[uniq_b]
    sell_str_tbl = np.append(_MMDD_NON_LEAP, "02-29")
    sell_days_str = sell_str_tbl[sell_codes_mode]

    summary = pd.DataFrame(
        {
            "buy_day": buy_days_str,
            "sell_day": sell_days_str,
            "avg_after_tax_return_pct": np.round(avg_rets * 100.0, 2),
            "weighted_avg_after_tax_return_pct": np.round(w_avg_rets * 100.0, 2),
            "median_after_tax_return_pct": np.round(med_rets * 100.0, 2),
            "win_rate_pct": np.round(win_rates, 1),
            "min_holding_days": min_holds,
            "max_holding_days": max_holds,
            "avg_holding_days": np.round(avg_holds, 2),
            "sample_years": counts.astype(int),
        }
    )

    best_idx = int(np.argmax(avg_rets))
    best_stats = summary.iloc[best_idx].to_dict()
    return best_stats, summary


def build_summary_table(
    assets_map: dict[str, str],
    prices_map: dict[str, pd.DataFrame],
    ltcg_tax_rate: float = 0.15,
    min_samples: int = 3,
    ref_date: date | None = None,
    decay_half_life: float = 4.0,
) -> pd.DataFrame:
    """Build the full sortable table of optimal LTCG buy/sell dates across all assets."""
    today = ref_date or date.today()
    rows: list[dict] = []

    for sym, full_name in assets_map.items():
        df = prices_map.get(sym)
        if df is None or df.empty:
            continue
        best, _ = analyze_ltcg_by_day(
            df,
            ltcg_tax_rate=ltcg_tax_rate,
            min_samples=min_samples,
            decay_half_life=decay_half_life,
        )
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
                "Weighted Avg After-Tax Return (%)": best["weighted_avg_after_tax_return_pct"],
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
