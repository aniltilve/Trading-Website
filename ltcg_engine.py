"""
CoinMetrics Community API + IRS Minimum-Hold LTCG Optimal Buy/Sell Engine
=========================================================================
Fast vectorized IRS LTCG optimizer + rate-limit-safe CoinMetrics batch fetcher.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, timedelta
from typing import Callable

import numpy as np
import pandas as pd
import requests
from coinmetrics.api_client import CoinMetricsClient

CM_TIMESERIES_URL = "https://community-api.coinmetrics.io/v4/timeseries/asset-metrics"

EQUITY_START_DATE = "1942-01-01"
STALE_DAYS_THRESHOLD = 30
EXCLUDED_EQUITY_SELL_WINDOWS: tuple[tuple[str, str], ...] = (
    ("1997-07-29", "1997-12-31"),  # Mandatory 18-month holding period for sales
)

# Precompute (is_leap, doy) -> "MM-DD" lookup tables for fast O(1) formatting
def _build_mmdd_tables() -> tuple[np.ndarray, np.ndarray]:
    non_leap = pd.date_range("2023-01-01", "2023-12-31", freq="D").strftime("%m-%d").to_numpy()
    leap = pd.date_range("2024-01-01", "2024-12-31", freq="D").strftime("%m-%d").to_numpy()
    return non_leap, leap


_MMDD_NON_LEAP, _MMDD_LEAP = _build_mmdd_tables()


def half_sample_mode(values: np.ndarray) -> float:
    """Compute the Bickel & Fruehwirth (2006) Half-Sample Mode (HSM)."""
    xs = np.asarray(values, dtype=float)
    xs = xs[np.isfinite(xs)]
    n = len(xs)
    if n == 0:
        return float("nan")
    if n == 1:
        return float(xs[0])
    xs.sort()
    while len(xs) > 3:
        m = len(xs)
        h = (m + 1) // 2
        widths = xs[h - 1:] - xs[:m - h + 1]
        j = int(np.argmin(widths))
        xs = xs[j : j + h]
    if len(xs) == 2:
        return float(0.5 * (xs[0] + xs[1]))
    d1 = xs[1] - xs[0]
    d2 = xs[2] - xs[1]
    if d1 < d2:
        return float(0.5 * (xs[0] + xs[1]))
    if d2 < d1:
        return float(0.5 * (xs[1] + xs[2]))
    return float(xs[1])


def completed_calendar_years(start_d: date, end_d: date) -> int:
    """Exact completed calendar years between start_d and end_d."""
    if end_d <= start_d:
        return 0
    return max(0, (end_d.year - start_d.year) - ((end_d.month, end_d.day) < (start_d.month, start_d.day)))


def max_equity_ltcg_cycles(ref_date: date | None = None) -> int:
    """Total completed calendar-year LTCG cycles from 1942-01-01 to ref_date."""
    today = ref_date or date.today()
    return completed_calendar_years(date.fromisoformat(EQUITY_START_DATE), today)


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


def _fetch_price_batch(
    assets: list[str],
    max_retries: int = 3,
    start_time: str | None = None,
) -> dict[str, pd.DataFrame]:
    """Fetch daily PriceUSD history for a batch of assets with 429 backoff."""
    params: dict | None = {
        "assets": ",".join(a.lower() for a in assets),
        "metrics": "PriceUSD",
        "frequency": "1d",
        "page_size": 10000,
    }
    if start_time:
        params["start_time"] = start_time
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
    start_time: str | None = None,
) -> dict[str, pd.DataFrame]:
    """Rate-limit-safe concurrent batch fetch of daily PriceUSD DataFrames."""
    batches = [assets[i : i + batch_size] for i in range(0, len(assets), batch_size)]
    total = len(batches)
    all_prices: dict[str, pd.DataFrame] = {}
    completed = 0

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(_fetch_price_batch, b, 3, start_time): b for b in batches}
        for fut in as_completed(futures):
            try:
                all_prices.update(fut.result())
            except Exception:
                pass
            completed += 1
            if progress_cb:
                progress_cb(completed, total)

    return all_prices


def irs_ltcg_min_sell_date(buy_d: date) -> date:
    """Exact earliest IRS LTCG sell date per IRC §1222(3) & Rev. Rul. 66-7."""
    if buy_d.month == 2 and buy_d.day >= 28:
        return date(buy_d.year + 1, 3, 1)
    return date(buy_d.year + 1, buy_d.month, buy_d.day) + timedelta(days=1)


def irs_ltcg_min_sell_dates_np(buy_dates_d: np.ndarray) -> np.ndarray:
    """Vectorized earliest IRS LTCG sell date for datetime64[D] array (IRC §1222(3) & Rev. Rul. 66-7)."""
    y_m = buy_dates_d.astype("datetime64[M]")
    y_y = buy_dates_d.astype("datetime64[Y]")
    year = y_y.astype(np.int64) + 1970
    month = (y_m - y_y.astype("datetime64[M]")).astype(np.int64) + 1
    day = (buy_dates_d - y_m.astype("datetime64[D]")).astype(np.int64) + 1

    is_leap_y = (year % 4 == 0) & ((year % 100 != 0) | (year % 400 == 0))
    y1 = year + 1
    is_leap_y1 = (y1 % 4 == 0) & ((y1 % 100 != 0) | (y1 % 400 == 0))

    crosses_feb29 = (
        (is_leap_y & ((month < 2) | ((month == 2) & (day <= 28))))
        | (is_leap_y1 & ((month >= 3) | ((month == 2) & (day == 28))))
    )
    delta_days = np.where(crosses_feb29, 367, 366).astype("timedelta64[D]")
    return buy_dates_d + delta_days


def compute_next_buy_sell_dates(buy_mmdd: str, ref_date: date | None = None) -> tuple[date, date, int]:
    """Compute upcoming buy date, earliest IRS LTCG sell date, and days until buy."""
    today = ref_date or date.today()
    month, day = (int(x) for x in buy_mmdd.split("-"))
    candidate = date(today.year, month, day)
    if candidate < today:
        candidate = date(today.year + 1, month, day)

    next_sell = irs_ltcg_min_sell_date(candidate)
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
    valid_windows: tuple[tuple[str, str | None], ...] | None = None,
    excluded_sell_windows: tuple[tuple[str, str], ...] | None = None,
    min_buy_date: str | None = None,
) -> tuple[dict, pd.DataFrame]:
    """Vectorized calendar-grid IRS minimum-hold LTCG return optimizer across all MM-DD buy days."""
    if df.empty or len(df) < 370:
        return {}, pd.DataFrame()

    all_dates_d = df.index.to_numpy(dtype="datetime64[D]")
    prices = df["price"].to_numpy(dtype=np.float64)
    n = len(all_dates_d)

    start_d = all_dates_d[0]
    if min_buy_date is not None:
        min_buy_d = np.datetime64(min_buy_date, "D")
        if min_buy_d > start_d:
            start_d = min_buy_d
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

    # Exact vectorized earliest IRS LTCG sell date per IRC §1222(3) & Rev. Rul. 66-7
    min_sell_dates = irs_ltcg_min_sell_dates_np(actual_buy)

    sell_idx = np.searchsorted(all_dates_d, min_sell_dates, side="left")
    in_bounds = (sell_idx < n) & (buy_prices > 0)
    if not np.any(in_bounds):
        return {}, pd.DataFrame()

    cal_y = cal_y[in_bounds]
    cal_leap = cal_leap[in_bounds]
    cal_doy = cal_doy[in_bounds]
    actual_buy = actual_buy[in_bounds]
    buy_prices = buy_prices[in_bounds]
    min_sell_dates = min_sell_dates[in_bounds]
    sell_idx = sell_idx[in_bounds]
    sell_dates = all_dates_d[sell_idx]
    sell_prices = prices[sell_idx]

    hold_days = (sell_dates - actual_buy).astype(np.int64)
    valid_hold = (sell_dates >= min_sell_dates) & (hold_days <= 395)
    if min_buy_date is not None:
        valid_hold &= actual_buy >= np.datetime64(min_buy_date, "D")
    if excluded_sell_windows is not None:
        for ex_start, ex_end in excluded_sell_windows:
            in_ex = (sell_dates >= np.datetime64(ex_start, "D")) & (
                sell_dates <= np.datetime64(ex_end, "D")
            )
            valid_hold &= ~in_ex
    if valid_windows is not None:
        win_mask = np.zeros(len(actual_buy), dtype=bool)
        for w_start, w_end in valid_windows:
            m = actual_buy >= np.datetime64(w_start, "D")
            if w_end is not None:
                m &= sell_dates <= np.datetime64(w_end, "D")
            win_mask |= m
        valid_hold &= win_mask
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

    uniq_keys, inv_idx, counts = np.unique(buy_code, return_inverse=True, return_counts=True)
    valid_grp_mask = counts >= min_samples
    if not np.any(valid_grp_mask):
        return {}, pd.DataFrame()

    row_valid = valid_grp_mask[inv_idx]
    num_g = int(np.sum(valid_grp_mask))
    old_to_new = np.full(len(uniq_keys), -1, dtype=np.int32)
    old_to_new[valid_grp_mask] = np.arange(num_g, dtype=np.int32)
    g_idx = old_to_new[inv_idx[row_valid]]

    v_rets = after_tax_ret[row_valid]
    v_holds = hold_days[row_valid]
    v_years = cal_y[row_valid].astype(np.float64)
    v_wins = (v_rets > 0.0).astype(np.float64)
    v_counts = counts[valid_grp_mask]

    avg_rets = np.bincount(g_idx, weights=v_rets, minlength=num_g) / v_counts
    win_rates = (np.bincount(g_idx, weights=v_wins, minlength=num_g) / v_counts) * 100.0
    avg_holds = np.bincount(g_idx, weights=v_holds, minlength=num_g) / v_counts

    min_holds = np.full(num_g, np.iinfo(np.int64).max, dtype=np.int64)
    max_holds = np.full(num_g, np.iinfo(np.int64).min, dtype=np.int64)
    np.minimum.at(min_holds, g_idx, v_holds)
    np.maximum.at(max_holds, g_idx, v_holds)

    # Fast medians via single lexsort by (g_idx, v_rets)
    order = np.lexsort((v_rets, g_idx))
    sorted_rets = v_rets[order]
    starts = np.zeros(num_g, dtype=np.int64)
    np.cumsum(v_counts[:-1], out=starts[1:])
    mid1 = starts + (v_counts - 1) // 2
    mid2 = starts + v_counts // 2
    med_rets = 0.5 * (sorted_rets[mid1] + sorted_rets[mid2])
    modal_rets = np.array(
        [
            half_sample_mode(sorted_rets[int(starts[k]) : int(starts[k]) + int(v_counts[k])])
            for k in range(num_g)
        ],
        dtype=float,
    )

    v_keys = uniq_keys[valid_grp_mask]
    buy_days_str = _MMDD_NON_LEAP[v_keys]
    sell_days_str = _MMDD_NON_LEAP[(v_keys + 1) % 365]

    summary = pd.DataFrame(
        {
            "buy_day": buy_days_str,
            "sell_day": sell_days_str,
            "avg_after_tax_return_pct": np.round(avg_rets * 100.0, 2),
            "modal_after_tax_return_pct": np.round(modal_rets * 100.0, 2),
            "median_after_tax_return_pct": np.round(med_rets * 100.0, 2),
            "win_rate_pct": np.round(win_rates, 1),
            "min_holding_days": min_holds.astype(int),
            "max_holding_days": max_holds.astype(int),
            "avg_holding_days": np.round(avg_holds, 2),
            "sample_years": v_counts.astype(int),
        }
    )

    best_idx = int(np.argmax(avg_rets))
    best_stats = summary.iloc[best_idx].to_dict()
    return best_stats, summary



def partition_active_and_stale(
    assets_map: dict[str, str],
    prices_map: dict[str, pd.DataFrame],
    ref_date: date | None = None,
    max_stale_days: int = STALE_DAYS_THRESHOLD,
) -> tuple[dict[str, pd.DataFrame], list[dict]]:
    """Split prices_map into active assets and stale/delisted assets (> max_stale_days old)."""
    ref_d = ref_date or date.today()
    active_prices: dict[str, pd.DataFrame] = {}
    stale_list: list[dict] = []
    for sym, df in prices_map.items():
        if df is None or df.empty:
            continue
        idx = pd.to_datetime(df.index)
        first_d = idx.min().date()
        last_d = idx.max().date()
        days_stale = int((ref_d - last_d).days)
        if days_stale > max_stale_days:
            stale_list.append(
                {
                    "ticker": sym,
                    "name": assets_map.get(sym, sym),
                    "history_start": first_d.isoformat(),
                    "history_end": last_d.isoformat(),
                    "days_stale": days_stale,
                }
            )
        else:
            active_prices[sym] = df
    stale_list.sort(key=lambda r: r["ticker"])
    return active_prices, stale_list


def build_summary_table(
    assets_map: dict[str, str],
    prices_map: dict[str, pd.DataFrame],
    ltcg_tax_rate: float = 0.15,
    min_samples: int = 3,
    ref_date: date | None = None,
    valid_windows: tuple[tuple[str, str | None], ...] | None = None,
    excluded_sell_windows: tuple[tuple[str, str], ...] | None = None,
    min_buy_date: str | None = None,
    max_stale_days: int | None = STALE_DAYS_THRESHOLD,
) -> pd.DataFrame:
    """Build the full sortable table of optimal LTCG buy/sell dates across all assets."""
    today = ref_date or date.today()
    if max_stale_days is not None:
        prices_map, _ = partition_active_and_stale(
            assets_map,
            prices_map,
            ref_date=today,
            max_stale_days=max_stale_days,
        )
    rows: list[dict] = []

    for sym, full_name in assets_map.items():
        df = prices_map.get(sym)
        if df is None or df.empty:
            continue
        best, _ = analyze_ltcg_by_day(
            df,
            ltcg_tax_rate=ltcg_tax_rate,
            min_samples=min_samples,
            valid_windows=valid_windows,
            excluded_sell_windows=excluded_sell_windows,
            min_buy_date=min_buy_date,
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
                "Modal After-Tax Return (%)": best["modal_after_tax_return_pct"],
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
