"""
CoinMetrics Community API + IRS Minimum-Hold LTCG Optimal Buy/Sell Engine
=========================================================================
Discovers all eligible crypto assets from the CoinMetrics Community API,
batch-fetches their daily PriceUSD histories, and computes the optimal calendar
buy/sell dates maximizing average after-tax IRS Long-Term Capital Gains return.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date
from typing import Callable

import numpy as np
import pandas as pd
import requests
from coinmetrics.api_client import CoinMetricsClient

CM_TIMESERIES_URL = "https://community-api.coinmetrics.io/v4/timeseries/asset-metrics"


def get_eligible_community_assets(min_samples: int = 3) -> dict[str, str]:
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


def _fetch_price_batch(assets: list[str]) -> dict[str, pd.DataFrame]:
    """Fetch full daily PriceUSD history for a batch of assets in one paginated query."""
    params: dict | None = {
        "assets": ",".join(a.lower() for a in assets),
        "metrics": "PriceUSD",
        "frequency": "1d",
        "page_size": 10000,
    }
    url: str | None = CM_TIMESERIES_URL
    rows: list[dict] = []

    while url:
        resp = requests.get(url, params=params, timeout=30)
        resp.raise_for_status()
        payload = resp.json()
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
    batch_size: int = 12,
    max_workers: int = 6,
    progress_cb: Callable[[int, int], None] | None = None,
) -> dict[str, pd.DataFrame]:
    """Concurrently fetch daily PriceUSD DataFrames for all requested assets."""
    batches = [assets[i : i + batch_size] for i in range(0, len(assets), batch_size)]
    total = len(batches)
    all_prices: dict[str, pd.DataFrame] = {}
    completed = 0

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(_fetch_price_batch, b): b for b in batches}
        for fut in as_completed(futures):
            try:
                batch_data = fut.result()
                all_prices.update(batch_data)
            except Exception:
                for sym in futures[fut]:
                    try:
                        all_prices.update(_fetch_price_batch([sym]))
                    except Exception:
                        continue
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
    """Compute after-tax IRS LTCG return stats for every calendar buy day (MM-DD)."""
    if df.empty or len(df) < 370:
        return {}, pd.DataFrame()

    all_dates = df.index
    prices = df["price"].to_numpy(dtype=np.float64)
    valid_mask = ~((all_dates.month == 2) & (all_dates.day == 29))
    buy_indices = np.flatnonzero(valid_mask)

    day_results: dict[str, list[tuple[float, int, str]]] = {}

    for bi in buy_indices:
        buy_date = all_dates[bi]
        buy_price = prices[bi]
        if buy_price <= 0:
            continue

        target_sell_date = buy_date + pd.DateOffset(years=1) + pd.Timedelta(days=1)
        si = int(all_dates.searchsorted(target_sell_date))
        if si >= len(all_dates):
            continue

        sell_date = all_dates[si]
        sell_price = prices[si]
        hold_days = int((sell_date - buy_date).days)
        if hold_days > 395:
            continue

        gross_ret = (sell_price - buy_price) / buy_price
        after_tax_ret = gross_ret * (1.0 - ltcg_tax_rate) if gross_ret > 0.0 else gross_ret
        buy_mmdd = buy_date.strftime("%m-%d")
        sell_mmdd = sell_date.strftime("%m-%d")
        day_results.setdefault(buy_mmdd, []).append((float(after_tax_ret), hold_days, sell_mmdd))

    per_day_rows: list[dict] = []
    best_stats: dict = {}
    best_avg = -np.inf

    for buy_mmdd, records in sorted(day_results.items()):
        if len(records) < min_samples:
            continue

        rets = np.array([r[0] for r in records], dtype=np.float64)
        holds = np.array([r[1] for r in records], dtype=np.int64)
        avg_ret = float(np.mean(rets))
        med_ret = float(np.median(rets))
        win_rate = float(np.mean(rets > 0.0) * 100.0)
        sell_mmdd = pd.Series([r[2] for r in records]).mode().iloc[0]

        row = {
            "buy_day": buy_mmdd,
            "sell_day": sell_mmdd,
            "avg_after_tax_return_pct": round(avg_ret * 100.0, 2),
            "median_after_tax_return_pct": round(med_ret * 100.0, 2),
            "win_rate_pct": round(win_rate, 1),
            "min_holding_days": int(np.min(holds)),
            "max_holding_days": int(np.max(holds)),
            "avg_holding_days": round(float(np.mean(holds)), 2),
            "sample_years": int(len(records)),
        }
        per_day_rows.append(row)

        if avg_ret > best_avg:
            best_avg = avg_ret
            best_stats = row

    all_days_df = pd.DataFrame(per_day_rows)
    return best_stats, all_days_df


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
