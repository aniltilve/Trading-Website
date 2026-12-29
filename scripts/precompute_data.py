#!/usr/bin/env python3
"""Precompute pre-tax LTCG optimal buy/sell snapshots (Crypto, Stocks, Mutual Funds).

Outputs per-category files so independent nightly jobs never collide:
  - data/{category}_snapshot.parquet
  - data/delisted_{category}.json
  - data/metadata_{category}.json
  - data/price_cache/{category}_prices.parquet (Actions-cached raw price history)
  - data/price_cache/{category}_unfetchable.json (negative cache; rechecked day 1/month)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import date, datetime, timedelta, timezone

import pandas as pd

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from ltcg_engine import (  # noqa: E402
    EQUITY_START_DATE,
    EXCLUDED_EQUITY_SELL_WINDOWS,
    STALE_DAYS_THRESHOLD,
    build_summary_table,
    fetch_all_prices,
    get_eligible_community_assets,
    partition_active_and_stale,
)
from stock_engine import (  # noqa: E402
    fetch_all_mutual_fund_prices,
    fetch_all_stock_prices,
    get_all_us_stocks_universe,
    get_mutual_funds_universe,
    get_wilshire_5000_universe,
)

DATA_DIR = os.path.join(ROOT_DIR, "data")
CACHE_DIR = os.path.join(DATA_DIR, "price_cache")
LEGACY_DELISTED_PATH = os.path.join(DATA_DIR, "delisted_stale_assets.json")
MIN_SAMPLES = 2


def load_price_cache(cache_path: str) -> dict[str, pd.DataFrame]:
    if not os.path.exists(cache_path):
        return {}
    try:
        df = pd.read_parquet(cache_path)
    except Exception as exc:
        print(f"  [Cache] Failed to read {cache_path}: {exc}")
        return {}
    if df.empty:
        return {}
    df["date"] = pd.to_datetime(df["date"])
    out: dict[str, pd.DataFrame] = {}
    for sym, grp in df.groupby("ticker", sort=False):
        sub = grp[["date", "price"]].set_index("date").sort_index()
        sub = sub[~sub.index.duplicated(keep="last")]
        out[str(sym)] = sub
    return out


def save_price_cache(cache_path: str, prices_map: dict[str, pd.DataFrame]) -> None:
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    frames: list[pd.DataFrame] = []
    for sym, df in prices_map.items():
        if df is None or df.empty:
            continue
        sub = pd.DataFrame({
            "ticker": str(sym),
            "date": pd.to_datetime(df.index),
            "price": pd.to_numeric(df["price"], errors="coerce").to_numpy(),
        })
        sub = sub.dropna(subset=["date", "price"])
        if not sub.empty:
            frames.append(sub)
    if not frames:
        return
    combined = pd.concat(frames, ignore_index=True)
    combined.to_parquet(cache_path, index=False, compression="zstd")


def load_json_file(path: str, default):
    if not os.path.exists(path):
        return default
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def save_json_file(path: str, payload) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def _merge_series(old_df: pd.DataFrame | None, new_df: pd.DataFrame | None) -> pd.DataFrame | None:
    if old_df is None or old_df.empty:
        return new_df
    if new_df is None or new_df.empty:
        return old_df
    merged = pd.concat([old_df, new_df]).sort_index()
    merged = merged[~merged.index.duplicated(keep="last")]
    return merged


def fetch_incremental_prices(
    category: str,
    cache_path: str,
    unfetchable_path: str,
    delisted_path: str,
    universe: dict[str, str],
    fetcher_fn,
    is_crypto: bool = False,
) -> tuple[dict[str, pd.DataFrame], dict[str, dict]]:
    """Fetch only missing tail dates or new tickers, skipping known dead tickers except on day 1."""
    today = date.today()
    monthly_recheck = (today.day == 1)
    fresh_cutoff = today - timedelta(days=1)
    recent_cutoff = today - timedelta(days=14)

    cached_prices = load_price_cache(cache_path)
    unfetchable_set: set[str] = set(load_json_file(unfetchable_path, []))
    delisted_payload = load_json_file(delisted_path, {})
    existing_delisted_map: dict[str, dict] = {
        str(item["ticker"]): item
        for item in delisted_payload.get("assets", [])
        if isinstance(item, dict) and "ticker" in item
    }

    prices_map: dict[str, pd.DataFrame] = {}
    presaved_delisted: dict[str, dict] = {}
    up_to_date = 0
    skipped_dead = 0
    recent_inc: list[tuple[str, date]] = []
    older_inc: list[tuple[str, date]] = []
    new_syms: list[str] = []

    for sym in universe:
        if not monthly_recheck:
            if sym in unfetchable_set:
                skipped_dead += 1
                continue
            if sym in existing_delisted_map:
                skipped_dead += 1
                if sym in cached_prices and not cached_prices[sym].empty:
                    prices_map[sym] = cached_prices[sym]
                else:
                    presaved_delisted[sym] = existing_delisted_map[sym]
                continue

        cdf = cached_prices.get(sym)
        if cdf is not None and not cdf.empty:
            last_d = cdf.index.max().date()
            if last_d >= fresh_cutoff:
                up_to_date += 1
                prices_map[sym] = cdf
            else:
                next_d = last_d + timedelta(days=1)
                if next_d >= recent_cutoff:
                    recent_inc.append((sym, next_d))
                else:
                    older_inc.append((sym, next_d))
        else:
            new_syms.append(sym)

    print(
        f"  [{category}] Cache summary (monthly_recheck={monthly_recheck}): "
        f"up_to_date={up_to_date}, recent_inc={len(recent_inc)}, "
        f"older_inc={len(older_inc)}, new={len(new_syms)}, skipped_dead={skipped_dead}"
    )

    def _run_fetch(syms: list[str], start_str: str | None) -> dict[str, pd.DataFrame]:
        if not syms:
            return {}
        if is_crypto:
            return fetcher_fn(syms, start_time=start_str)
        fetched, _ = fetcher_fn(syms, start_date=start_str, allow_fallback=False)
        return fetched

    # At most 2 incremental batch calls (recent <=14d, older >14d)
    for bucket_name, bucket in (("recent_inc", recent_inc), ("older_inc", older_inc)):
        if not bucket:
            continue
        min_d = min(nd for _, nd in bucket)
        syms = [s for s, _ in bucket]
        print(f"  [{category}] Fetching {bucket_name}: {len(syms)} tickers from {min_d.isoformat()}...")
        fetched = _run_fetch(syms, min_d.isoformat())
        for s in syms:
            merged = _merge_series(cached_prices.get(s), fetched.get(s))
            if merged is not None and not merged.empty:
                prices_map[s] = merged
                cached_prices[s] = merged
                unfetchable_set.discard(s)

    if new_syms:
        print(f"  [{category}] Fetching {len(new_syms)} new tickers (full history, allow_fallback=False)...")
        fetched_new = _run_fetch(new_syms, None)
        for s in new_syms:
            df_new = fetched_new.get(s)
            if df_new is not None and not df_new.empty:
                prices_map[s] = df_new
                cached_prices[s] = df_new
                unfetchable_set.discard(s)
            else:
                unfetchable_set.add(s)

    save_price_cache(cache_path, cached_prices)
    save_json_file(unfetchable_path, sorted(unfetchable_set))
    return prices_map, presaved_delisted


def _save_delisted_json(
    delisted_path: str,
    stale_list: list[dict],
    presaved_delisted: dict[str, dict],
    active_tickers: set[str],
    today: date,
) -> list[dict]:
    by_ticker: dict[str, dict] = {item["ticker"]: item for item in stale_list}
    for sym, entry in presaved_delisted.items():
        if sym not in by_ticker and sym not in active_tickers:
            item = dict(entry)
            try:
                hend = date.fromisoformat(str(item["history_end"]))
                item["days_stale"] = int((today - hend).days)
            except Exception:
                pass
            by_ticker[sym] = item
    merged_list = sorted(by_ticker.values(), key=lambda x: x["ticker"])
    save_json_file(
        delisted_path,
        {
            "updated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            "stale_days_threshold": STALE_DAYS_THRESHOLD,
            "count": len(merged_list),
            "assets": merged_list,
        },
    )
    return merged_list


def run_category(category: str, stock_limit: int, mf_limit: int) -> None:
    t0 = time.time()
    today = date.today()
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    snapshot_path = os.path.join(DATA_DIR, f"{category}_snapshot.parquet")
    delisted_path = os.path.join(DATA_DIR, f"delisted_{category}.json")
    metadata_path = os.path.join(DATA_DIR, f"metadata_{category}.json")
    cache_path = os.path.join(CACHE_DIR, f"{category}_prices.parquet")
    unfetchable_path = os.path.join(CACHE_DIR, f"{category}_unfetchable.json")

    if category == "crypto":
        print("[Crypto] Discovering CoinMetrics eligible assets...")
        universe = get_eligible_community_assets(min_samples=MIN_SAMPLES)
        prices_map, presaved_delisted = fetch_incremental_prices(
            "crypto", cache_path, unfetchable_path, delisted_path,
            universe, fetch_all_prices, is_crypto=True,
        )
        valid_windows = None
        excluded_sell_windows = None
        min_buy_date = None
        extra_meta = {}
    elif category == "stocks":
        if stock_limit and stock_limit > 0:
            print(f"[Stocks] Discovering top {stock_limit} US equities...")
            universe = get_wilshire_5000_universe(limit=stock_limit)
            universe_label = f"Top {stock_limit} US Equities & Major ETFs"
        else:
            print("[Stocks] Discovering ALL available US equities & Major ETFs...")
            universe = get_all_us_stocks_universe()
            universe_label = "All US Equities & Major ETFs"
        print(f"[Stocks] Universe size: {len(universe)}")
        prices_map, presaved_delisted = fetch_incremental_prices(
            "stocks", cache_path, unfetchable_path, delisted_path,
            universe, fetch_all_stock_prices, is_crypto=False,
        )
        valid_windows = None
        excluded_sell_windows = EXCLUDED_EQUITY_SELL_WINDOWS
        min_buy_date = EQUITY_START_DATE
        extra_meta = {"stock_universe": universe_label}
    elif category == "mutual_funds":
        print(f"[Mutual Funds] Discovering up to {mf_limit} US mutual funds...")
        universe = get_mutual_funds_universe(limit=mf_limit)
        print(f"[Mutual Funds] Universe size: {len(universe)}")
        prices_map, presaved_delisted = fetch_incremental_prices(
            "mutual_funds", cache_path, unfetchable_path, delisted_path,
            universe, fetch_all_mutual_fund_prices, is_crypto=False,
        )
        valid_windows = None
        excluded_sell_windows = EXCLUDED_EQUITY_SELL_WINDOWS
        min_buy_date = EQUITY_START_DATE
        extra_meta = {}
    else:
        raise ValueError(f"Unknown category: {category}")

    active_prices, stale_list = partition_active_and_stale(
        universe, prices_map, ref_date=today, max_stale_days=STALE_DAYS_THRESHOLD,
    )
    print(f"[{category}] Building pre-tax LTCG summary table for {len(active_prices)} active assets...")
    df_snap = build_summary_table(
        universe,
        active_prices,
        min_samples=MIN_SAMPLES,
        ref_date=today,
        valid_windows=valid_windows,
        excluded_sell_windows=excluded_sell_windows,
        min_buy_date=min_buy_date,
        max_stale_days=None,
    )

    if df_snap.empty:
        raise RuntimeError(f"[{category}] Precompute produced an empty snapshot!")

    df_snap.to_parquet(snapshot_path, index=False, compression="zstd")
    merged_delisted = _save_delisted_json(
        delisted_path, stale_list, presaved_delisted, set(active_prices.keys()), today,
    )
    size_kb = os.path.getsize(snapshot_path) / 1024.0

    meta = {
        "category": category,
        "updated_utc": now_utc,
        "active_assets": int(len(df_snap)),
        "stale_assets": int(len(merged_delisted)),
        "stale_days_threshold": STALE_DAYS_THRESHOLD,
        "min_samples": MIN_SAMPLES,
        "mode_method": "half_sample_mode",
        "return_basis": "pre_tax",
        "equity_start_date": EQUITY_START_DATE,
        "excluded_equity_sell_windows": [list(w) for w in EXCLUDED_EQUITY_SELL_WINDOWS],
        **extra_meta,
    }
    save_json_file(metadata_path, meta)
    print(
        f"[{category}] Done in {time.time() - t0:.1f}s -> {snapshot_path} "
        f"({len(df_snap)} active, {len(merged_delisted)} stale, {size_kb:.1f} KB)"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Precompute pre-tax LTCG snapshots")
    parser.add_argument(
        "--category",
        choices=["crypto", "stocks", "mutual_funds", "all"],
        default="all",
        help="Which asset category to precompute (default: all)",
    )
    parser.add_argument("--stock-limit", type=int, default=0, help="Max US stocks (0 = all)")
    parser.add_argument("--mf-limit", type=int, default=2000, help="Max US mutual funds")
    parser.add_argument("--skip-crypto", action="store_true", help="Skip CoinMetrics crypto")
    parser.add_argument("--skip-stocks", action="store_true", help="Skip US stocks")
    parser.add_argument("--skip-mf", action="store_true", help="Skip US mutual funds")
    args = parser.parse_args()

    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(CACHE_DIR, exist_ok=True)
    if os.path.exists(LEGACY_DELISTED_PATH):
        os.remove(LEGACY_DELISTED_PATH)
        print(f"Removed legacy {LEGACY_DELISTED_PATH}")

    cats = ["crypto", "stocks", "mutual_funds"] if args.category == "all" else [args.category]
    if args.skip_crypto and "crypto" in cats:
        cats.remove("crypto")
    if args.skip_stocks and "stocks" in cats:
        cats.remove("stocks")
    if args.skip_mf and "mutual_funds" in cats:
        cats.remove("mutual_funds")

    for cat in cats:
        run_category(cat, stock_limit=args.stock_limit, mf_limit=args.mf_limit)


if __name__ == "__main__":
    main()
