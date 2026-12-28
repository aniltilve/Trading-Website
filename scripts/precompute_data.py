"""
Nightly precompute script for Crypto & Stock LTCG Optimal Buy/Sell Scanner.
Fetches all ~5,000 US stocks (Wilshire 5000 + S&P 500 + Major ETFs) and all
eligible CoinMetrics Community crypto assets, precomputes LTCG optimal buy/sell
tables across IRS tax brackets (0%, 15%, 20%) using Half-Sample Mode, and writes compact
Parquet snapshots under `data/`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timedelta, timezone

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from ltcg_engine import (
    EQUITY_START_DATE,
    EXCLUDED_EQUITY_SELL_WINDOWS,
    STALE_DAYS_THRESHOLD,
    build_summary_table,
    partition_active_and_stale,
    fetch_all_prices,
    get_eligible_community_assets,
)
from stock_engine import (
    MAJOR_ETFS,
    fetch_all_mutual_fund_prices,
    get_mutual_funds_universe,
    STOCK_START_DATE,
    fetch_all_stock_prices,
    get_all_us_stocks_universe,
    get_sp500_universe,
    get_wilshire_5000_universe,
)

TAX_RATES = (0.0, 0.15, 0.20)
DATA_DIR = os.path.join(ROOT, "data")
PRICE_CACHE_DIR = os.path.join(DATA_DIR, "price_cache")
os.makedirs(PRICE_CACHE_DIR, exist_ok=True)


def load_price_cache(cache_path: str) -> dict[str, pd.DataFrame]:
    if not os.path.exists(cache_path):
        return {}
    try:
        raw = pd.read_parquet(cache_path)
    except Exception as exc:
        print(f"  [Cache] Warning: failed to read {cache_path}: {exc}")
        return {}
    if raw.empty:
        return {}
    raw["date"] = pd.to_datetime(raw["date"], errors="coerce")
    raw["price"] = pd.to_numeric(raw["price"], errors="coerce")
    raw = raw.dropna(subset=["ticker", "date", "price"])
    out: dict[str, pd.DataFrame] = {}
    for sym, grp in raw.groupby("ticker", sort=False):
        df = (
            grp[["date", "price"]]
            .drop_duplicates(subset=["date"], keep="last")
            .sort_values("date")
            .set_index("date")
        )
        df.index.name = "date"
        if not df.empty:
            out[str(sym)] = df
    return out


def save_price_cache(cache_path: str, prices_map: dict[str, pd.DataFrame]) -> None:
    frames: list[pd.DataFrame] = []
    for sym, df in prices_map.items():
        if df is None or df.empty:
            continue
        idx_dt = pd.to_datetime(df.index, errors="coerce")
        if getattr(idx_dt, "tz", None) is not None:
            idx_dt = idx_dt.tz_localize(None)
        tmp = pd.DataFrame({
            "ticker": str(sym),
            "date": idx_dt,
            "price": pd.to_numeric(df["price"], errors="coerce").values,
        })
        tmp = tmp.dropna(subset=["date", "price"])
        if not tmp.empty:
            frames.append(tmp)
    if not frames:
        return
    out_df = pd.concat(frames, ignore_index=True)
    out_df = out_df.drop_duplicates(subset=["ticker", "date"], keep="last").sort_values(["ticker", "date"])
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    out_df.to_parquet(cache_path, index=False, compression="zstd")


def fetch_incremental_prices(
    cache_path: str,
    universe: dict[str, str],
    fetcher_fn,
    is_crypto: bool = False,
    progress_cb=None,
):
    cached = load_price_cache(cache_path)
    today_d = datetime.now(timezone.utc).date()
    fresh_cutoff = pd.Timestamp(today_d - timedelta(days=1))

    up_to_date: list[str] = []
    inc_by_date: dict[str, list[str]] = {}
    new_syms: list[str] = []
    result: dict[str, pd.DataFrame] = {}
    src_counts: dict[str, int] = {}

    for sym in universe.keys():
        c_df = cached.get(sym)
        if c_df is not None and not c_df.empty:
            latest_ts = pd.Timestamp(c_df.index.max()).normalize()
            if latest_ts >= fresh_cutoff:
                up_to_date.append(sym)
                result[sym] = c_df
            else:
                next_d = (latest_ts + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
                inc_by_date.setdefault(next_d, []).append(sym)
        else:
            new_syms.append(sym)

    if up_to_date:
        src_counts["cached"] = len(up_to_date)

    if len(inc_by_date) > 12:
        sorted_dates = sorted(inc_by_date.keys())
        bucketed: dict[str, list[str]] = {}
        recent_cutoff = (today_d - timedelta(days=7)).strftime("%Y-%m-%d")
        older_min: str | None = None
        older_syms: list[str] = []
        for d_str in sorted_dates:
            if d_str >= recent_cutoff:
                bucketed[d_str] = inc_by_date[d_str]
            else:
                if older_min is None:
                    older_min = d_str
                older_syms.extend(inc_by_date[d_str])
        if older_syms and older_min is not None:
            bucketed[older_min] = older_syms
        inc_by_date = bucketed

    inc_total = sum(len(v) for v in inc_by_date.values())
    for start_d, syms in sorted(inc_by_date.items()):
        if is_crypto:
            tail_map = fetcher_fn(syms, start_time=start_d, progress_cb=progress_cb)
        else:
            res = fetcher_fn(syms, start_date=start_d, progress_cb=progress_cb)
            tail_map, sc = res if isinstance(res, tuple) else (res, {})
            for k, v in sc.items():
                src_counts[k] = src_counts.get(k, 0) + int(v)
        for sym in syms:
            base_df = cached[sym]
            t_df = tail_map.get(sym)
            if t_df is not None and not t_df.empty:
                merged = pd.concat([base_df, t_df])
                merged = merged[~merged.index.duplicated(keep="last")].sort_index()
                merged.index.name = "date"
                result[sym] = merged
            else:
                result[sym] = base_df

    if new_syms:
        if is_crypto:
            new_map = fetcher_fn(new_syms, progress_cb=progress_cb)
        else:
            res = fetcher_fn(new_syms, progress_cb=progress_cb)
            new_map, sc = res if isinstance(res, tuple) else (res, {})
            for k, v in sc.items():
                src_counts[k] = src_counts.get(k, 0) + int(v)
        for sym, n_df in new_map.items():
            if n_df is not None and not n_df.empty:
                n_df = n_df[~n_df.index.duplicated(keep="last")].sort_index()
                n_df.index.name = "date"
                result[sym] = n_df

    updated_cache = dict(cached)
    updated_cache.update(result)
    save_price_cache(cache_path, updated_cache)
    print(
        f"  [Cache] {os.path.basename(cache_path)}: universe={len(universe)} | "
        f"up_to_date={len(up_to_date)} | incremental={inc_total} | new={len(new_syms)} | ready={len(result)}"
    )
    if is_crypto:
        return result
    return result, src_counts


def build_multi_tax_snapshot(
    assets_map: dict[str, str],
    prices_map: dict[str, pd.DataFrame],
    valid_windows: tuple[tuple[str, str | None], ...] | None = None,
    excluded_sell_windows: tuple[tuple[str, str], ...] | None = None,
    min_buy_date: str | None = None,
) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for tax in TAX_RATES:
        df = build_summary_table(
            assets_map=assets_map,
            prices_map=prices_map,
            ltcg_tax_rate=tax,
            min_samples=2,
            valid_windows=valid_windows,
            excluded_sell_windows=excluded_sell_windows,
            min_buy_date=min_buy_date,
        )
        if not df.empty:
            df["Tax Rate"] = int(round(tax * 100))
            # Store dates as ISO strings for clean Parquet portability
            for col in ("Next Buy Date", "Next Sell Date", "History Start", "History End"):
                if col in df.columns:
                    df[col] = df[col].astype(str)
            frames.append(df)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Precompute Crypto & Stock LTCG Parquet snapshots.")
    parser.add_argument("--stock-limit", type=int, default=0, help="Max US stocks to include (0 = all available US stocks & major ETFs)")
    parser.add_argument("--mf-limit", type=int, default=2000, help="Max US mutual funds to include (default 2000)")
    parser.add_argument("--skip-stocks", action="store_true")
    parser.add_argument("--skip-mf", action="store_true")
    parser.add_argument("--skip-crypto", action="store_true")
    args = parser.parse_args()

    os.makedirs(DATA_DIR, exist_ok=True)
    meta_path = os.path.join(DATA_DIR, "metadata.json")
    delisted_path = os.path.join(DATA_DIR, "delisted_stale_assets.json")
    meta = {}
    if os.path.exists(meta_path):
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
        except Exception:
            meta = {}

    delisted = {"crypto": [], "stocks": [], "mutual_funds": []}
    if os.path.exists(delisted_path):
        try:
            with open(delisted_path, "r", encoding="utf-8") as f:
                prev_delisted = json.load(f)
            for _k in ("crypto", "stocks", "mutual_funds"):
                if isinstance(prev_delisted.get(_k), list):
                    delisted[_k] = prev_delisted[_k]
        except Exception:
            pass

    # 1. Precompute Crypto (all eligible CoinMetrics Community assets)
    if not args.skip_crypto:
        t0 = time.time()
        print("[Crypto] Discovering CoinMetrics Community assets...")
        cm_assets = get_eligible_community_assets(min_samples=2)
        print(f"[Crypto] Fetching daily PriceUSD for {len(cm_assets)} assets...")
        crypto_cache_path = os.path.join(PRICE_CACHE_DIR, "crypto_prices.parquet")
        cm_prices = fetch_incremental_prices(
            crypto_cache_path,
            cm_assets,
            fetch_all_prices,
            is_crypto=True,
        )
        active_cm_prices, cm_stale = partition_active_and_stale(
            cm_assets, cm_prices, max_stale_days=STALE_DAYS_THRESHOLD
        )
        print(f"[Crypto] Active: {len(active_cm_prices)}, Stale/Delisted (> {STALE_DAYS_THRESHOLD}d): {len(cm_stale)}")
        df_cm = build_multi_tax_snapshot(cm_assets, active_cm_prices)
        cm_out = os.path.join(DATA_DIR, "crypto_snapshot.parquet")
        df_cm.to_parquet(cm_out, index=False, compression="snappy")
        n_cm = int(df_cm[df_cm["Tax Rate"] == 15]["Asset"].nunique()) if not df_cm.empty else 0
        print(f"[Crypto] Saved {cm_out} ({n_cm} assets, {os.path.getsize(cm_out)/1024:.1f} KB) in {time.time()-t0:.1f}s")
        meta["crypto_updated_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        meta["crypto_assets"] = n_cm
        meta["crypto_stale"] = len(cm_stale)
        delisted["crypto"] = cm_stale

    # 2. Precompute Stocks (Wilshire 5000 + S&P 500 + Major ETFs)
    if not args.skip_stocks:
        t0 = time.time()
        if args.stock_limit <= 0:
            print("[Stocks] Building ALL US equities & major ETFs universe...")
            universe = get_all_us_stocks_universe()
        else:
            print(f"[Stocks] Building US equity universe (limit={args.stock_limit})...")
            universe = dict(MAJOR_ETFS)
            if args.stock_limit <= 550:
                universe.update(get_sp500_universe())
            else:
                universe.update(get_wilshire_5000_universe())
                universe.update(get_sp500_universe())

            # Trim to stock_limit while preserving ETFs + top ranked stocks
            if len(universe) > args.stock_limit:
                items = list(universe.items())[: args.stock_limit]
                universe = dict(items)

        print(f"[Stocks] Fetching daily history (>= {STOCK_START_DATE}) for {len(universe)} stocks...")
        def _log_prog(step: int, total: int, msg: str) -> None:
            if step == 1 or step == total or step % 5 == 0:
                print(f"  [Stocks] {step}/{total}: {msg}")

        stocks_cache_path = os.path.join(PRICE_CACHE_DIR, "stocks_prices.parquet")
        st_prices, src_counts = fetch_incremental_prices(
            stocks_cache_path,
            universe,
            fetch_all_stock_prices,
            is_crypto=False,
            progress_cb=_log_prog,
        )
        active_st_prices, st_stale = partition_active_and_stale(
            universe, st_prices, max_stale_days=STALE_DAYS_THRESHOLD
        )
        print(f"[Stocks] Active: {len(active_st_prices)}, Stale/Delisted (> {STALE_DAYS_THRESHOLD}d): {len(st_stale)}")
        df_st = build_multi_tax_snapshot(
            universe,
            active_st_prices,
            excluded_sell_windows=EXCLUDED_EQUITY_SELL_WINDOWS,
            min_buy_date=EQUITY_START_DATE,
        )
        st_out = os.path.join(DATA_DIR, "stocks_snapshot.parquet")
        df_st.to_parquet(st_out, index=False, compression="snappy")
        n_st = int(df_st[df_st["Tax Rate"] == 15]["Asset"].nunique()) if not df_st.empty else 0
        print(f"[Stocks] Saved {st_out} ({n_st} stocks, {os.path.getsize(st_out)/1024:.1f} KB) in {time.time()-t0:.1f}s | sources={src_counts}")
        meta["stocks_updated_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        meta["stocks_assets"] = n_st
        meta["stocks_stale"] = len(st_stale)
        delisted["stocks"] = st_stale
        meta["stocks_sources"] = src_counts
        meta["stock_universe"] = (
            "All US Equities & Major ETFs"
            if args.stock_limit <= 0
            else f"Top {args.stock_limit} US Equities & Major ETFs"
        )


    # 3. Precompute Mutual Funds (Flagship + SEC US Mutual Funds)
    if not args.skip_mf:
        t0 = time.time()
        print(f"[Mutual Funds] Building mutual fund universe (limit={args.mf_limit})...")
        mf_universe = get_mutual_funds_universe(limit=args.mf_limit)
        print(f"[Mutual Funds] Fetching daily history (>= {STOCK_START_DATE}) for {len(mf_universe)} funds...")

        def _log_mf_prog(step: int, total: int, msg: str) -> None:
            if step == 1 or step == total or step % 5 == 0:
                print(f"  [Mutual Funds] {step}/{total}: {msg}")

        mf_cache_path = os.path.join(PRICE_CACHE_DIR, "mutual_funds_prices.parquet")
        mf_prices, mf_src_counts = fetch_incremental_prices(
            mf_cache_path,
            mf_universe,
            fetch_all_mutual_fund_prices,
            is_crypto=False,
            progress_cb=_log_mf_prog,
        )
        active_mf_prices, mf_stale = partition_active_and_stale(
            mf_universe, mf_prices, max_stale_days=STALE_DAYS_THRESHOLD
        )
        print(f"[Mutual Funds] Active: {len(active_mf_prices)}, Stale/Delisted (> {STALE_DAYS_THRESHOLD}d): {len(mf_stale)}")
        df_mf = build_multi_tax_snapshot(
            mf_universe,
            active_mf_prices,
            excluded_sell_windows=EXCLUDED_EQUITY_SELL_WINDOWS,
            min_buy_date=EQUITY_START_DATE,
        )
        mf_out = os.path.join(DATA_DIR, "mutual_funds_snapshot.parquet")
        df_mf.to_parquet(mf_out, index=False, compression="snappy")
        n_mf = int(df_mf[df_mf["Tax Rate"] == 15]["Asset"].nunique()) if not df_mf.empty else 0
        print(
            f"[Mutual Funds] Saved {mf_out} ({n_mf} funds, {os.path.getsize(mf_out)/1024:.1f} KB) "
            f"in {time.time()-t0:.1f}s | sources={mf_src_counts}"
        )
        meta["mutual_funds_updated_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        meta["mutual_funds_assets"] = n_mf
        meta["mutual_funds_stale"] = len(mf_stale)
        delisted["mutual_funds"] = mf_stale
        meta["mutual_funds_sources"] = mf_src_counts

    meta["mode_method"] = "half_sample_mode"
    meta["stock_start_date"] = STOCK_START_DATE
    meta["equity_start_date"] = EQUITY_START_DATE
    meta["excluded_equity_sell_windows"] = [[s, e] for s, e in EXCLUDED_EQUITY_SELL_WINDOWS]
    meta.pop("ltcg_windows", None)
    meta["stale_days_threshold"] = STALE_DAYS_THRESHOLD
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print("Precompute complete:", meta)

    delisted["updated_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    delisted["stale_days_threshold"] = STALE_DAYS_THRESHOLD
    with open(delisted_path, "w", encoding="utf-8") as f:
        json.dump(delisted, f, indent=2)
    print(f"Updated {delisted_path}")


if __name__ == "__main__":
    main()
