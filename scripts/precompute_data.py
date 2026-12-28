"""
Nightly precompute script for Crypto & Stock LTCG Optimal Buy/Sell Scanner.
Fetches all ~5,000 US stocks (Wilshire 5000 + S&P 500 + Major ETFs) and all
eligible CoinMetrics Community crypto assets, precomputes LTCG optimal buy/sell
tables across IRS tax brackets (0%, 15%, 20%) at lambda=0.95, and writes compact
Parquet snapshots under `data/`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from ltcg_engine import (
    EQUITY_START_DATE,
    EXCLUDED_EQUITY_SELL_WINDOWS,
    build_summary_table,
    fetch_all_prices,
    get_eligible_community_assets,
)
from stock_engine import (
    MAJOR_ETFS,
    fetch_all_mutual_fund_prices,
    get_mutual_funds_universe,
    STOCK_START_DATE,
    fetch_all_stock_prices,
    get_sp500_universe,
    get_wilshire_5000_universe,
)

TAX_RATES = (0.0, 0.15, 0.20)
DEFAULT_LAMBDA = 0.95
DATA_DIR = os.path.join(ROOT, "data")


def build_multi_tax_snapshot(
    assets_map: dict[str, str],
    prices_map: dict[str, pd.DataFrame],
    decay_lambda: float = DEFAULT_LAMBDA,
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
            decay_lambda=decay_lambda,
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
    parser.add_argument("--stock-limit", type=int, default=5000, help="Max US stocks to include (default 5000 = full Wilshire 5000)")
    parser.add_argument("--mf-limit", type=int, default=2000, help="Max US mutual funds to include (default 2000)")
    parser.add_argument("--skip-stocks", action="store_true")
    parser.add_argument("--skip-mf", action="store_true")
    parser.add_argument("--skip-crypto", action="store_true")
    args = parser.parse_args()

    os.makedirs(DATA_DIR, exist_ok=True)
    meta_path = os.path.join(DATA_DIR, "metadata.json")
    meta = {}
    if os.path.exists(meta_path):
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
        except Exception:
            meta = {}

    # 1. Precompute Crypto (all eligible CoinMetrics Community assets)
    if not args.skip_crypto:
        t0 = time.time()
        print("[Crypto] Discovering CoinMetrics Community assets...")
        cm_assets = get_eligible_community_assets(min_samples=2)
        print(f"[Crypto] Fetching daily PriceUSD for {len(cm_assets)} assets...")
        cm_prices = fetch_all_prices(list(cm_assets.keys()))
        df_cm = build_multi_tax_snapshot(cm_assets, cm_prices, decay_lambda=DEFAULT_LAMBDA)
        cm_out = os.path.join(DATA_DIR, "crypto_snapshot.parquet")
        df_cm.to_parquet(cm_out, index=False, compression="snappy")
        n_cm = int(df_cm[df_cm["Tax Rate"] == 15]["Asset"].nunique()) if not df_cm.empty else 0
        print(f"[Crypto] Saved {cm_out} ({n_cm} assets, {os.path.getsize(cm_out)/1024:.1f} KB) in {time.time()-t0:.1f}s")
        meta["crypto_updated_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        meta["crypto_assets"] = n_cm

    # 2. Precompute Stocks (Wilshire 5000 + S&P 500 + Major ETFs)
    if not args.skip_stocks:
        t0 = time.time()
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

        st_prices, src_counts = fetch_all_stock_prices(list(universe.keys()), progress_cb=_log_prog)
        df_st = build_multi_tax_snapshot(
            universe,
            st_prices,
            decay_lambda=DEFAULT_LAMBDA,
            excluded_sell_windows=EXCLUDED_EQUITY_SELL_WINDOWS,
            min_buy_date=EQUITY_START_DATE,
        )
        st_out = os.path.join(DATA_DIR, "stocks_snapshot.parquet")
        df_st.to_parquet(st_out, index=False, compression="snappy")
        n_st = int(df_st[df_st["Tax Rate"] == 15]["Asset"].nunique()) if not df_st.empty else 0
        print(f"[Stocks] Saved {st_out} ({n_st} stocks, {os.path.getsize(st_out)/1024:.1f} KB) in {time.time()-t0:.1f}s | sources={src_counts}")
        meta["stocks_updated_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        meta["stocks_assets"] = n_st
        meta["stocks_sources"] = src_counts


    # 3. Precompute Mutual Funds (Flagship + SEC US Mutual Funds)
    if not args.skip_mf:
        t0 = time.time()
        print(f"[Mutual Funds] Building mutual fund universe (limit={args.mf_limit})...")
        mf_universe = get_mutual_funds_universe(limit=args.mf_limit)
        print(f"[Mutual Funds] Fetching daily history (>= {STOCK_START_DATE}) for {len(mf_universe)} funds...")

        def _log_mf_prog(step: int, total: int, msg: str) -> None:
            if step == 1 or step == total or step % 5 == 0:
                print(f"  [Mutual Funds] {step}/{total}: {msg}")

        mf_prices, mf_src_counts = fetch_all_mutual_fund_prices(
            list(mf_universe.keys()), progress_cb=_log_mf_prog
        )
        df_mf = build_multi_tax_snapshot(
            mf_universe,
            mf_prices,
            decay_lambda=DEFAULT_LAMBDA,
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
        meta["mutual_funds_sources"] = mf_src_counts

    meta["decay_lambda"] = DEFAULT_LAMBDA
    meta["stock_start_date"] = STOCK_START_DATE
    meta["equity_start_date"] = EQUITY_START_DATE
    meta["excluded_equity_sell_windows"] = [[s, e] for s, e in EXCLUDED_EQUITY_SELL_WINDOWS]
    meta.pop("ltcg_windows", None)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print("Precompute complete:", meta)


if __name__ == "__main__":
    main()
