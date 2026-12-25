"""
Multi-API Stock History Engine (yfinance primary + Stooq & Yahoo v8 fallbacks)
==============================================================================
Fetches daily adjusted-close history (from 1998-01-01 onward) for US stocks & ETFs
using batched `yfinance` downloads, with automatic fallback to Stooq's free
public CSV endpoint and Yahoo Finance v8 chart JSON to avoid rate limits.
"""

from __future__ import annotations

import io
import json
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Callable

import pandas as pd
import requests
import yfinance as yf

STOCK_START_DATE = "1998-01-01"
STOCK_START_TS = pd.Timestamp(STOCK_START_DATE)

SP500_CSV_URL = "https://raw.githubusercontent.com/datasets/s-and-p-500-companies/main/data/constituents.csv"

MAJOR_ETFS: dict[str, str] = {
    "SPY": "SPDR S&P 500 ETF",
    "QQQ": "Invesco QQQ Trust",
    "IWM": "iShares Russell 2000 ETF",
    "DIA": "SPDR Dow Jones ETF",
    "VTI": "Vanguard Total Stock Market ETF",
    "GLD": "SPDR Gold Shares",
    "SLV": "iShares Silver Trust",
    "TLT": "iShares 20+ Year Treasury Bond ETF",
    "XLK": "Technology Select Sector SPDR",
    "XLF": "Financial Select Sector SPDR",
    "XLE": "Energy Select Sector SPDR",
    "XLV": "Health Care Select Sector SPDR",
    "SMH": "VanEck Semiconductor ETF",
}

TOP_LARGE_CAP: dict[str, str] = {
    **MAJOR_ETFS,
    "AAPL": "Apple Inc.", "MSFT": "Microsoft Corp.", "NVDA": "NVIDIA Corp.",
    "AMZN": "Amazon.com Inc.", "GOOGL": "Alphabet Inc.", "META": "Meta Platforms Inc.",
    "BRK-B": "Berkshire Hathaway B", "TSLA": "Tesla Inc.", "AVGO": "Broadcom Inc.",
    "LLY": "Eli Lilly & Co.", "JPM": "JPMorgan Chase", "WMT": "Walmart Inc.",
    "V": "Visa Inc.", "MA": "Mastercard Inc.", "UNH": "UnitedHealth Group",
    "XOM": "Exxon Mobil Corp.", "ORCL": "Oracle Corp.", "COST": "Costco Wholesale",
    "HD": "Home Depot Inc.", "PG": "Procter & Gamble", "JNJ": "Johnson & Johnson",
    "NFLX": "Netflix Inc.", "BAC": "Bank of America", "ABBV": "AbbVie Inc.",
    "CRM": "Salesforce Inc.", "CVX": "Chevron Corp.", "KO": "Coca-Cola Co.",
    "AMD": "Advanced Micro Devices", "PEP": "PepsiCo Inc.", "MRK": "Merck & Co.",
    "TMO": "Thermo Fisher Scientific", "ADBE": "Adobe Inc.", "CSCO": "Cisco Systems",
    "ACN": "Accenture plc", "MCD": "McDonald's Corp.", "LIN": "Linde plc",
    "ABT": "Abbott Laboratories", "DIS": "Walt Disney Co.", "WFC": "Wells Fargo",
    "INTU": "Intuit Inc.", "TXN": "Texas Instruments", "QCOM": "Qualcomm Inc.",
    "IBM": "IBM Corp.", "GE": "GE Aerospace", "CAT": "Caterpillar Inc.",
    "GS": "Goldman Sachs", "MS": "Morgan Stanley", "RTX": "RTX Corp.",
    "AMGN": "Amgen Inc.", "NOW": "ServiceNow Inc.", "SPGI": "S&P Global Inc.",
    "ISRG": "Intuitive Surgical", "BKNG": "Booking Holdings", "BLK": "BlackRock Inc.",
    "HON": "Honeywell Intl.", "LOW": "Lowe's Companies", "T": "AT&T Inc.",
    "VZ": "Verizon Communications", "NEE": "NextEra Energy", "PFE": "Pfizer Inc.",
    "C": "Citigroup Inc.", "AXP": "American Express", "SCHW": "Charles Schwab",
    "DE": "Deere & Co.", "BA": "Boeing Co.", "LMT": "Lockheed Martin",
    "SBUX": "Starbucks Corp.", "NKE": "Nike Inc.", "UPS": "United Parcel Service",
    "INTC": "Intel Corp.", "MU": "Micron Technology", "AMAT": "Applied Materials",
    "LRCX": "Lam Research", "KLAC": "KLA Corp.", "PANW": "Palo Alto Networks",
    "CRWD": "CrowdStrike Holdings", "PLTR": "Palantir Technologies", "UBER": "Uber Technologies",
    "SHOP": "Shopify Inc.", "PYPL": "PayPal Holdings", "SQ": "Block Inc.",
    "COIN": "Coinbase Global", "MSTR": "Strategy Inc.", "GILD": "Gilead Sciences",
    "BMY": "Bristol-Myers Squibb", "COP": "ConocoPhillips", "SLB": "Schlumberger",
    "F": "Ford Motor Co.", "GM": "General Motors", "TGT": "Target Corp.",
}


def get_sp500_universe() -> dict[str, str]:
    """Fetch full S&P 500 constituents + major ETFs (normalized for yfinance, e.g. BRK.B -> BRK-B)."""
    universe = dict(MAJOR_ETFS)
    try:
        resp = requests.get(SP500_CSV_URL, timeout=15)
        resp.raise_for_status()
        df = pd.read_csv(io.StringIO(resp.text))
        for _, row in df.iterrows():
            raw_sym = str(row.get("Symbol", "")).strip().upper()
            name = str(row.get("Security", raw_sym)).strip()
            if raw_sym:
                sym = raw_sym.replace(".", "-")
                universe[sym] = name
    except Exception:
        universe.update(TOP_LARGE_CAP)
    return dict(sorted(universe.items(), key=lambda kv: kv[0]))


def _fetch_stooq_single(symbol: str) -> pd.DataFrame | None:
    """Free keyless Stooq daily CSV fallback (no Yahoo rate limits)."""
    stooq_sym = f"{symbol.lower().replace('-', '.')}.us"
    url = f"https://stooq.com/q/d/l/?s={urllib.parse.quote(stooq_sym)}&i=d"
    try:
        resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=15)
        if resp.status_code != 200 or "No data" in resp.text or len(resp.text) < 60:
            return None
        df = pd.read_csv(io.StringIO(resp.text))
        if "Date" not in df.columns or "Close" not in df.columns:
            return None
        out = pd.DataFrame(
            {
                "date": pd.to_datetime(df["Date"], errors="coerce").dt.normalize(),
                "price": pd.to_numeric(df["Close"], errors="coerce"),
            }
        )
        out = out.dropna().drop_duplicates(subset=["date"], keep="last").sort_values("date")
        out = out[(out["price"] > 0) & (out["date"] >= STOCK_START_TS)].set_index("date")
        return out if not out.empty else None
    except Exception:
        return None


def _fetch_yahoo_v8_single(symbol: str) -> pd.DataFrame | None:
    """Direct Yahoo Finance v8 chart JSON fallback (daily history from STOCK_START_DATE)."""
    params = {
        "interval": "1d",
        "events": "history",
        "period1": int(pd.Timestamp(STOCK_START_DATE, tz="UTC").timestamp()),
        "period2": int(time.time()),
    }
    url = (
        f"https://query1.finance.yahoo.com/v8/finance/chart/{urllib.parse.quote(symbol)}"
        f"?{urllib.parse.urlencode(params)}"
    )
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        results = (payload.get("chart") or {}).get("result") or []
        if not results:
            return None
        r0 = results[0]
        ts = r0.get("timestamp") or []
        ind = r0.get("indicators") or {}
        adj = ind.get("adjclose") or []
        quote = (ind.get("quote") or [{}])[0]
        prices = adj[0].get("adjclose") if (adj and adj[0].get("adjclose")) else quote.get("close")
        if not ts or not prices:
            return None
        out = pd.DataFrame(
            {
                "date": pd.to_datetime(ts, unit="s", utc=True).tz_localize(None).normalize(),
                "price": pd.to_numeric(prices, errors="coerce"),
            }
        )
        out = out.dropna().drop_duplicates(subset=["date"], keep="last").sort_values("date")
        out = out[(out["price"] > 0) & (out["date"] >= STOCK_START_TS)].set_index("date")
        return out if not out.empty else None
    except Exception:
        return None


def _download_yfinance_batch(tickers: list[str]) -> dict[str, pd.DataFrame]:
    """Download daily adjusted-close history (from STOCK_START_DATE) for a batch of tickers via yfinance."""
    out: dict[str, pd.DataFrame] = {}
    try:
        data = yf.download(
            tickers=tickers,
            start=STOCK_START_DATE,
            interval="1d",
            auto_adjust=True,
            group_by="ticker",
            threads=True,
            progress=False,
        )
        if data is None or data.empty:
            return out

        if len(tickers) == 1:
            sym = tickers[0]
            if "Close" in data.columns:
                s = data["Close"].dropna()
                if isinstance(s, pd.DataFrame):
                    s = s.iloc[:, 0]
                df = pd.DataFrame({"price": pd.to_numeric(s, errors="coerce")})
                df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
                df = df.dropna()
                df = df[(df["price"] > 0) & (df.index >= STOCK_START_TS)].sort_index()
                if not df.empty:
                    out[sym] = df
        else:
            lvl0 = set(data.columns.get_level_values(0))
            for sym in tickers:
                if sym not in lvl0:
                    continue
                sub = data[sym]
                if "Close" not in sub.columns:
                    continue
                s = pd.to_numeric(sub["Close"], errors="coerce").dropna()
                if s.empty:
                    continue
                df = pd.DataFrame({"price": s.values}, index=pd.to_datetime(s.index).tz_localize(None).normalize())
                df = df[(df["price"] > 0) & (df.index >= STOCK_START_TS)]
                df = df[~df.index.duplicated(keep="last")].sort_index()
                if not df.empty:
                    out[sym] = df
    except Exception:
        pass
    return out


def fetch_all_stock_prices(
    tickers: list[str],
    batch_size: int = 45,
    progress_cb: Callable[[int, int, str], None] | None = None,
) -> tuple[dict[str, pd.DataFrame], dict[str, int]]:
    """Fetch daily stock histories (>= 1998-01-01) using yfinance batches + Stooq & Yahoo v8 fallbacks.

    Returns ``(prices_map, source_counts)`` where ``source_counts`` tracks how many
    tickers were fulfilled by each API provider.
    """
    all_prices: dict[str, pd.DataFrame] = {}
    source_counts = {"yfinance": 0, "stooq": 0, "yahoo_v8": 0}
    batches = [tickers[i : i + batch_size] for i in range(0, len(tickers), batch_size)]
    total_steps = len(batches) + 1

    # Pass 1: Fast bulk yfinance downloads
    for idx, batch in enumerate(batches, start=1):
        batch_res = _download_yfinance_batch(batch)
        all_prices.update(batch_res)
        source_counts["yfinance"] += len(batch_res)
        if progress_cb:
            progress_cb(idx, total_steps, f"yfinance batch {idx}/{len(batches)} ({len(all_prices)} loaded)")

    # Pass 2: Multi-API fallback (Stooq -> Yahoo v8) for any missing/rate-limited tickers
    missing = [t for t in tickers if t not in all_prices]
    if missing:
        def _fallback_one(sym: str) -> tuple[str, pd.DataFrame | None, str]:
            df_stq = _fetch_stooq_single(sym)
            if df_stq is not None and len(df_stq) >= 370:
                return sym, df_stq, "stooq"
            df_yv8 = _fetch_yahoo_v8_single(sym)
            if df_yv8 is not None:
                return sym, df_yv8, "yahoo_v8"
            return sym, df_stq, "stooq" if df_stq is not None else ""

        with ThreadPoolExecutor(max_workers=4) as pool:
            for fut in as_completed([pool.submit(_fallback_one, m) for m in missing]):
                sym, df_fb, src = fut.result()
                if df_fb is not None and not df_fb.empty:
                    all_prices[sym] = df_fb
                    if src in source_counts:
                        source_counts[src] += 1

    if progress_cb:
        progress_cb(total_steps, total_steps, f"Completed ({len(all_prices)}/{len(tickers)} stocks loaded)")

    return all_prices, source_counts
