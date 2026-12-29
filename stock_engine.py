"""
Multi-API Stock History Engine (yfinance primary + Stooq & Yahoo v8 fallbacks)
==============================================================================
Fetches daily adjusted-close history (from 1978-01-01 onward) for US stocks & ETFs
using batched `yfinance` downloads, with automatic fallback to Stooq's free
public CSV endpoint and Yahoo Finance v8 chart JSON to avoid rate limits.
"""

from __future__ import annotations

import io
import json
import re
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Callable

import pandas as pd
import requests
import yfinance as yf

STOCK_START_DATE = "1942-01-01"
STOCK_START_TS = pd.Timestamp(STOCK_START_DATE)

SP500_CSV_URL = "https://raw.githubusercontent.com/datasets/s-and-p-500-companies/main/data/constituents.csv"
NASDAQ_TRADED_URL = "https://www.nasdaqtrader.com/dynamic/SymDir/nasdaqtraded.txt"
SEC_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SEC_HEADERS = {"User-Agent": "ForsyteResearch contact@forsyte.io"}

SEC_MF_URL = "https://www.sec.gov/files/company_tickers_mf.json"

FLAGSHIP_MUTUAL_FUNDS: dict[str, str] = {
    # Vanguard
    "VFINX": "Vanguard 500 Index Fund Investor",
    "VFIAX": "Vanguard 500 Index Fund Admiral",
    "VTSAX": "Vanguard Total Stock Market Index Admiral",
    "VTSMX": "Vanguard Total Stock Market Index Investor",
    "VWELX": "Vanguard Wellington Fund Investor",
    "VWINX": "Vanguard Wellesley Income Fund Investor",
    "VGHCX": "Vanguard Health Care Fund Investor",
    "VBMFX": "Vanguard Total Bond Market Index Investor",
    "VBTLX": "Vanguard Total Bond Market Index Admiral",
    "VWUSX": "Vanguard U.S. Growth Fund Investor",
    "VWIGX": "Vanguard International Growth Fund Investor",
    "VWNDX": "Vanguard Windsor Fund Investor",
    "VEXPX": "Vanguard Explorer Fund Investor",
    "VSEQX": "Vanguard Strategic Equity Fund",
    "VGSTX": "Vanguard STAR Fund",
    "VIMAX": "Vanguard Mid-Cap Index Fund Admiral",
    "VSMAX": "Vanguard Small-Cap Index Fund Admiral",
    "VTIAX": "Vanguard Total International Stock Index Admiral",
    "VIGAX": "Vanguard Growth Index Fund Admiral",
    "VVIAX": "Vanguard Value Index Fund Admiral",
    # Fidelity
    "FMAGX": "Fidelity Magellan Fund",
    "FCNTX": "Fidelity Contrafund",
    "FXAIX": "Fidelity 500 Index Fund",
    "FSKAX": "Fidelity Total Market Index Fund",
    "FBGRX": "Fidelity Blue Chip Growth Fund",
    "FDGRX": "Fidelity Growth Company Fund",
    "FSELX": "Fidelity Select Semiconductors Portfolio",
    "FSPTX": "Fidelity Select Technology Portfolio",
    "FBALX": "Fidelity Balanced Fund",
    "FPURX": "Fidelity Puritan Fund",
    "FLPSX": "Fidelity Low-Priced Stock Fund",
    "FEQIX": "Fidelity Equity-Income Fund",
    "FFIDX": "Fidelity Fund",
    "FDGFX": "Fidelity Dividend Growth Fund",
    "FTRNX": "Fidelity Trend Fund",
    "FSCSX": "Fidelity Select Software & IT Services",
    # T. Rowe Price
    "PRGFX": "T. Rowe Price Growth Stock Fund",
    "PRNHX": "T. Rowe Price New Horizons Fund",
    "PRWCX": "T. Rowe Price Capital Appreciation Fund",
    "PRHSX": "T. Rowe Price Health Sciences Fund",
    "TRBCX": "T. Rowe Price Blue Chip Growth Fund",
    "PRFDX": "T. Rowe Price Equity Income Fund",
    "PRIDX": "T. Rowe Price International Discovery Fund",
    "PRDMX": "T. Rowe Price Diversified Mid-Cap Growth Fund",
    "PRBLX": "Parnassus Core Equity Fund Investor",
    # American Funds
    "AGTHX": "American Funds Growth Fund of America A",
    "AWSHX": "American Funds Washington Mutual Investors A",
    "AIVSX": "American Funds Investment Co of America A",
    "AMCPX": "American Funds AMCAP Fund A",
    "ANWPX": "American Funds New Perspective Fund A",
    "ABALX": "American Funds American Balanced Fund A",
    "CAIBX": "American Funds Capital Income Builder A",
    "CWGIX": "American Funds Capital World Growth & Income A",
    "AEPGX": "American Funds EuroPacific Growth Fund A",
    "AMRMX": "American Funds American Mutual Fund A",
    "SMCZX": "American Funds SMALLCAP World Fund A",
    # Dodge & Cox
    "DODGX": "Dodge & Cox Stock Fund",
    "DODFX": "Dodge & Cox International Stock Fund",
    "DODBX": "Dodge & Cox Balanced Fund",
    "DODIX": "Dodge & Cox Income Fund",
    # Schwab
    "SWPPX": "Schwab S&P 500 Index Fund",
    "SWTSX": "Schwab Total Stock Market Index Fund",
    "SWISX": "Schwab International Index Fund",
    # PIMCO
    "PTTRX": "PIMCO Total Return Fund Institutional",
    "PIMIX": "PIMCO Income Fund Institutional",
    # Oakmark
    "OAKMX": "Oakmark Fund Investor",
    "OAKLX": "Oakmark Select Fund Investor",
    "OAKBX": "Oakmark Equity and Income Fund Investor",
}

_MF_TICKER_RE = re.compile(r"^[A-Z]{4}X$")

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


def get_ranked_us_equities() -> list[tuple[str, str]]:
    """Return active US common stocks ordered by SEC market-cap rank, plus remaining active US stocks."""
    active_us: dict[str, str] = {}
    try:
        r_nasdaq = requests.get(NASDAQ_TRADED_URL, timeout=20)
        r_nasdaq.raise_for_status()
        df = pd.read_csv(io.StringIO(r_nasdaq.text), sep="|")
        df = df[(df["Test Issue"] == "N") & (df["ETF"] == "N") & df["Symbol"].notna()]
        clean = df[
            ~df["Symbol"].astype(str).str.contains(r"[\$\.\^]", regex=True)
            & ~df["Security Name"].astype(str).str.contains(
                "Warrant|Right|Unit|Preferred|Note|Debenture|Trust", case=False, na=False
            )
        ]
        for _, row in clean.iterrows():
            sym = str(row["Symbol"]).strip().upper()
            sec_name = str(row["Security Name"]).strip()
            if sym:
                active_us[sym] = sec_name or sym
    except Exception:
        active_us = {k: v for k, v in TOP_LARGE_CAP.items() if k not in MAJOR_ETFS}

    ranked: list[tuple[str, str]] = []
    seen: set[str] = set()

    try:
        r_sec = requests.get(SEC_TICKERS_URL, headers=SEC_HEADERS, timeout=20)
        r_sec.raise_for_status()
        sec_data = r_sec.json()
        for _, entry in sorted(sec_data.items(), key=lambda kv: int(kv[0])):
            sym = str(entry.get("ticker", "")).strip().upper()
            if not sym or sym in seen or sym not in active_us:
                continue
            title = str(entry.get("title") or active_us[sym]).strip()
            ranked.append((sym, active_us[sym] or title))
            seen.add(sym)
    except Exception:
        pass

    for sym, sec_name in active_us.items():
        if sym not in seen:
            ranked.append((sym, sec_name))
            seen.add(sym)

    return ranked


def get_russell_2000_universe() -> dict[str, str]:
    """Return small-cap US stocks (SEC market-cap ranks 1000..3000)."""
    return dict(get_ranked_us_equities()[1000:3000])


def get_russell_3000_universe() -> dict[str, str]:
    """Return top 3,000 US stocks by SEC market-cap rank."""
    return dict(get_ranked_us_equities()[0:3000])


def get_wilshire_5000_universe() -> dict[str, str]:
    """Return up to 5,000 Total US Market common stocks."""
    return dict(get_ranked_us_equities()[0:5000])


def get_all_us_stocks_universe() -> dict[str, str]:
    """Return all available US equities & major ETFs (no 5,000 cap)."""
    universe: dict[str, str] = dict(MAJOR_ETFS)
    universe.update(get_sp500_universe())
    for sym, name in get_ranked_us_equities():
        universe.setdefault(sym, name)
    return universe


def _fetch_stooq_single(symbol: str, start_date: str | None = None) -> pd.DataFrame | None:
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
        start_ts = pd.Timestamp(start_date) if start_date else STOCK_START_TS
        out = out[(out["price"] > 0) & (out["date"] >= start_ts)].set_index("date")
        return out if not out.empty else None
    except Exception:
        return None


def _fetch_yahoo_v8_single(symbol: str, start_date: str | None = None) -> pd.DataFrame | None:
    """Direct Yahoo Finance v8 chart JSON fallback (daily history >= start_date or 1942-01-01)."""
    eff_start = start_date or STOCK_START_DATE
    start_ts = pd.Timestamp(eff_start)
    params = {
        "interval": "1d",
        "events": "history",
        "period1": int(pd.Timestamp(eff_start, tz="UTC").timestamp()),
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
        out = out[(out["price"] > 0) & (out["date"] >= start_ts)].set_index("date")
        return out if not out.empty else None
    except Exception:
        return None


def _download_yfinance_batch(
    tickers: list[str],
    start_date: str | None = None,
) -> dict[str, pd.DataFrame]:
    """Download daily adjusted-close history (>= start_date or 1942-01-01) for a batch of tickers via yfinance."""
    out: dict[str, pd.DataFrame] = {}
    eff_start = start_date or STOCK_START_DATE
    start_ts = pd.Timestamp(eff_start)
    try:
        data = yf.download(
            tickers=tickers,
            start=eff_start,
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
                df = df[(df["price"] > 0) & (df.index >= start_ts)].sort_index()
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
                df = df[(df["price"] > 0) & (df.index >= start_ts)]
                df = df[~df.index.duplicated(keep="last")].sort_index()
                if not df.empty:
                    out[sym] = df
    except Exception:
        pass
    return out


def fetch_all_stock_prices(
    tickers: list[str],
    batch_size: int | None = None,
    progress_cb: Callable[[int, int, str], None] | None = None,
    start_date: str | None = None,
    allow_fallback: bool = True,
) -> tuple[dict[str, pd.DataFrame], dict[str, int]]:
    """Fetch daily stock histories (>= 1978-01-01) using yfinance batches + Stooq/Yahoo v8 fallbacks.

    Auto-sizes batches (100 for >600 tickers, 50 otherwise) and bounds fallback requests
    to avoid stalling large 2,000-5,000 stock scans on delisted micro-caps.
    """
    t0 = time.monotonic()
    all_prices: dict[str, pd.DataFrame] = {}
    source_counts = {"yfinance": 0, "stooq": 0, "yahoo_v8": 0}
    if not tickers:
        return all_prices, source_counts

    eff_batch = batch_size if batch_size is not None else (100 if len(tickers) > 600 else 50)
    batches = [tickers[i : i + eff_batch] for i in range(0, len(tickers), eff_batch)]
    total_steps = len(batches) + 1

    # Pass 1: Fast bulk yfinance downloads
    for idx, batch in enumerate(batches, start=1):
        batch_res = _download_yfinance_batch(batch, start_date=start_date)
        all_prices.update(batch_res)
        source_counts["yfinance"] += len(batch_res)
        if progress_cb:
            elapsed = time.monotonic() - t0
            eta = (elapsed / idx) * (len(batches) - idx)
            progress_cb(
                idx,
                total_steps,
                f"yfinance batch {idx}/{len(batches)} ({len(all_prices)}/{len(tickers)} loaded, {elapsed:.0f}s elapsed, ~{eta:.0f}s ETA)",
            )

    # Pass 2: Multi-API fallback (Stooq -> Yahoo v8) only for smaller universes or heavy throttling
    missing = [t for t in tickers if t not in all_prices]
    if allow_fallback and missing and (len(tickers) <= 600 or len(all_prices) < 0.6 * len(tickers)):
        fallback_targets = missing[:150]
        if progress_cb:
            elapsed = time.monotonic() - t0
            progress_cb(
                len(batches),
                total_steps,
                f"Fallback APIs for {len(fallback_targets)} missing tickers ({elapsed:.0f}s elapsed)...",
            )

        def _fallback_one(sym: str) -> tuple[str, pd.DataFrame | None, str]:
            df_stq = _fetch_stooq_single(sym, start_date=start_date)
            if df_stq is not None and (start_date is not None or len(df_stq) >= 370):
                return sym, df_stq, "stooq"
            df_yv8 = _fetch_yahoo_v8_single(sym, start_date=start_date)
            if df_yv8 is not None:
                return sym, df_yv8, "yahoo_v8"
            return sym, df_stq, "stooq" if df_stq is not None else ""

        with ThreadPoolExecutor(max_workers=4) as pool:
            for fut in as_completed([pool.submit(_fallback_one, m) for m in fallback_targets]):
                sym, df_fb, src = fut.result()
                if df_fb is not None and not df_fb.empty:
                    all_prices[sym] = df_fb
                    if src in source_counts:
                        source_counts[src] += 1

    if progress_cb:
        elapsed = time.monotonic() - t0
        progress_cb(total_steps, total_steps, f"Completed ({len(all_prices)}/{len(tickers)} stocks loaded in {elapsed:.1f}s)")

    return all_prices, source_counts


def get_mutual_funds_universe(limit: int = 2000) -> dict[str, str]:
    """Return flagship US mutual funds plus deduplicated SEC mutual fund tickers (1 per seriesId)."""
    universe: dict[str, str] = dict(FLAGSHIP_MUTUAL_FUNDS)
    if limit <= len(universe):
        return dict(list(universe.items())[:limit])

    try:
        resp = requests.get(SEC_MF_URL, headers=SEC_HEADERS, timeout=20)
        resp.raise_for_status()
        payload = resp.json()
        fields = payload.get("fields") or []
        rows = payload.get("data") or []
        idx_series = fields.index("seriesId") if "seriesId" in fields else 1
        idx_sym = fields.index("symbol") if "symbol" in fields else 3

        seen_series: set[str] = {
            str(row[idx_series] or "").strip()
            for row in rows
            if len(row) > max(idx_series, idx_sym)
            and str(row[idx_sym] or "").strip().upper() in universe
            and row[idx_series]
        }

        for row in rows:
            if len(universe) >= limit:
                break
            if len(row) <= max(idx_series, idx_sym):
                continue
            series_id = str(row[idx_series] or "").strip()
            sym = str(row[idx_sym] or "").strip().upper()
            if not sym or not _MF_TICKER_RE.match(sym) or sym in universe:
                continue
            if series_id:
                if series_id in seen_series:
                    continue
                seen_series.add(series_id)
            universe[sym] = f"{sym} (Mutual Fund)"
    except Exception:
        pass

    return universe


def fetch_all_mutual_fund_prices(
    tickers: list[str],
    batch_size: int | None = None,
    progress_cb: Callable[[int, int, str], None] | None = None,
    start_date: str | None = None,
    allow_fallback: bool = False,
) -> tuple[dict[str, pd.DataFrame], dict[str, int]]:
    """Fetch daily mutual fund histories (>= start_date or 1942-01-01) via fetch_all_stock_prices."""
    return fetch_all_stock_prices(
        tickers,
        batch_size=batch_size,
        progress_cb=progress_cb,
        start_date=start_date,
        allow_fallback=allow_fallback,
    )
