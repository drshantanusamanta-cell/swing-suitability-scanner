"""
Data layer: yfinance for NSE prices, indices, VIX and results/ex-dividend dates.
Kept separate from the engine so the source can be swapped (e.g. Dhan API) later.
"""
from __future__ import annotations

import os
import re
from datetime import date, datetime
from typing import Optional

import pandas as pd
import yfinance as yf

NIFTY = "^NSEI"
VIX = "^INDIAVIX"

# NSE sector indices on Yahoo Finance
SECTOR_INDEX = {
    "NIFTY BANK": "^NSEBANK", "NIFTY IT": "^CNXIT", "NIFTY METAL": "^CNXMETAL",
    "NIFTY AUTO": "^CNXAUTO", "NIFTY PHARMA": "^CNXPHARMA", "NIFTY FMCG": "^CNXFMCG",
    "NIFTY ENERGY": "^CNXENERGY", "NIFTY REALTY": "^CNXREALTY", "NIFTY INFRA": "^CNXINFRA",
    "NIFTY PSU BANK": "^CNXPSUBANK", "NIFTY FIN SERVICE": "NIFTY_FIN_SERVICE.NS",
    "NIFTY CONSUMPTION": "^CNXCONSUM",
}
# NSE 'Industry' (as in the official NIFTY 500 list) → nearest sector index available on Yahoo.
# Industries without a live Yahoo index (Chemicals, Services, Textiles, Media, Diversified) use NIFTY only.
INDUSTRY_TO_INDEX = {
    "Financial Services": "NIFTY FIN SERVICE", "Capital Goods": "NIFTY INFRA", "Healthcare": "NIFTY PHARMA",
    "Automobile and Auto Components": "NIFTY AUTO", "Fast Moving Consumer Goods": "NIFTY FMCG",
    "Information Technology": "NIFTY IT", "Consumer Services": "NIFTY CONSUMPTION",
    "Metals & Mining": "NIFTY METAL", "Power": "NIFTY ENERGY", "Oil Gas & Consumable Fuels": "NIFTY ENERGY",
    "Consumer Durables": "NIFTY CONSUMPTION", "Realty": "NIFTY REALTY", "Construction": "NIFTY INFRA",
    "Construction Materials": "NIFTY INFRA", "Telecommunication": "NIFTY INFRA",
}
NIFTY500_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "nifty500_constituents.csv")
# yfinance 'sector' → nearest NSE sector index (used only when auto-detect is on)
YF_SECTOR_MAP = {
    "Basic Materials": "NIFTY METAL", "Technology": "NIFTY IT", "Financial Services": "NIFTY FIN SERVICE",
    "Consumer Cyclical": "NIFTY AUTO", "Healthcare": "NIFTY PHARMA", "Consumer Defensive": "NIFTY FMCG",
    "Energy": "NIFTY ENERGY", "Utilities": "NIFTY ENERGY", "Real Estate": "NIFTY REALTY",
    "Industrials": "NIFTY INFRA", "Communication Services": "NIFTY INFRA",
}


def clean_symbol(s: str) -> str:
    """'NSE:SARDAEN' / 'sardaen.ns' / ' SARDAEN ' → 'SARDAEN'."""
    s = str(s).strip().upper()
    s = re.sub(r"^(NSE|BSE)[:_]", "", s)
    s = re.sub(r"\.(NS|BO)$", "", s)
    return s.strip()


def parse_watchlist(text: str) -> list[str]:
    """Accepts comma / newline / space separated symbols, TradingView exports (###SECTION lines skipped)."""
    out = []
    for tok in re.split(r"[,\n;\t ]+", text or ""):
        if not tok or tok.startswith("###"):
            continue
        sym = clean_symbol(tok)
        if sym and re.fullmatch(r"[A-Z0-9&\-]+", sym) and sym not in out:
            out.append(sym)
    return out


def _normalise(df: pd.DataFrame) -> pd.DataFrame:
    df = df.rename(columns=str.lower)
    if "close" not in df:
        return pd.DataFrame()
    df = df[[c for c in ["open", "high", "low", "close", "volume"] if c in df]].dropna(subset=["close"])
    df.index = pd.to_datetime(df.index).tz_localize(None)
    return df


def download_prices(symbols: list[str], period: str = "3y", chunk: int = 40) -> dict[str, pd.DataFrame]:
    """Batch download daily OHLCV for NSE symbols. Returns {symbol: df}."""
    out: dict[str, pd.DataFrame] = {}
    for i in range(0, len(symbols), chunk):
        batch = symbols[i:i + chunk]
        tickers = [f"{s}.NS" for s in batch]
        raw = yf.download(tickers, period=period, interval="1d", group_by="ticker",
                          auto_adjust=False, threads=True, progress=False)
        if raw is None or raw.empty:
            continue
        for s, t in zip(batch, tickers):
            try:
                sub = raw[t] if isinstance(raw.columns, pd.MultiIndex) else raw
                df = _normalise(sub)
                if not df.empty:
                    out[s] = df
            except KeyError:
                pass
    return out


def download_index(ticker: str, period: str = "3y") -> pd.Series:
    raw = yf.download(ticker, period=period, interval="1d", auto_adjust=False, progress=False)
    if raw is None or raw.empty:
        return pd.Series(dtype=float)
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    df = _normalise(raw)
    return df["close"] if "close" in df else pd.Series(dtype=float)


def _to_date(x) -> Optional[date]:
    if x is None:
        return None
    if isinstance(x, (list, tuple)):
        x = x[0] if x else None
    try:
        return pd.Timestamp(x).date() if x is not None and not pd.isna(x) else None
    except Exception:
        return None


def get_events(symbol: str) -> tuple[Optional[date], Optional[date]]:
    """(next results date, next ex-dividend date) from Yahoo's calendar; None if unavailable."""
    try:
        cal = yf.Ticker(f"{symbol}.NS").calendar
        if isinstance(cal, dict):
            res = _to_date(cal.get("Earnings Date"))
            exd = _to_date(cal.get("Ex-Dividend Date"))
        elif isinstance(cal, pd.DataFrame) and not cal.empty:
            res = _to_date(cal.loc["Earnings Date"].iloc[0]) if "Earnings Date" in cal.index else None
            exd = None
        else:
            res = exd = None
        today = date.today()
        res = res if res and res >= today else None   # ignore stale past dates
        exd = exd if exd and exd >= today else None
        return res, exd
    except Exception:
        return None, None


def get_yf_sector(symbol: str) -> str:
    try:
        sec = yf.Ticker(f"{symbol}.NS").info.get("sector", "")
        return YF_SECTOR_MAP.get(sec, "")
    except Exception:
        return ""


def load_constituents(path: str = NIFTY500_FILE) -> tuple[list[str], dict]:
    """
    Read an NSE index constituents file (Company Name, Industry, Symbol, Series, ISIN Code).
    Returns (symbols, extras) where extras[symbol] = {"sector": index name, "industry": ..., "name": ...}.
    """
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    if "Series" in df.columns:
        # keep equities (EQ, BE trade-for-trade); drop REITs / InvITs (RR, IV)
        df = df[~df["Series"].astype(str).str.strip().str.upper().isin(["RR", "IV"])]
    syms, extras = [], {}
    for _, r in df.iterrows():
        sym = clean_symbol(r["Symbol"])
        if not sym or sym in extras:
            continue
        ind = str(r.get("Industry", "")).strip()
        syms.append(sym)
        extras[sym] = {"sector": INDUSTRY_TO_INDEX.get(ind, ""), "industry": ind,
                       "name": str(r.get("Company Name", "")).strip()}
    return syms, extras
