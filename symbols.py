"""
Symbol picker — same behaviour as the Forward Matrix / Fair Value apps:
an exact NSE symbol opens directly; anything else returns a short list of probable scrips.
"""
from __future__ import annotations

import difflib
import io

import pandas as pd
import requests

NSE_EQUITY_URL = "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv"
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)", "Accept": "text/csv,*/*"}


def load_master() -> pd.DataFrame:
    """NSE equity master (symbol, name). Falls back to an empty frame if NSE blocks the request."""
    try:
        r = requests.get(NSE_EQUITY_URL, headers=HEADERS, timeout=15)
        r.raise_for_status()
        df = pd.read_csv(io.StringIO(r.text))
        df.columns = [c.strip().upper() for c in df.columns]
        df = df.rename(columns={"NAME OF COMPANY": "NAME"})[["SYMBOL", "NAME"]]
        df["SYMBOL"] = df["SYMBOL"].str.strip().str.upper()
        df["NAME"] = df["NAME"].str.strip()
        return df
    except Exception:
        return pd.DataFrame(columns=["SYMBOL", "NAME"])


def _yahoo_search(query: str, limit: int = 8) -> list[tuple[str, str]]:
    """Fallback when the NSE master is unavailable."""
    try:
        import yfinance as yf
        quotes = yf.Search(query, max_results=20).quotes
        out = []
        for q in quotes:
            sym = q.get("symbol", "")
            if sym.endswith(".NS"):
                out.append((sym[:-3], q.get("longname") or q.get("shortname") or ""))
        return out[:limit]
    except Exception:
        return []


def resolve(query: str, master: pd.DataFrame, limit: int = 8) -> tuple[str | None, list[tuple[str, str]]]:
    """
    Returns (exact_symbol, candidates).
    exact_symbol is set when the query is an exact NSE symbol → open directly.
    Otherwise candidates = [(symbol, company name), ...] for the user to pick.
    """
    q = (query or "").strip().upper().replace("NSE:", "").replace(".NS", "")
    if not q:
        return None, []
    if master.empty:
        hits = _yahoo_search(q, limit)
        exact = next((s for s, _ in hits if s == q), None)
        return exact, ([] if exact else hits)

    syms = master["SYMBOL"]
    if (syms == q).any():
        return q, []

    names_u = master["NAME"].str.upper()
    cand = master[syms.str.startswith(q) | syms.str.contains(q, regex=False) | names_u.str.contains(q, regex=False)]
    out = list(zip(cand["SYMBOL"], cand["NAME"]))
    # rank: symbol prefix first, then name prefix, then the rest
    out.sort(key=lambda x: (not x[0].startswith(q), not x[1].upper().startswith(q), len(x[0])))
    if len(out) < limit:
        close = difflib.get_close_matches(q, syms.tolist(), n=limit, cutoff=0.6)
        for s in close:
            nm = master.loc[syms == s, "NAME"].iloc[0]
            if (s, nm) not in out:
                out.append((s, nm))
    return None, out[:limit]
