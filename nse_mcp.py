"""
NSE MCP connections — used ONLY for single-company scans (Single stock tab and single-stock backtest),
never for the watchlist / NIFTY 500 scan or the weekly backtest job (same rule as the Forward Matrix app).

Two public NSE MCP servers (no login needed):
  nse-bhavcopy  https://mcp.nseindia.in/bhavcopy/cm/mcp   end-of-day OHLCV (~2 years), index history, corporate actions
  cm-market     https://mcp.nseindia.in/cmmkt/mcp         live quotes during market hours (09:15–15:30 IST)

What they do here:
  • fill gaps: if Yahoo has no data for a symbol, use NSE bhavcopy history (split/bonus-adjusted with NSE's factors);
    if Yahoo lags (common: one session), append the newer NSE sessions;
  • the same for NIFTY 50 and India VIX;
  • upcoming corporate actions (dividend / bonus / split ex-dates) for the event-risk check;
  • live price during market hours, shown against the entry, trigger and stop levels.
© Dr Shantanu Samanta · Research, not investment advice.
"""
from __future__ import annotations

import datetime as dt
import json
import time
from typing import Optional

import pandas as pd
import requests

BHAVCOPY = "https://mcp.nseindia.in/bhavcopy/cm/mcp"
CMMKT = "https://mcp.nseindia.in/cmmkt/mcp"
TIMEOUT = 20
_HEAD = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}


class _Client:
    """Minimal MCP (streamable HTTP, JSON-RPC) client: initialize once, then tools/call."""

    def __init__(self, url: str):
        self.url, self.h, self.n = url, dict(_HEAD), 1
        r = self._post({"jsonrpc": "2.0", "id": 1, "method": "initialize",
                        "params": {"protocolVersion": "2025-03-26", "capabilities": {},
                                   "clientInfo": {"name": "swing-suitability-scanner", "version": "1"}}})
        sid = r.headers.get("mcp-session-id")
        if sid:
            self.h["mcp-session-id"] = sid
        self._post({"jsonrpc": "2.0", "method": "notifications/initialized"})

    def _post(self, body):
        r = requests.post(self.url, headers=self.h, json=body, timeout=TIMEOUT)
        r.raise_for_status()
        return r

    def call(self, tool: str, args: dict) -> dict:
        self.n += 1
        r = self._post({"jsonrpc": "2.0", "id": self.n, "method": "tools/call",
                        "params": {"name": tool, "arguments": args}})
        if "event-stream" in r.headers.get("content-type", ""):
            msg = next(json.loads(x[5:]) for x in r.text.splitlines() if x.startswith("data:"))
        else:
            msg = r.json()
        res = msg.get("result") or {}
        if res.get("isError") or "error" in msg:
            raise RuntimeError(f"{tool}: {str(msg)[:150]}")
        data = json.loads(res["content"][0]["text"])
        if isinstance(data, dict) and data.get("error"):
            raise RuntimeError(f"{tool}: {data['error']}")
        return data


def _frame(rows: list[dict]) -> Optional[pd.DataFrame]:
    if not rows:
        return None
    d = pd.DataFrame(rows)
    d["date"] = pd.to_datetime(d["date"])
    d = d.drop_duplicates("date").set_index("date").sort_index()
    cols = [c for c in ("open", "high", "low", "close", "volume") if c in d]
    d = d[cols].apply(pd.to_numeric, errors="coerce")
    d = d[d["close"] > 0]
    return d if len(d) else None


def _actions(c: _Client, symbol: str, start: str, end: str) -> Optional[list]:
    for i in range(3):                       # NSE's corporate-action feed fails now and then
        try:
            return c.call("get_corporate_actions", {"symbol": symbol, "fromDate": start, "toDate": end}).get("actions", [])
        except Exception:
            time.sleep(1.5 * (i + 1))
    return None


def _adjust(df: pd.DataFrame, actions: list) -> pd.DataFrame:
    """Apply NSE adjustment factors (e.g. 1:1 bonus → 0.5) to bars before each ex-date."""
    df = df.copy()
    for a in actions:
        f = a.get("adjustmentFactor")
        if f and f > 0 and abs(f - 1) > 1e-9 and a.get("exDate"):
            before = df.index < pd.Timestamp(a["exDate"])
            for col in ("open", "high", "low", "close"):
                df.loc[before, col] *= f
            df.loc[before, "volume"] /= f
    return df


def stock_daily(symbol: str, months: int = 24) -> tuple[Optional[pd.DataFrame], bool]:
    """(split/bonus-adjusted daily OHLCV, EQ/BE series, newest last; adjusted_ok)."""
    c = _Client(BHAVCOPY)
    rows, end = [], "today"
    for _ in range((months + 2) // 3):
        d = c.call("get_stock_history", {"symbol": symbol, "months": 3, "endDate": end})
        rows += [r for r in d.get("data", []) if r.get("series", "EQ") in ("EQ", "BE")]
        end = d.get("next_end_date")
        if not end or not d.get("data"):
            break
    df = _frame(rows)
    if df is None:
        return None, True
    acts = _actions(c, symbol, df.index[0].strftime("%Y-%m-%d"), dt.date.today().isoformat())
    if acts is None:                         # can't adjust: keep only bars after the last >30% one-day jump
        jumps = df.index[df["close"].pct_change().abs() > 0.30]
        return (df[df.index >= jumps[-1]] if len(jumps) else df), False
    return _adjust(df, acts), True


def index_daily(name: str, months: int = 1) -> Optional[pd.Series]:
    c = _Client(BHAVCOPY)
    rows, end, left = [], "today", months
    while left > 0:
        m = min(12, left)
        d = c.call("get_index_history", {"indexName": name, "months": m, "endDate": end})
        rows += d.get("data", [])
        end, left = d.get("next_end_date"), left - m
        if not end or not d.get("data"):
            break
    f = _frame(rows)
    return f["close"] if f is not None else None


def recent_bars(symbol: str) -> Optional[pd.DataFrame]:
    """Last ~1 month of NSE bars (to append sessions Yahoo has not published yet)."""
    d = _Client(BHAVCOPY).call("get_stock_history", {"symbol": symbol, "months": 1, "endDate": "today"})
    return _frame([r for r in d.get("data", []) if r.get("series", "EQ") in ("EQ", "BE")])


def upcoming_actions(symbol: str, days: int = 95) -> list[dict]:
    """Corporate actions with an ex-date from today to today + days."""
    today = dt.date.today()
    acts = _actions(_Client(BHAVCOPY), symbol, today.isoformat(), (today + dt.timedelta(days=days)).isoformat())
    return [a for a in (acts or []) if a.get("exDate") and a["exDate"] >= today.isoformat()]


def live_quote(symbol: str) -> Optional[dict]:
    """Live quote from cm-market: {'ltp', 'change', 'pct', 'time'}; None if unavailable."""
    try:
        q = _Client(CMMKT).call("cm_get_stock_quote", {"symbol": symbol})
        s = q.get("stock", q) if isinstance(q, dict) else {}
        ltp = s.get("lastTradedPrice") or s.get("ltp") or s.get("lastPrice")
        if ltp and float(ltp) > 0:
            return dict(ltp=float(ltp), change=s.get("change"), pct=s.get("perChange"),
                        time=s.get("latestTimestamp") or q.get("updatedAt", ""))
    except Exception:
        pass
    return None


def market_open(now: Optional[dt.datetime] = None) -> bool:
    now = now or dt.datetime.now(dt.timezone(dt.timedelta(hours=5, minutes=30)))
    return now.weekday() < 5 and dt.time(9, 15) <= now.time() <= dt.time(15, 30)


# ----------------------------------------------------------------------------
# Gap-filling helpers used by the app
# ----------------------------------------------------------------------------
def fill_stock(symbol: str, yf_df: Optional[pd.DataFrame], min_bars: int = 260) -> tuple[Optional[pd.DataFrame], list[str]]:
    """Return (best daily frame, notes). Yahoo first; NSE fills what is missing."""
    notes = []
    try:
        if yf_df is None or yf_df.empty or len(yf_df) < min_bars:
            nse, ok = stock_daily(symbol, 24)
            if nse is not None and (yf_df is None or len(nse) > len(yf_df)):
                notes.append(f"Price history from NSE bhavcopy ({len(nse)} sessions"
                             + ("" if ok else "; split/bonus factors unavailable, older bars trimmed") + ")")
                return nse, notes
            return yf_df, notes
        rec = recent_bars(symbol)
        if rec is not None:
            newer = rec[rec.index > yf_df.index[-1]]
            if len(newer):
                hist_acts = _actions(_Client(BHAVCOPY), symbol, yf_df.index[-1].strftime("%Y-%m-%d"),
                                     dt.date.today().isoformat()) or []
                if any(abs((a.get("adjustmentFactor") or 1) - 1) > 1e-9 for a in hist_acts):
                    notes.append("NSE has newer sessions, but a split/bonus fell in between — not appended")
                else:
                    yf_df = pd.concat([yf_df, newer[yf_df.columns.intersection(newer.columns)]]).sort_index()
                    notes.append(f"Added {len(newer)} newer session(s) from NSE bhavcopy (to {newer.index[-1]:%d %b %Y})")
    except Exception as e:
        notes.append(f"NSE bhavcopy unavailable ({type(e).__name__})")
    return yf_df, notes


def fill_index(name: str, yf_s: Optional[pd.Series], months_if_missing: int = 13) -> tuple[Optional[pd.Series], list[str]]:
    """Same for NIFTY 50 / India VIX (NSE names 'Nifty 50', 'India VIX')."""
    notes = []
    try:
        if yf_s is None or len(yf_s) < 100:
            s = index_daily(name, months_if_missing)
            if s is not None:
                notes.append(f"{name} history from NSE bhavcopy")
                return s, notes
            return yf_s, notes
        s = index_daily(name, 1)
        if s is not None:
            newer = s[s.index > yf_s.index[-1]]
            if len(newer):
                yf_s = pd.concat([yf_s, newer]).sort_index()
                notes.append(f"{name}: added {len(newer)} newer session(s) from NSE")
    except Exception as e:
        notes.append(f"{name}: NSE bhavcopy unavailable ({type(e).__name__})")
    return yf_s, notes
