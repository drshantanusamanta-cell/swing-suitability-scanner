"""
Backtest module for the Swing Suitability Scanner.

Design rules (what makes it dependable):
  1. Point-in-time: on every evaluation date the SAME swing_engine.analyse() used by the live app
     is run on data sliced up to that date only — no future bar can influence a signal.
  2. Realistic fills: entries at the NEXT session's open; skipped if the open gaps too far above the
     entry zone; stops are daily-close based and exit at the NEXT open (so gap-downs cost what they cost).
  3. Costs: a round-trip cost (brokerage + STT + slippage) is deducted from every trade.
  4. Baselines: every result is compared with a naive "trend-only" trader (check 1 alone, same exits)
     and with NIFTY 50 buy-and-hold over the same window.
  5. Stability: results are split into an earlier and a recent period, and by year and market regime.

Known limits (reported in the app): the universe is today's NIFTY 500 (survivorship bias),
and results-date risk (check 9) is not modelled because historical results dates are patchy.

No Streamlit imports — usable from the app, a CLI job, or a FastAPI back-end.
© Dr Shantanu Samanta · Research, not investment advice.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Optional

import numpy as np
import pandas as pd

import swing_engine as se


@dataclass
class BTConfig:
    step: int = 5                 # evaluate every N sessions (5 = weekly)
    trigger_window: int = 15      # sessions a trigger setup stays valid
    cost_pct: float = 0.25        # round-trip cost, % of position
    max_chase_pct: float = 2.0    # skip entry if next open > entry-zone top by more than this %
    time_stop_days: int = 30      # review point ...
    time_stop_gain: float = 3.0   # ... exit if not up this % by then
    horizon: int = 63             # hard exit after ~3 months
    target1: float = 6.0          # half the position exits here (%)
    target2: float = 8.0          # other half here (%)
    max_risk_pct: float = 4.5     # stop never wider than this from the fill
    base_pass: float = 0.55
    base_caution: float = 0.40
    base_blocks: bool = True


# ----------------------------------------------------------------------------
# Trade simulation
# ----------------------------------------------------------------------------
def _simulate_exit(o, h, l, c, entry_idx: int, fill: float, stop: float, cfg: BTConfig) -> dict:
    """Simulate exits from entry_idx (the entry bar, filled at its open). Returns exit info."""
    n = len(c)
    t1, t2 = fill * (1 + cfg.target1 / 100), fill * (1 + cfg.target2 / 100)
    legs = []                         # (fraction, price, idx, reason)
    rem = [0.5, 0.5]                  # remaining halves for t1, t2
    last = min(entry_idx + cfg.horizon - 1, n - 1)
    mfe = mae = 0.0
    for k in range(entry_idx, last + 1):
        mfe = max(mfe, h[k] / fill - 1)
        mae = min(mae, l[k] / fill - 1)
        # limit targets fill intraday (at the open if the bar gaps above them)
        if rem[0] and h[k] >= t1:
            legs.append((rem[0], max(t1, o[k]), k, "target +6%")); rem[0] = 0
        if rem[1] and h[k] >= t2:
            legs.append((rem[1], max(t2, o[k]), k, "target +8%")); rem[1] = 0
        left = rem[0] + rem[1]
        if not left:
            break
        nxt = k + 1 if k + 1 < n else None
        px_next = o[nxt] if nxt is not None else c[k]
        idx_next = nxt if nxt is not None else k
        # daily-close stop -> exit next open
        if c[k] < stop:
            legs.append((left, px_next, idx_next, "stop")); rem = [0, 0]; break
        # time stop
        held = k - entry_idx + 1
        if held == cfg.time_stop_days and c[k] < fill * (1 + cfg.time_stop_gain / 100) and left == 1.0:
            legs.append((left, px_next, idx_next, "time stop")); rem = [0, 0]; break
        if k == last:
            if last == n - 1 and entry_idx + cfg.horizon - 1 > n - 1:
                legs.append((left, c[k], k, "open")); rem = [0, 0]
            else:
                legs.append((left, c[k], k, "horizon")); rem = [0, 0]
    gross = sum(f * (p / fill - 1) for f, p, _, _ in legs)
    exit_idx = max(i for _, _, i, _ in legs)
    reasons = [r for _, _, _, r in legs]
    reason = "open" if "open" in reasons else (reasons[-1] if len(set(reasons)) == 1 else " + ".join(dict.fromkeys(reasons)))
    avg_exit = sum(f * p for f, p, _, _ in legs)
    return dict(gross=gross, exit_idx=exit_idx, exit_price=avg_exit, reason=reason, mfe=mfe, mae=mae,
                hit6=any(r == "target +6%" for r in reasons), hit8=any(r == "target +8%" for r in reasons))


def _trigger_fires(kind: str, j: int, lv, c, l, v, d50, vol20: float, touched: list) -> bool:
    """Is the trigger condition met at bar j? Uses bars <= j only."""
    tp = lv.trigger_price
    if kind == "breakout":
        return c[j] > tp and v[j] > 1.5 * vol20
    if kind == "momentum":
        return c[j] > tp and v[j] > 1.5 * vol20
    if kind == "trend":
        return c[j] > tp and j >= 5 and d50[j] > d50[j - 5]
    if kind == "pullback":
        if l[j] <= lv.entry_high:
            touched[0] = True
        return touched[0] and c[j] >= tp * 0.995 and c[j] > c[j - 1]
    return False


def simulate_stock(symbol: str, df: pd.DataFrame, nifty: pd.Series, vix: Optional[pd.Series] = None,
                   sector: Optional[pd.Series] = None, sector_name: str = "",
                   cfg: BTConfig = BTConfig(), start: Optional[str] = None) -> tuple[list[dict], int]:
    """
    Walk forward through one stock. Returns (trades, evaluations).
    Two independent books: 'signal' (Suitable now + on-trigger setups) and 'baseline' (trend-only).
    """
    df = df.copy()
    df.columns = [str(x).lower() for x in df.columns]
    df = df[["open", "high", "low", "close", "volume"]].dropna(subset=["open", "high", "low", "close"])
    df["volume"] = df["volume"].fillna(0)
    n = len(df)
    if n < se.MIN_BARS + 10:
        return [], 0
    o, h, l, c, v = (df[k].values.astype(float) for k in ("open", "high", "low", "close", "volume"))
    d50 = df["close"].rolling(50).mean().values          # trailing only -> no look-ahead
    dates = df.index
    n50 = nifty.rolling(50).mean()

    first = se.MIN_BARS
    if start is not None:
        first = max(first, int(dates.searchsorted(pd.Timestamp(start))))
    trades, evals = [], 0
    busy_sig = busy_base = -1
    pending = None            # active trigger setup: dict(lv, kind, expires, signal r, i)

    for i in range(first, n - 1):
        # ---- watch an active trigger setup on every bar (not only eval dates) ----
        if pending is not None and i > busy_sig:
            p = pending
            if i > p["expires"] or c[i] < p["lv"].stop:
                pending = None
            elif i > p["i"] and _trigger_fires(p["lv"].kind, i, p["lv"], c, l, v, d50, p["vol20"], p["touched"]):
                fill = o[i + 1]
                if fill <= p["lv"].entry_high * (1 + cfg.max_chase_pct / 100):
                    t = _make_trade(symbol, "signal", p["r"], p["i"], i + 1, fill, p["lv"].stop, o, h, l, c, dates,
                                    cfg, nifty, n50)
                    if t:
                        trades.append(t); busy_sig = t["_exit_idx"]
                pending = None

        if (i - first) % cfg.step:
            continue
        sub = df.iloc[: i + 1]
        r = se.analyse(symbol, sub, nifty, vix, sector, sector_name, today=dates[i].date(),
                       base_pass=cfg.base_pass, base_caution=cfg.base_caution, base_blocks=cfg.base_blocks,
                       assume_event_clear=True)
        evals += 1
        if not r.ok:
            continue
        lv = r.levels

        # ---- signal book ----
        if i > busy_sig and pending is None:
            if r.verdict == "Suitable now":
                fill = o[i + 1]
                if fill <= lv.entry_high * (1 + cfg.max_chase_pct / 100):
                    t = _make_trade(symbol, "signal", r, i, i + 1, fill, lv.stop, o, h, l, c, dates, cfg, nifty, n50)
                    if t:
                        trades.append(t); busy_sig = t["_exit_idx"]
            elif r.verdict == "Suitable on trigger" and lv.trigger_price:
                pending = dict(lv=lv, r=r, i=i, expires=i + cfg.trigger_window, vol20=r.metrics["vol20"],
                               touched=[False])

        # ---- baseline book: trend check alone, same exits ----
        if i > busy_base and r.checks[0].status == se.PASS:
            fill = o[i + 1]
            stop = r.metrics["support"] * 0.995
            t = _make_trade(symbol, "baseline", r, i, i + 1, fill, stop, o, h, l, c, dates, cfg, nifty, n50)
            if t:
                trades.append(t); busy_base = t["_exit_idx"]
    return trades, evals


def _make_trade(symbol, book, r, sig_idx, entry_idx, fill, stop, o, h, l, c, dates, cfg, nifty, n50) -> Optional[dict]:
    if not np.isfinite(fill) or fill <= 0:
        return None
    floor_ = fill * (1 - cfg.max_risk_pct / 100)
    if not (floor_ <= stop < fill * 0.99):       # stop missing / above fill / too wide -> standard 4.5%
        stop = floor_
    ex = _simulate_exit(o, h, l, c, entry_idx, fill, stop, cfg)
    # a >30% overnight jump while holding is almost always an unadjusted split / bonus / demerger in the
    # price feed, not a tradeable move -> keep the trade in the log but exclude it from all statistics
    lo_, hi_ = entry_idx, min(ex["exit_idx"], len(c) - 1)
    jumps = [abs(o[k] / c[k - 1] - 1) for k in range(max(lo_, 1), hi_ + 1) if c[k - 1] > 0]
    if jumps and max(jumps) > 0.30:
        ex["reason"] = "excluded: >30% gap (likely corporate action)"
    risk = (fill - stop) / fill
    net = ex["gross"] - cfg.cost_pct / 100
    sig_date = dates[sig_idx]
    nf = nifty[nifty.index <= sig_date]
    regime = "NIFTY above 50 DMA" if len(nf) and nf.iloc[-1] > n50[n50.index <= sig_date].iloc[-1] else "NIFTY below 50 DMA"
    t = dict(
        symbol=symbol, book=book,
        setup=("Suitable now" if r.verdict == "Suitable now" else f"On trigger ({r.levels.kind})") if book == "signal" else "Trend-only",
        verdict=r.verdict, passes=r.passes,
        signal_date=sig_date.date(), entry_date=dates[entry_idx].date(), entry=round(fill, 2),
        stop=round(stop, 2), risk_pct=round(risk * 100, 2),
        exit_date=dates[ex["exit_idx"]].date(), exit=round(ex["exit_price"], 2), exit_reason=ex["reason"],
        days=int(ex["exit_idx"] - entry_idx + 1), ret_pct=round(net * 100, 2),
        r_mult=round(net / risk, 2) if risk > 0 else np.nan,
        hit6=ex["hit6"], hit8=ex["hit8"], mfe_pct=round(ex["mfe"] * 100, 2), mae_pct=round(ex["mae"] * 100, 2),
        regime=regime, year=sig_date.year, _exit_idx=ex["exit_idx"],
    )
    for ch in r.checks:
        t[f"c{ch.num}"] = ch.status
    return t


# ----------------------------------------------------------------------------
# Statistics
# ----------------------------------------------------------------------------
def _closed(t: pd.DataFrame) -> pd.DataFrame:
    """Completed, valid trades only (drops still-open trades and data-artefact exclusions)."""
    r = t["exit_reason"].astype(str)
    return t[(r != "open") & ~r.str.startswith("excluded")]


def stats(t: pd.DataFrame) -> dict:
    t = _closed(t)
    if t.empty:
        return dict(trades=0)
    wins, losses = t.loc[t.ret_pct > 0, "ret_pct"], t.loc[t.ret_pct <= 0, "ret_pct"]
    pf = wins.sum() / -losses.sum() if losses.sum() < 0 else np.inf
    return dict(
        trades=int(len(t)), win_rate=round((t.ret_pct > 0).mean() * 100, 1),
        hit6=round(t.hit6.mean() * 100, 1), hit8=round(t.hit8.mean() * 100, 1),
        avg_ret=round(t.ret_pct.mean(), 2), median_ret=round(t.ret_pct.median(), 2),
        avg_r=round(t.r_mult.mean(), 2), profit_factor=round(pf, 2) if np.isfinite(pf) else None,
        avg_days=round(t.days.mean(), 1), stop_rate=round(t.exit_reason.str.contains("stop").mean() * 100, 1),
        worst=round(t.ret_pct.min(), 2), best=round(t.ret_pct.max(), 2),
    )


def portfolio(t: pd.DataFrame, max_pos: int = 10) -> pd.Series:
    """
    Equal-slot portfolio: up to max_pos concurrent trades, each sized at 1/max_pos of equity at entry,
    taken in entry-date order (ties: by symbol). Equity is marked at trade exits (closed-trade equity).
    """
    t = _closed(t).sort_values(["entry_date", "symbol"])
    if t.empty:
        return pd.Series(dtype=float)
    equity, open_pos, curve = 1.0, [], []
    for _, tr in t.iterrows():
        # close positions that exited before this entry
        still = []
        for p in sorted(open_pos, key=lambda x: x[0]):
            if p[0] < tr.entry_date:
                equity += p[1] * p[2]
                curve.append((p[0], equity))
            else:
                still.append(p)
        open_pos = still
        if len(open_pos) < max_pos:
            open_pos.append((tr.exit_date, equity / max_pos, tr.ret_pct / 100))
    for p in sorted(open_pos, key=lambda x: x[0]):
        equity += p[1] * p[2]
        curve.append((p[0], equity))
    s = pd.Series([e for _, e in curve], index=pd.to_datetime([d for d, _ in curve]))
    return s.groupby(level=0).last()


def curve_stats(s: pd.Series) -> dict:
    if s.empty or len(s) < 2:
        return {}
    yrs = max((s.index[-1] - s.index[0]).days / 365.25, 0.1)
    cagr = (s.iloc[-1] / s.iloc[0]) ** (1 / yrs) - 1 if s.iloc[0] > 0 else np.nan
    dd = (s / s.cummax() - 1).min()
    return dict(cagr=round(cagr * 100, 1), max_dd=round(dd * 100, 1), total=round((s.iloc[-1] / s.iloc[0] - 1) * 100, 1))


def summarise(trades: pd.DataFrame, nifty: pd.Series, max_pos: int = 10) -> dict:
    """Everything the app shows, as plain JSON-able dicts."""
    if trades.empty:
        return {"groups": {}}
    t = trades.copy()
    t["entry_date"] = pd.to_datetime(t["entry_date"]); t["exit_date"] = pd.to_datetime(t["exit_date"])
    sig, base = t[t.book == "signal"], t[t.book == "baseline"]
    now, trig = sig[sig.setup == "Suitable now"], sig[sig.setup != "Suitable now"]
    out = {"groups": {
        "Suitable now": stats(now), "On trigger (all)": stats(trig), "Signals combined": stats(sig),
        "Trend-only baseline": stats(base)}}
    out["by_setup"] = {k: stats(g) for k, g in sig.groupby("setup")}
    out["by_year"] = {str(k): {"signals": stats(g[g.book == "signal"]), "baseline": stats(g[g.book == "baseline"])}
                      for k, g in t.groupby("year")}
    out["by_regime"] = {k: {"signals": stats(g[g.book == "signal"]), "baseline": stats(g[g.book == "baseline"])}
                        for k, g in t.groupby("regime")}
    # earlier vs recent period (stability / out-of-sample style check)
    cut = t.entry_date.min() + (t.entry_date.max() - t.entry_date.min()) * 0.6
    out["periods"] = {
        f"Earlier ({t.entry_date.min():%b %Y} – {cut:%b %Y})": {"signals": stats(sig[sig.entry_date < cut]), "baseline": stats(base[base.entry_date < cut])},
        f"Recent ({cut:%b %Y} – {t.entry_date.max():%b %Y})": {"signals": stats(sig[sig.entry_date >= cut]), "baseline": stats(base[base.entry_date >= cut])},
    }
    # check attribution on the baseline population (every trend entry carries all 10 check results)
    attr = {}
    closed = _closed(base)
    for k in range(1, 11):
        col = f"c{k}"
        if col not in closed:
            continue
        p, f_ = closed[closed[col] == se.PASS], closed[closed[col] != se.PASS]
        attr[f"{k}. {se.CHECK_NAMES[k-1]}"] = dict(
            pass_n=int(len(p)), pass_avg_r=round(p.r_mult.mean(), 3) if len(p) else None,
            pass_win=round((p.ret_pct > 0).mean() * 100, 1) if len(p) else None,
            other_n=int(len(f_)), other_avg_r=round(f_.r_mult.mean(), 3) if len(f_) else None,
            other_win=round((f_.ret_pct > 0).mean() * 100, 1) if len(f_) else None)
    out["attribution"] = attr
    # portfolios vs NIFTY
    ps, pb = portfolio(sig, max_pos), portfolio(base, max_pos)
    lo = min([x.index.min() for x in (ps, pb) if len(x)] or [t.entry_date.min()])
    hi = t.exit_date.max()
    nf = nifty[(nifty.index >= t.entry_date.min()) & (nifty.index <= hi)]
    nf = nf / nf.iloc[0] if len(nf) else nf
    out["portfolio"] = {"Signals": curve_stats(_anchor(ps, t.entry_date.min())),
                        "Trend-only baseline": curve_stats(_anchor(pb, t.entry_date.min())),
                        "NIFTY 50 buy & hold": curve_stats(nf)}
    out["curves"] = {
        "Signals": {str(k.date()): round(v, 4) for k, v in _anchor(ps, t.entry_date.min()).items()},
        "Trend-only baseline": {str(k.date()): round(v, 4) for k, v in _anchor(pb, t.entry_date.min()).items()},
        "NIFTY 50": {str(k.date()): round(v, 4) for k, v in nf.resample("W").last().dropna().items()},
    }
    out["max_pos"] = max_pos
    return out


def _anchor(s: pd.Series, start) -> pd.Series:
    if s.empty:
        return s
    return pd.concat([pd.Series([1.0], index=[pd.Timestamp(start)]), s]).groupby(level=0).last()


def trades_frame(trades: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(trades)
    if df.empty:
        return df
    return df.drop(columns=[c for c in df.columns if c.startswith("_")]).sort_values(["entry_date", "symbol"])


def config_dict(cfg: BTConfig) -> dict:
    return asdict(cfg)
