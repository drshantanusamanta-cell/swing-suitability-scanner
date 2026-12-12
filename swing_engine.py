"""
Swing Suitability Engine — 10-check scan for a +target% swing (default 5%) over ~3 months (63 sessions).
The profit target and stop-loss use are settings (Rules); every target-dependent threshold scales with them.

Framework-agnostic: no Streamlit imports here, so the same engine can sit behind
a Streamlit UI today or a FastAPI + React front-end later.

© Dr Shantanu Samanta · Research, not investment advice.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, asdict
from datetime import date, datetime, timedelta
from typing import Optional

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# Parameters (all in one place so they can be tuned or exposed in a UI)
# ----------------------------------------------------------------------------
HORIZON = 63                # ~3 months of sessions
PIVOT_N = 5                 # pivot = highest/lowest of 5 bars each side
MIN_BARS = 260              # need ~1 year for 200 DMA + 52W levels

CHECK_NAMES = [
    "Trend", "Momentum", "Relative strength", "Headroom", "Stop distance",
    "Volatility fit", "Volume", "Base rate", "Event risk", "Market backdrop",
]

PASS, BORDER, FAIL, NA = "pass", "borderline", "fail", "n/a"


@dataclass(frozen=True)
class Rules:
    """Trade settings. At target=7 with a stop, every threshold equals the original 6–8% checklist."""
    target: float = 5.0           # % profit target — the whole position exits here
    use_stop: bool = False        # daily-close stop loss on/off

    @property
    def max_stop(self) -> float:      # stop distance that keeps reward:risk >= 1.75
        return self.target / 1.75

    @property
    def border_stop(self) -> float:   # reward:risk >= 1.25
        return self.target / 1.25

    @property
    def stop_cap(self) -> float:      # stop never wider than this
        return self.max_stop * 1.125

    @property
    def atr_max(self) -> float:       # ATR small enough that the stop sits outside daily noise
        return 0.875 * self.max_stop

    @property
    def head_border(self) -> float:
        return 0.75 * self.target

    @property
    def time_gain(self) -> float:     # time exit: not up this much after 30 sessions
        return 0.4 * self.target

    def label(self) -> str:
        return f"+{self.target:g}% target, " + ("stop loss on" if self.use_stop else "no stop loss")


DEFAULT_RULES = Rules()


@dataclass
class Check:
    num: int
    name: str
    value: str
    status: str
    reason: str


@dataclass
class Levels:
    mode: str                      # "now" or "trigger"
    kind: str                      # "now" | "breakout" | "pullback" | "trend" | "momentum"
    entry_low: float
    entry_high: float
    trigger: str
    trigger_price: Optional[float]
    stop: float                    # NaN when the stop loss is off
    stop_pct: float
    target: float
    target_pct: float
    rr: float                      # NaN when the stop loss is off
    resist_in_band: list = field(default_factory=list)
    time_stop: str = ""


@dataclass
class ScanResult:
    symbol: str
    ok: bool
    error: str = ""
    last_date: str = ""
    close: float = float("nan")
    pct_below_52wh: float = float("nan")
    passes: int = 0
    borderlines: int = 0
    fails: int = 0
    verdict: str = ""
    confidence: str = ""
    checks: list = field(default_factory=list)
    levels: Optional[Levels] = None
    change_conditions: list = field(default_factory=list)
    metrics: dict = field(default_factory=dict)
    n_checks: int = 10

    def row(self) -> dict:
        """Flat dict for a results table."""
        d = {
            "Symbol": self.symbol,
            "Verdict": self.verdict if self.ok else "Error",
            "Score": f"{self.passes}/{self.n_checks}" if self.ok else "",
            "Pass": self.passes, "Border": self.borderlines, "Fail": self.fails,
            "Confidence": self.confidence,
            "Close": round(self.close, 2) if self.ok else None,
            "% below 52WH": round(self.pct_below_52wh, 1) if self.ok else None,
        }
        if self.ok:
            for c in self.checks:
                d[f"{c.num}. {c.name}"] = c.status
            lv = self.levels
            d.update({
                "Entry": f"{lv.entry_low:.1f}–{lv.entry_high:.1f}",
                "Trigger": lv.trigger,
                "Stop": round(lv.stop, 2) if lv.stop == lv.stop else None,
                "Stop %": round(lv.stop_pct, 1) if lv.stop_pct == lv.stop_pct else None,
                "Target": round(lv.target, 2),
                "R:R": round(lv.rr, 2) if lv.rr == lv.rr else None,
                "Data to": self.last_date,
            })
        else:
            d["Error"] = self.error
        return d


# ----------------------------------------------------------------------------
# Indicators
# ----------------------------------------------------------------------------
def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    pc = df["close"].shift()
    tr = pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def pivots(series: pd.Series, kind: str, n: int = PIVOT_N) -> list[tuple[int, float]]:
    """Return (position, value) of pivot highs/lows with n bars each side."""
    vals = series.values
    out = []
    for i in range(n, len(vals) - n):
        win = vals[i - n:i + n + 1]
        if (kind == "high" and vals[i] == win.max()) or (kind == "low" and vals[i] == win.min()):
            out.append((i, float(vals[i])))
    return out


def ret(series: pd.Series, k: int) -> float:
    if len(series) <= k:
        return float("nan")
    return float(series.iloc[-1] / series.iloc[-1 - k] - 1)


def base_rate(df: pd.DataFrame, rules: Rules = DEFAULT_RULES, lookback: int = 500) -> tuple[int, int, float, float]:
    """Sessions passing check 1 (close>50DMA>200DMA) → reached +target% within 63 sessions
    (with the stop loss on: before falling target/1.75 %)."""
    c, h, l = df["close"].values, df["high"].values, df["low"].values
    d50, d200 = df["d50"].values, df["d200"].values
    start = max(0, len(df) - lookback - HORIZON)
    trials = hits = 0
    days = []
    for i in range(start, len(df) - HORIZON):
        if not (c[i] > d50[i] > d200[i]):
            continue
        trials += 1
        e = c[i]
        hw, lw = h[i + 1:i + 1 + HORIZON], l[i + 1:i + 1 + HORIZON]
        up = np.where(hw >= e * (1 + rules.target / 100))[0]
        dn = np.where(lw <= e * (1 - rules.max_stop / 100))[0] if rules.use_stop else np.array([], dtype=int)
        if len(up) and (not len(dn) or up[0] < dn[0]):
            hits += 1
            days.append(up[0] + 1)
    rate = hits / trials if trials else float("nan")
    med = float(np.median(days)) if days else float("nan")
    return trials, hits, rate, med


# ----------------------------------------------------------------------------
# Main scan
# ----------------------------------------------------------------------------
def analyse(
    symbol: str,
    df: pd.DataFrame,
    nifty: pd.Series,
    vix: Optional[pd.Series] = None,
    sector: Optional[pd.Series] = None,
    sector_name: str = "",
    results_date: Optional[date] = None,
    exdiv_date: Optional[date] = None,
    today: Optional[date] = None,
    base_pass: float = 0.55,
    base_caution: float = 0.40,
    base_blocks: bool = True,
    assume_event_clear: bool = False,
    rules: Rules = DEFAULT_RULES,
) -> ScanResult:
    """
    df: daily OHLCV with DatetimeIndex and columns open, high, low, close, volume.
    nifty / sector / vix: daily close Series with DatetimeIndex.
    results_date: next results date if known (None = unknown).
    """
    try:
        df = df.copy()
        df.columns = [str(c).lower() for c in df.columns]
        df = df[["open", "high", "low", "close", "volume"]].dropna(subset=["close", "high", "low"])
        df["volume"] = df["volume"].fillna(0)
        if len(df) < MIN_BARS:
            return ScanResult(symbol, False, error=f"Only {len(df)} bars — need {MIN_BARS}+ (new listing?)")

        # align benchmark series to the stock's last bar (Yahoo can lag a session for stocks)
        end = df.index[-1]
        nifty = nifty[nifty.index <= end]
        if vix is not None:
            vix = vix[vix.index <= end]
        if sector is not None:
            sector = sector[sector.index <= end]
        today = today or date.today()
        C = df["close"]
        for n in (20, 50, 200):
            df[f"d{n}"] = C.rolling(n).mean()
        last = df.iloc[-1]
        close = float(last.close)
        d20, d50, d200 = float(last.d20), float(last.d50), float(last.d200)
        d50_slope = float(df["d50"].iloc[-1] / df["d50"].iloc[-21] - 1) * 100
        rsi14 = float(rsi(C).iloc[-1])
        atr14 = float(atr(df).iloc[-1])
        atr_pct = atr14 / close * 100
        hi52 = float(df["high"].iloc[-250:].max())
        lo52 = float(df["low"].iloc[-250:].min())
        checks: list[Check] = []

        # 1 Trend -------------------------------------------------------------
        if close > d50 > d200 and d50_slope > 0:
            s, r = PASS, "Stacked uptrend with rising 50 DMA — trend works for the trade"
        elif close > d50 and close > d200:
            s, r = BORDER, "Above both averages but the stack/slope is not clean yet"
        else:
            s, r = FAIL, "Below key averages — a rally would fight falling DMAs"
        checks.append(Check(1, "Trend", f"Close {close:.1f} | 20D {d20:.1f} | 50D {d50:.1f} | 200D {d200:.1f} | 50D slope {d50_slope:+.1f}%", s, r))

        # 2 Momentum ----------------------------------------------------------
        r1, r3 = ret(C, 21) * 100, ret(C, 63) * 100
        if 50 <= rsi14 <= 68:
            s, r = PASS, "Healthy momentum without being stretched"
        elif rsi14 > 68:
            s, r = BORDER, "Extended — better entry on a pullback toward the 20 DMA"
        elif rsi14 >= 45:
            s, r = BORDER, "Neutral momentum — needs a push above 50"
        else:
            s, r = FAIL, "Weak momentum (RSI < 45)"
        checks.append(Check(2, "Momentum", f"RSI(14) {rsi14:.1f} | 1M {r1:+.1f}% | 3M {r3:+.1f}%", s, r))

        # 3 Relative strength --------------------------------------------------
        nifty = nifty.dropna()
        n3 = ret(nifty, 63) * 100
        rs_n = r3 - n3
        rs_n_prev = (C.iloc[-22] / C.iloc[-85] - 1) * 100 - (nifty.iloc[-22] / nifty.iloc[-85] - 1) * 100 if len(nifty) > 85 else float("nan")
        rising = rs_n > rs_n_prev if not np.isnan(rs_n_prev) else False
        rs_s = None
        if sector is not None and len(sector.dropna()) > 64:
            rs_s = r3 - ret(sector.dropna(), 63) * 100
        sec_txt = f" | vs {sector_name or 'sector'} {rs_s:+.1f} pts" if rs_s is not None else ""
        pos_n = rs_n > 0
        pos_s = rs_s is None or rs_s > 0
        if pos_n and pos_s and rising:
            s, r = PASS, "Outperforming and the lead is widening"
        elif pos_n or (rs_s is not None and rs_s > 0) or rising:
            s, r = BORDER, "Mixed: some leadership but not consistent"
        else:
            s, r = FAIL, "Lagging the market — money is going elsewhere"
        checks.append(Check(3, "Relative strength", f"3M vs NIFTY {rs_n:+.1f} pts (1M ago {rs_n_prev:+.1f}){sec_txt}", s, r))

        # 4 Headroom ----------------------------------------------------------
        look = df.iloc[-250:]
        ph = pivots(look["high"], "high")
        res_levels = sorted({round(v, 2) for _, v in ph if v > close * 1.002})
        for ma in (d20, d50, d200):
            if ma > close * 1.002:
                res_levels.append(round(ma, 2))
        res_levels = sorted(set(res_levels + ([hi52] if hi52 > close * 1.002 else [])))
        vol20 = float(df["volume"].iloc[-20:].mean())
        vol50 = float(df["volume"].iloc[-50:].mean())
        # fresh breakout: 52W high set in the last 5 sessions, price still within 2% of it,
        # and at least one of those sessions traded > 1.5x the 20-day average volume
        hi52_pos = int(np.argmax(df["high"].iloc[-250:].values))
        recent_high = hi52_pos >= 245
        vol_spike = float(df["volume"].iloc[-5:].max()) > 1.5 * float(df["volume"].iloc[-25:-5].mean())
        breakout = recent_high and close >= hi52 * 0.98 and vol_spike
        if breakout:
            res_levels = [x for x in res_levels if x > hi52 * 1.001]
        nearest = res_levels[0] if res_levels else None
        head = (nearest / close - 1) * 100 if nearest else float("inf")
        T = rules.target
        if breakout or head >= T:
            s, r = PASS, ("Fresh 52W breakout on volume — blue sky" if breakout else f"At least {T:g}% clear room to the next ceiling")
        elif head >= rules.head_border:
            s, r = BORDER, f"{rules.head_border:.1f}–{T:g}% room — target touches resistance"
        else:
            s, r = FAIL, "Resistance inside the target — move likely stalls"
        htxt = f"Nearest overhead {nearest:.1f} ({head:+.1f}%)" if nearest else "No overhead resistance (at highs)"
        checks.append(Check(4, "Headroom", f"{htxt} | 52W high {hi52:.1f}", s, r))

        # 5 Stop distance -----------------------------------------------------
        pl = pivots(df["low"].iloc[-80:], "low")
        floor_ = close - atr14            # a stop must sit at least 1 ATR below price
        sup_cands = [v for _, v in pl if v <= floor_]
        for k in (10, 25):
            rl = float(df["low"].iloc[-k:].min())
            if rl <= floor_:
                sup_cands.append(rl)
        if d50 <= floor_:
            sup_cands.append(d50)
        support = max(sup_cands) if sup_cands else lo52
        stop_pct = (close - support) / close * 100
        noise = 1.5 * atr_pct
        ms, bs = rules.max_stop, rules.border_stop
        if not rules.use_stop:
            s, r = NA, "Stop loss is off — not scored (support shown for reference)"
        elif stop_pct <= ms and stop_pct >= noise:
            s, r = PASS, f"Logical stop within {ms:.1f}% and outside daily noise — R:R ≥ 1.75"
        elif stop_pct <= ms:
            s, r = BORDER, "Stop is tight but inside normal daily noise (< 1.5×ATR)"
        elif stop_pct <= bs:
            s, r = BORDER, f"Stop {ms:.1f}–{bs:.1f}% — R:R only 1.25–1.75 at a {T:g}% target"
        else:
            s, r = FAIL, "Logical stop too far — R:R below 1.25"
        checks.append(Check(5, "Stop distance", f"Support {support:.1f} ({-stop_pct:.1f}%) | 1.5×ATR {noise:.1f}%", s, r))

        # 6 Volatility fit -----------------------------------------------------
        sig = float(np.log(C).diff().iloc[-60:].std() * np.sqrt(HORIZON) * 100)
        if rules.use_stop:
            ok_sig, ok_atr = sig >= T, atr_pct <= rules.atr_max
            if ok_sig and ok_atr:
                s, r = PASS, f"Moves enough to reach {T:g}% but not so wild a stop gets hit"
            elif ok_sig or ok_atr:
                s, r = BORDER, (f"Too quiet for {T:g}% in 3 months" if not ok_sig
                                else f"Very volatile — a {rules.max_stop:.1f}% stop sits inside noise")
            else:
                s, r = FAIL, "Volatility profile unsuited to the trade"
        else:
            if sig >= T:
                s, r = PASS, f"Typical 3-month move is large enough to reach {T:g}%"
            elif sig >= 0.75 * T:
                s, r = BORDER, f"A bit quiet for {T:g}% in 3 months"
            else:
                s, r = FAIL, f"Too quiet — {T:g}% would be an unusually large move"
        checks.append(Check(6, "Volatility fit", f"ATR {atr_pct:.2f}% | 1σ 3M move {sig:.1f}%", s, r))

        # 7 Volume --------------------------------------------------------------
        w = df.iloc[-20:]
        ch = w["close"].diff()
        upv, dnv = float(w["volume"][ch > 0].sum()), float(w["volume"][ch < 0].sum())
        ratio = upv / dnv if dnv else float("inf")
        if ratio > 1.0 and vol20 >= 0.9 * vol50:
            s, r = PASS, "Up-day volume exceeds down-day volume — accumulation"
        elif ratio > 0.9:
            s, r = BORDER, "Volume roughly balanced — no clear accumulation"
        else:
            s, r = FAIL, "Selling volume dominates — distribution"
        checks.append(Check(7, "Volume", f"Up/Down vol {ratio:.2f} | 20D/50D avg {vol20/vol50:.2f}", s, r))

        # 8 Base rate --------------------------------------------------------
        trials, hits, rate, med = base_rate(df, rules)
        if trials < 15:
            s, r = BORDER, "Too few trend sessions in 2 years to judge"
            vtxt = f"{trials} trend sessions — sample too small"
        else:
            cond = f" before −{rules.max_stop:.1f}%" if rules.use_stop else ""
            vtxt = f"{rate*100:.0f}% of {trials} sessions hit +{T:g}%{cond} within 63 sessions (median {med:.0f} d)"
            if rate >= base_pass:
                s, r = PASS, f"Historically, this stock's uptrends usually paid {T:g}%"
            elif rate >= base_caution:
                s, r = BORDER, "Coin-flip history for this setup"
            else:
                s, r = FAIL, ("History says this setup usually stopped out first" if rules.use_stop
                              else f"History says this setup usually did not reach {T:g}%")
        checks.append(Check(8, "Base rate", vtxt, s, r))

        # 9 Event risk -----------------------------------------------------------
        notes = []
        if assume_event_clear:
            s, r = PASS, "Backtest mode: results timing not modelled (assumed clear)"
            notes.append("Assumed clear (backtest)")
        elif results_date:
            days = (results_date - today).days
            notes.append(f"Results {results_date:%d %b %Y} ({days} d)")
            if 0 <= days <= 21:
                s, r = FAIL, "Results inside the first 3 weeks — gap risk before the trade works"
            elif 0 <= days <= 95:
                s, r = PASS, "Results later in the window — plan to trim/hold through the gap"
            else:
                s, r = PASS, "No results inside the 3-month window"
        else:
            s, r = BORDER, "Results date unknown — check the exchange filing before entry"
            notes.append("Results date unknown")
        if exdiv_date and 0 <= (exdiv_date - today).days <= 95:
            notes.append(f"Ex-div {exdiv_date:%d %b}")
        checks.append(Check(9, "Event risk", " | ".join(notes), s, r))

        # 10 Market backdrop ----------------------------------------------------
        n50 = float(nifty.rolling(50).mean().iloc[-1])
        n_ok = float(nifty.iloc[-1]) > n50
        vtxt = f"NIFTY {nifty.iloc[-1]:,.0f} vs 50D {n50:,.0f}"
        v_ok = True
        if vix is not None and len(vix.dropna()) > 22:
            vx = vix.dropna()
            vch = ret(vx, 21) * 100
            v_ok = float(vx.iloc[-1]) < 20 and vch < 20
            vtxt += f" | VIX {vx.iloc[-1]:.1f} ({vch:+.0f}% 1M)"
        if n_ok and v_ok:
            s, r = PASS, "Market tailwind — index above 50 DMA, VIX calm"
        elif n_ok or v_ok:
            s, r = BORDER, "Mixed backdrop"
        else:
            s, r = FAIL, "Index weak and volatility rising — headwind for all longs"
        checks.append(Check(10, "Market backdrop", vtxt, s, r))

        # Score / verdict ------------------------------------------------------
        st = {c.num: c.status for c in checks}
        n_checks = sum(c.status != NA for c in checks)
        passes = sum(c.status == PASS for c in checks)
        borders = sum(c.status == BORDER for c in checks)
        fails = n_checks - passes - borders
        core_ok = all(st[k] == PASS for k in ((1, 4, 5) if rules.use_stop else (1, 4)))
        if passes >= math.ceil(0.7 * n_checks) and core_ok:
            verdict = "Suitable now"
        elif st[1] == PASS and passes >= math.ceil(0.5 * n_checks) and not (base_blocks and st[8] == FAIL):
            verdict = "Suitable on trigger"
        else:
            verdict = "Not suitable"
        if trials < 15:
            conf = "Low"
        elif passes >= n_checks - 2 or passes <= 3:
            conf = "High"
        else:
            conf = "Medium"

        # Levels ------------------------------------------------------------------
        levels = _levels(verdict, st, close, d20, d50, support, rsi14, res_levels, vol20, pl, rules)

        changes = _change_conditions(st, levels, lo52, d50, results_date)

        return ScanResult(
            symbol=symbol, ok=True, last_date=str(df.index[-1].date()), close=close,
            pct_below_52wh=(close / hi52 - 1) * 100, passes=passes, borderlines=borders, fails=fails,
            verdict=verdict, confidence=conf, checks=checks, levels=levels, change_conditions=changes,
            metrics=dict(d20=d20, d50=d50, d200=d200, rsi=rsi14, atr_pct=atr_pct, hi52=hi52, lo52=lo52,
                         support=support, resistances=res_levels[:6], base_trials=trials, base_rate=rate,
                         vol20=vol20),
            n_checks=n_checks,
        )
    except Exception as e:  # never crash a watchlist scan on one bad symbol
        return ScanResult(symbol, False, error=f"{type(e).__name__}: {e}")


def _fmt_vol(x: float) -> str:
    return f"{x / 1e7:.2f} crore" if x >= 1e7 else f"{x / 1e5:.1f} lakh"


def _levels(verdict, st, close, d20, d50, support, rsi14, res_levels, vol20, pl, rules: Rules = DEFAULT_RULES) -> Levels:
    vol_req = f"volume > {_fmt_vol(1.5 * vol20)} shares (1.5x 20D avg)"
    lows = [v for _, v in pl]
    if verdict == "Suitable now":
        lo, hi = close * 0.995, close * 1.005
        stop, mode, trig, tp = support * 0.995, "now", "Setup passes now - enter in zone", None
        kind = "now"
    elif st[4] != PASS:
        # ceiling too close -> wait for a breakout above the first ceiling that clears the DMAs
        floor = max(close, d20, d50) * 1.002
        above = [x for x in res_levels if x > floor]
        tp = above[0] if above else max(close, d20, d50) * 1.03
        lo, hi = tp * 1.002, tp * 1.015
        mode, kind = "trigger", "breakout"
        trig = f"Daily close above {tp:.1f} with {vol_req}"
        below = [x for x in [d20, d50] + lows if x < lo * 0.985]
        stop = max(below) * 0.995 if below else lo * 0.955
    elif d20 < close and (rsi14 > 68 or (rules.use_stop and st[5] != PASS)):
        # room above but price is stretched / stop too far -> buy the pullback to the 20 DMA
        lo, hi = d20, d20 * 1.01
        tp, mode, kind = d20, "trigger", "pullback"
        trig = f"Pullback to the 20 DMA (~{d20:.1f}) that holds on a daily close, then a green day"
        below = [x for x in [d50] + lows if x < lo * 0.985]
        stop = max(below) * 0.995 if below else lo * 0.955
    else:
        # room and stop are fine; trend / momentum / RS still need confirmation
        lo, hi = close * 0.995, close * 1.005
        mode = "trigger"
        if st[1] != PASS:
            kind = "trend"
            tp = max(d50, close) * 1.002
            trig = f"Trend confirmation: daily close above the 50 DMA ({d50:.1f}) with the 50 DMA turning up"
        else:
            kind = "momentum"
            tp = close * 1.02
            trig = f"Momentum confirmation: daily close above {tp:.1f} with RSI > 50 and {vol_req}"
        lo, hi = tp, tp * 1.01
        stop = support * 0.995
    mid = (lo + hi) / 2
    tgt = mid * (1 + rules.target / 100)
    if rules.use_stop:
        cap = rules.stop_cap / 100
        if (mid - stop) / mid > cap or stop >= mid:    # cap wide stops
            stop = mid * (1 - cap)
        stop_pct = (mid - stop) / mid * 100
        rr = (tgt - mid) / (mid - stop)
    else:
        stop = stop_pct = rr = float("nan")
    in_band = [x for x in res_levels if mid < x <= tgt]
    tstop = (f"Exit if not up {rules.time_gain:.1f}% within 30 sessions; close by the end of 63 sessions"
             + ("" if rules.use_stop else " (no price stop)"))
    return Levels(mode, kind, lo, hi, trig, tp, stop, stop_pct, tgt, rules.target, rr, in_band, tstop)


def _change_conditions(st, lv: Levels, lo52, d50, results_date) -> list[str]:
    out = []
    if lv.mode == "trigger" and lv.trigger_price:
        out.append(f"Positive: {lv.trigger}")
    if st[1] != PASS:
        out.append(f"Positive: 50 DMA (~{d50:.1f}) flattens and turns up with price holding above it")
    if st[9] != PASS:
        out.append("Check: confirm the results date; avoid entries in the 3 weeks before results")
    out.append(f"Negative: daily close below the 52W low {lo52:.1f} invalidates any long setup")
    return out


def result_to_dict(r: ScanResult) -> dict:
    """JSON-ready dict (for an API / React front-end)."""
    d = asdict(r)
    return d
