"""
Rule-revision experiment, step 1: record EVERY weekly evaluation of every NIFTY 500 stock.

For each (stock, evaluation date) we store the 10 check results from the live engine (point-in-time, data sliced
to that date) and the outcome of a hypothetical trade entered at the NEXT open with the standard exits
(whole position at the target — default +5%; optional stop loss, default OFF; time exit after 30 sessions if not up
40% of the target; 63-session hard exit; 0.25% cost).
Any candidate rule is then a filter on these rows plus the same "one trade per stock at a time" rule.

    python experiments/dump_evaluations.py --years 8 --workers 2
© Dr Shantanu Samanta · Research, not investment advice.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import backtest as bt          # noqa: E402
import data_fetch as dfh       # noqa: E402
import swing_engine as se      # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "evaluations.csv.gz")


def one(args):
    sym, df, nifty, vix, sec, sec_name, start, cfg = args
    rows = []
    try:
        df = df[["open", "high", "low", "close", "volume"]].dropna(subset=["open", "high", "low", "close"]).copy()
        df["volume"] = df["volume"].fillna(0)
        o, h, l, c = (df[k].values.astype(float) for k in ("open", "high", "low", "close"))
        dates = df.index
        first = max(se.MIN_BARS, int(dates.searchsorted(pd.Timestamp(start))))
        for i in range(first, len(df) - 1, cfg.step):
            r = se.analyse(sym, df.iloc[: i + 1], nifty, vix, sec, sec_name, today=dates[i].date(),
                           assume_event_clear=True, rules=cfg.rules)
            if not r.ok:
                continue
            fill = o[i + 1]
            if not np.isfinite(fill) or fill <= 0:
                continue
            if cfg.use_stop:
                stop = r.metrics["support"] * 0.995
                floor_ = fill * (1 - cfg.rules.stop_cap / 100)
                if not (floor_ <= stop < fill * 0.99):
                    stop = floor_
            else:
                stop = float("nan")
            ex = bt._simulate_exit(o, h, l, c, i + 1, fill, stop, cfg)
            hi_ = min(ex["exit_idx"], len(c) - 1)
            jumps = [abs(o[k] / c[k - 1] - 1) for k in range(i + 1, hi_ + 1) if c[k - 1] > 0]
            reason = ex["reason"]
            if jumps and max(jumps) > 0.30:
                reason = "excluded"
            risk = (fill - stop) / fill if cfg.use_stop else float("nan")
            net = ex["gross"] - cfg.cost_pct / 100
            m = r.metrics
            row = dict(symbol=sym, date=dates[i].date(), entry_idx=i + 1, exit_idx=int(ex["exit_idx"]),
                       entry_date=dates[i + 1].date(), exit_date=dates[ex["exit_idx"]].date(), reason=reason,
                       ret_pct=round(net * 100, 3), r_mult=round(net / risk, 3) if risk == risk else None,
                       mae_pct=round(ex["mae"] * 100, 2), hit=ex["hit"],
                       days=int(ex["exit_idx"] - i), passes=r.passes, verdict=r.verdict,
                       rsi=round(m["rsi"], 1), atr_pct=round(m["atr_pct"], 2),
                       pct_52wh=round((r.close / m["hi52"] - 1) * 100, 1),
                       base_rate=round(m["base_rate"], 3) if m["base_rate"] == m["base_rate"] else None)
            for ch in r.checks:
                row[f"c{ch.num}"] = {"pass": 2, "borderline": 1, "fail": 0, "n/a": -1}[ch.status]
            rows.append(row)
        return sym, rows, ""
    except Exception as e:
        return sym, rows, f"{type(e).__name__}: {e}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", type=int, default=8)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--target", type=float, default=5.0)
    ap.add_argument("--stop", action="store_true", help="use the stop loss (default: off)")
    a = ap.parse_args()
    t0 = time.time()
    cfg = bt.BTConfig(step=5, target=a.target, use_stop=a.stop)
    syms, extras = dfh.load_constituents()
    if a.limit:
        syms = syms[: a.limit]
    period = f"{a.years + 3}y"
    start = (pd.Timestamp.today() - pd.DateOffset(years=a.years)).strftime("%Y-%m-%d")
    prices = dfh.download_prices(syms, period=period)
    nifty = dfh.download_index(dfh.NIFTY, period=period)
    vix = dfh.download_index(dfh.VIX, period=period)
    secs = {k: dfh.download_index(t, period=period) for k, t in dfh.SECTOR_INDEX.items()}
    print(f"downloaded {len(prices)} in {time.time() - t0:.0f}s", flush=True)
    jobs = []
    for s in syms:
        if s in prices:
            sn = extras[s].get("sector", "")
            sec = secs.get(sn) if sn else None
            jobs.append((s, prices[s], nifty, vix, sec if sec is not None and len(sec) > 100 else None, sn, start, cfg))
    rows, errs = [], {}
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for k, f in enumerate(as_completed([ex.submit(one, j) for j in jobs]), 1):
            s, r, e = f.result()
            rows += r
            if e:
                errs[s] = e
            if k % 50 == 0:
                print(f"  {k}/{len(jobs)} · {len(rows)} rows · {time.time() - t0:.0f}s", flush=True)
    if errs:
        print("errors (first 5):", list(errs.items())[:5], flush=True)
    if not rows:
        raise SystemExit("no rows produced — aborting")
    D = pd.DataFrame(rows)
    D["industry"] = D["symbol"].map(lambda x: extras.get(x, {}).get("industry", ""))
    D.to_csv(OUT, index=False, compression="gzip")
    print(f"saved {len(D)} rows, {len(errs)} errors, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
