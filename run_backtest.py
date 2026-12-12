"""
Full NIFTY 500 backtest job. Run weekly by GitHub Actions (or by hand):

    python run_backtest.py --years 8 --step 5 --workers 4

Writes backtest/trades.csv.gz, backtest/summary.json and backtest/meta.json, which the app's Backtest tab reads.
© Dr Shantanu Samanta · Research, not investment advice.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone

import pandas as pd

import backtest as bt
import data_fetch as dfh

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "backtest")


def _work(args):
    sym, df, nifty, vix, sec, sec_name, cfg, start = args
    try:
        trades, evals = bt.simulate_stock(sym, df, nifty, vix, sec, sec_name, cfg, start)
        return sym, trades, evals, ""
    except Exception as e:  # one bad symbol must not kill the job
        return sym, [], 0, f"{type(e).__name__}: {e}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", type=int, default=8, help="years of signals to test")
    ap.add_argument("--step", type=int, default=5, help="evaluate every N sessions")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2)))
    ap.add_argument("--limit", type=int, default=0, help="test on the first N symbols only")
    ap.add_argument("--max-pos", type=int, default=10)
    ap.add_argument("--target", type=float, default=5.0, help="profit target %%")
    ap.add_argument("--stop", action="store_true", help="use the stop loss (default: off)")
    a = ap.parse_args()

    t0 = time.time()
    cfg = bt.BTConfig(step=a.step, target=a.target, use_stop=a.stop)
    syms, extras = dfh.load_constituents()
    if a.limit:
        syms = syms[: a.limit]
    period = f"{a.years + 3}y"           # +3y warm-up for the 200 DMA and the 2-year base rate
    start = (pd.Timestamp.today() - pd.DateOffset(years=a.years)).strftime("%Y-%m-%d")
    print(f"Downloading {len(syms)} stocks ({period})…", flush=True)
    prices = dfh.download_prices(syms, period=period)
    nifty = dfh.download_index(dfh.NIFTY, period=period)
    vix = dfh.download_index(dfh.VIX, period=period)
    secs = {k: dfh.download_index(t, period=period) for k, t in dfh.SECTOR_INDEX.items()}
    print(f"Downloaded {len(prices)} stocks in {time.time() - t0:.0f}s", flush=True)

    jobs = []
    for s in syms:
        if s not in prices:
            continue
        sn = extras[s].get("sector", "")
        sec = secs.get(sn) if sn else None
        jobs.append((s, prices[s], nifty, vix, sec if sec is not None and len(sec) > 100 else None, sn, cfg, start))

    trades, evals, errors = [], 0, {}
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = [ex.submit(_work, j) for j in jobs]
        for k, f in enumerate(as_completed(futs), 1):
            sym, tr, ev, err = f.result()
            for t in tr:
                t["industry"] = extras[sym].get("industry", "")
            trades += tr
            evals += ev
            if err:
                errors[sym] = err
            if k % 50 == 0:
                print(f"  {k}/{len(jobs)} stocks · {len(trades)} trades · {time.time() - t0:.0f}s", flush=True)

    T = bt.trades_frame(trades)
    summary = bt.summarise(T, nifty, a.max_pos)
    os.makedirs(OUT, exist_ok=True)
    T.to_csv(os.path.join(OUT, "trades.csv.gz"), index=False, compression="gzip")
    with open(os.path.join(OUT, "summary.json"), "w") as f:
        json.dump(summary, f, default=str)
    meta = dict(
        generated_utc=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        universe="NIFTY 500 (current constituents)", stocks_tested=len(jobs), stocks_listed=len(syms),
        evaluations=evals, trades=int(len(T)), signal_start=start,
        data_end=str(max(df.index[-1] for df in prices.values()).date()) if prices else "",
        years=a.years, config=bt.config_dict(cfg), errors=errors, runtime_s=round(time.time() - t0),
        source="Yahoo Finance (yfinance) daily OHLCV, NIFTY 50, NSE sector indices, India VIX",
    )
    with open(os.path.join(OUT, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(json.dumps({k: meta[k] for k in ("stocks_tested", "evaluations", "trades", "runtime_s")}), flush=True)
    for g, s in summary.get("groups", {}).items():
        print(f"{g:22s} {s}", flush=True)


if __name__ == "__main__":
    main()
