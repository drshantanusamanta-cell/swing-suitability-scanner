"""
Rule-revision experiment, step 2: apply the pre-registered rules (PREREGISTRATION.md) to evaluations.csv.gz,
select on the training period only, then report every rule on the untouched test period.

    python experiments/analyse_rules.py
© Dr Shantanu Samanta · Research, not investment advice.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CUT = pd.Timestamp("2023-09-01")
MIN_TRAIN = 500
RNG = np.random.default_rng(7)

PASS, BORDER = 2, 1


def _score(d: pd.DataFrame, weights: dict) -> pd.Series:
    sc = 0
    for k, w in weights.items():
        col = d[f"c{k}"]
        sc = sc + w * ((col == PASS) * 1.0 + (col == BORDER) * 0.5)
    return sc


def _passes(d, checks):
    return sum((d[f"c{k}"] == PASS).astype(int) for k in checks)


SCORED9 = [1, 2, 3, 4, 6, 7, 8, 9, 10]                     # check 5 is n/a without a stop
W = {1: 1, 2: 1, 3: 1, 4: 0, 6: 1, 7: 2, 8: 1, 9: 1, 10: 1}  # volume x2, headroom x0

RULES = {
    "A": ("Trend-only baseline", lambda d: d.c1 == PASS),
    "B": ("Original 'Suitable now' (≥7 of 9 incl. 1 & 4)",
          lambda d: (_passes(d, SCORED9) >= 7) & (d.c1 == PASS) & (d.c4 == PASS)),
    "C": ("Original relaxed (trend, ≥5 of 9, base rate not failing)",
          lambda d: (d.c1 == PASS) & (_passes(d, SCORED9) >= 5) & (d.c8 != 0)),
    "D": ("Drop headroom (trend, ≥5 of other 8)",
          lambda d: (d.c1 == PASS) & (_passes(d, [k for k in SCORED9 if k != 4]) >= 5)),
    "E": ("Trend + Volume", lambda d: (d.c1 == PASS) & (d.c7 == PASS)),
    "F": ("Trend + Volume + Backdrop", lambda d: (d.c1 == PASS) & (d.c7 == PASS) & (d.c10 == PASS)),
    "G": ("Trend + Volume + Rel. strength", lambda d: (d.c1 == PASS) & (d.c7 == PASS) & (d.c3 == PASS)),
    "H": ("Trend + Volume + Momentum", lambda d: (d.c1 == PASS) & (d.c7 == PASS) & (d.c2 == PASS)),
    "I": ("Weighted (vol×2, headroom×0) ≥ 5.5", lambda d: (d.c1 == PASS) & (_score(d, W) >= 5.5)),
    "J": ("Weighted (vol×2, headroom×0) ≥ 6.5", lambda d: (d.c1 == PASS) & (_score(d, W) >= 6.5)),
    "K": ("Weighted (vol×2, headroom×0) ≥ 7.5", lambda d: (d.c1 == PASS) & (_score(d, W) >= 7.5)),
    "L": ("Trend + Volume, headroom not passing", lambda d: (d.c1 == PASS) & (d.c7 == PASS) & (d.c4 != PASS)),
    "M": ("Trend + Volume + Backdrop, headroom not passing",
          lambda d: (d.c1 == PASS) & (d.c7 == PASS) & (d.c10 == PASS) & (d.c4 != PASS)),
}


def take_trades(d: pd.DataFrame, mask: pd.Series) -> pd.DataFrame:
    """One position per stock at a time: a signal is taken only after the previous taken trade has exited."""
    sel = d[mask].sort_values(["symbol", "entry_idx"])
    keep = []
    last_sym, busy = None, -1
    for i, sym, e, x in zip(sel.index, sel.symbol.values, sel.entry_idx.values, sel.exit_idx.values):
        if sym != last_sym:
            last_sym, busy = sym, -1
        if e > busy:
            keep.append(i)
            busy = x
    t = sel.loc[keep]
    return t[~t.reason.isin(["open", "excluded"])]


def stats(t: pd.DataFrame) -> dict:
    if t.empty:
        return dict(trades=0)
    w, l = t.ret_pct[t.ret_pct > 0].sum(), -t.ret_pct[t.ret_pct <= 0].sum()
    return dict(trades=int(len(t)), hit=round(t.hit.astype(bool).mean() * 100, 1),
                avg=round(t.ret_pct.mean(), 3), median=round(t.ret_pct.median(), 2),
                pf=round(w / l, 2) if l > 0 else None, worst=round(t.ret_pct.min(), 1),
                loss10=round((t.ret_pct <= -10).mean() * 100, 1), avg_days=round(t.days.mean(), 1),
                avg_dip=round(t.mae_pct.mean(), 1))


def boot_diff(a: pd.Series, b: pd.Series, n: int = 2000) -> tuple[float, float]:
    """90% bootstrap interval for mean(a) - mean(b)."""
    a, b = a.values, b.values
    if len(a) < 20 or len(b) < 20:
        return (np.nan, np.nan)
    diffs = [RNG.choice(a, len(a)).mean() - RNG.choice(b, len(b)).mean() for _ in range(n)]
    return (round(float(np.percentile(diffs, 5)), 3), round(float(np.percentile(diffs, 95)), 3))


def portfolio(t: pd.DataFrame, max_pos: int = 10) -> dict:
    t = t.sort_values(["entry_date", "symbol"])
    import heapq
    eq, openp, curve = 1.0, [], []
    for _, r in t.iterrows():
        while openp and openp[0][0] < r.entry_date:
            d, a, x = heapq.heappop(openp); eq += a * x; curve.append((d, eq))
        if len(openp) < max_pos:
            heapq.heappush(openp, (r.exit_date, eq / max_pos, r.ret_pct / 100))
    while openp:
        d, a, x = heapq.heappop(openp); eq += a * x; curve.append((d, eq))
    if not curve:
        return {}
    s = pd.Series([e for _, e in curve], index=pd.to_datetime([d for d, _ in curve])).groupby(level=0).last()
    s = pd.concat([pd.Series([1.0], index=[t.entry_date.min()]), s]).groupby(level=0).last()
    yrs = max((s.index[-1] - s.index[0]).days / 365.25, 0.1)
    return dict(cagr=round(((s.iloc[-1]) ** (1 / yrs) - 1) * 100, 1), max_dd=round((s / s.cummax() - 1).min() * 100, 1),
                total=round((s.iloc[-1] - 1) * 100, 1))


def main():
    d = pd.read_csv(os.path.join(HERE, "evaluations.csv.gz"))
    d["entry_date"] = pd.to_datetime(d.entry_date); d["exit_date"] = pd.to_datetime(d.exit_date)
    out = {"rows": int(len(d)), "cut": str(CUT.date()), "rules": {}}
    trades = {}
    for k, (name, f) in RULES.items():
        t = take_trades(d, f(d))
        trades[k] = t
        tr, te = t[t.entry_date < CUT], t[t.entry_date >= CUT]
        out["rules"][k] = {"name": name, "train": stats(tr), "test": stats(te)}
    # selection on training only
    cands = {k: v for k, v in out["rules"].items() if k != "A" and v["train"].get("trades", 0) >= MIN_TRAIN}
    chosen = max(cands, key=lambda k: cands[k]["train"]["avg"]) if cands else None
    out["chosen"] = chosen
    base_te = trades["A"][trades["A"].entry_date >= CUT].ret_pct
    for k in RULES:
        te = trades[k][trades[k].entry_date >= CUT].ret_pct
        out["rules"][k]["test_vs_base_90ci"] = boot_diff(te, base_te) if k != "A" else None
    # portfolios on the test period
    for k in ("A", chosen, "B", "C"):
        if k:
            te = trades[k][trades[k].entry_date >= CUT]
            out["rules"][k]["test_portfolio"] = portfolio(te)
    lo, hi = out["rules"][chosen]["test_vs_base_90ci"] if chosen else (np.nan, np.nan)
    out["success"] = bool(chosen and out["rules"][chosen]["test"]["avg"] > out["rules"]["A"]["test"]["avg"] and lo > 0)
    out["n_beat_base_test"] = sum(1 for k, v in out["rules"].items()
                                  if k != "A" and v["test"].get("avg", -99) > out["rules"]["A"]["test"]["avg"])
    with open(os.path.join(HERE, "results.json"), "w") as f:
        json.dump(out, f, indent=1, default=str)
    rows = []
    for k, v in out["rules"].items():
        rows.append({"ID": k, "Rule": v["name"], "Train trades": v["train"].get("trades"), "Train avg %": v["train"].get("avg"),
                     "Train hit %": v["train"].get("hit"), "Test trades": v["test"].get("trades"), "Test avg %": v["test"].get("avg"),
                     "Test hit %": v["test"].get("hit"), "Test PF": v["test"].get("pf"), "Test worst %": v["test"].get("worst"),
                     "Test ≥10% losses %": v["test"].get("loss10"), "Test vs base 90% CI": v.get("test_vs_base_90ci")})
    T = pd.DataFrame(rows)
    T.to_csv(os.path.join(HERE, "results_table.csv"), index=False)
    pd.set_option("display.width", 250)
    print(T.to_string(index=False))
    print("chosen:", chosen, "| success:", out["success"], "| rules beating baseline on test:", out["n_beat_base_test"], "of 12")
    for k in ("A", chosen, "B", "C"):
        if k:
            print("portfolio test", k, out["rules"][k].get("test_portfolio"))


if __name__ == "__main__":
    main()
