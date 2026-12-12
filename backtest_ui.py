"""
Streamlit UI for the Backtest tab: stored NIFTY 500 results + live single-stock backtest.
© Dr Shantanu Samanta · Research, not investment advice.
"""
from __future__ import annotations

import json
import os

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import backtest as bt

HERE = os.path.dirname(os.path.abspath(__file__))
BT_DIR = os.path.join(HERE, "backtest")
GREEN, AMBER, RED, NAVY, BLUE, GREY = "#1e8e3e", "#e8a317", "#d93025", "#1a2b4c", "#1a73e8", "#6b7685"

COLS = [("trades", "Trades", "{:.0f}"), ("hit", "Hit target %", "{:.1f}"), ("win_rate", "Win %", "{:.1f}"),
        ("avg_ret", "Avg net %", "{:+.2f}"), ("median_ret", "Median %", "{:+.2f}"), ("avg_r", "Avg R", "{:+.2f}"),
        ("profit_factor", "Profit factor", "{:.2f}"), ("avg_days", "Avg days", "{:.1f}"),
        ("stop_rate", "Stop/time exits %", "{:.1f}"), ("avg_mae", "Avg worst dip %", "{:+.1f}"),
        ("loss_10", "Lost ≥10 % (share)", "{:.1f}"), ("worst", "Worst %", "{:+.1f}")]


@st.cache_data(show_spinner=False)
def _load(mtime: float):
    with open(os.path.join(BT_DIR, "summary.json")) as f:
        summary = json.load(f)
    with open(os.path.join(BT_DIR, "meta.json")) as f:
        meta = json.load(f)
    trades = pd.read_csv(os.path.join(BT_DIR, "trades.csv.gz"))
    return summary, meta, trades


def _stats_table(rows: dict) -> None:
    data = []
    for name, s in rows.items():
        r = {"Group": name}
        for k, label, fmt in COLS:
            v = s.get(k) if s else None
            r[label] = fmt.format(v) if isinstance(v, (int, float)) and v is not None else "–"
        data.append(r)
    df = pd.DataFrame(data)

    def col_r(v):
        try:
            x = float(v)
            return f"color:{GREEN if x > 0 else RED};font-weight:600"
        except Exception:
            return ""
    st.dataframe(df.style.map(col_r, subset=["Avg R", "Avg net %"]), hide_index=True, width="stretch")



def _verdict_text(g: dict) -> tuple[str, str]:
    sig, base = g.get("Signals combined", {}), g.get("Trend-only baseline", {})
    if not sig.get("trades"):
        return "No signal trades in the test window.", GREY
    sr, br = sig.get("avg_ret", 0), base.get("avg_ret", 0)   # % per trade after costs
    pf = sig.get("profit_factor") or 0
    edge = sr - br
    if sr > 0.4 and pf >= 1.2 and edge > 0.2:
        txt, col = "The checklist adds a positive edge over a plain trend-follower after costs.", GREEN
    elif sr > 0 and edge > 0:
        txt, col = "Small positive edge after costs: better than the trend-only baseline, but thin.", AMBER
    elif edge > 0:
        txt, col = "Better than the trend-only baseline, but still loses money after costs on these exits.", AMBER
    else:
        txt, col = "No edge: the checklist did not beat a plain trend-follower after costs in this test.", RED
    detail = (f" Signals: {sig['trades']} trades, avg {sr:+.2f}% per trade, target hit {sig.get('hit')}%, profit factor "
              f"{pf}, worst {sig.get('worst')}%. Trend-only baseline: {base.get('trades')} trades, avg {br:+.2f}%.")
    return txt + detail, col


def stored_results():
    if not os.path.exists(os.path.join(BT_DIR, "summary.json")):
        st.info("No stored NIFTY 500 backtest yet. Run `python run_backtest.py` or the weekly GitHub Action.")
        return
    mtime = os.path.getmtime(os.path.join(BT_DIR, "summary.json"))
    summary, meta, trades = _load(mtime)
    g = summary.get("groups", {})
    cfg_ = meta.get("config", {})
    stored = (float(cfg_.get("target", 5.0)), bool(cfg_.get("use_stop", False)))
    ru = st.session_state.get("rules")
    st.markdown(f"**Settings of this stored run:** +{stored[0]:g}% target, {'stop loss on' if stored[1] else 'no stop loss'}.")
    if ru is not None and (ru.target, ru.use_stop) != stored:
        st.warning("Your sidebar settings differ from this stored run. The single-stock backtest uses your sidebar settings; "
                   "rerun `python run_backtest.py --target X [--stop]` to refresh the NIFTY 500 results for other settings.")
    st.caption(f"Universe: {meta.get('universe')} · {meta.get('stocks_tested')} stocks · "
               f"{meta.get('evaluations'):,} weekly evaluations · {meta.get('trades'):,} trades · signals from "
               f"{meta.get('signal_start')} to {meta.get('data_end')} · generated {meta.get('generated_utc')} "
               f"· runtime {meta.get('runtime_s', 0) // 60} min")

    n_ex = int(trades["exit_reason"].astype(str).str.startswith("excluded").sum())
    if n_ex:
        st.caption(f"{n_ex} trades excluded from all statistics: a >30% overnight jump while holding — almost always an "
                   "unadjusted split, bonus or demerger in the price feed (they stay in the trade log, marked 'excluded').")
    txt, col = _verdict_text(g)
    st.markdown(f"<div style='border-left:5px solid {col};background:#f3fbf9;padding:10px 14px;border-radius:6px'>"
                f"<b>Bottom line</b>: {txt}</div>", unsafe_allow_html=True)

    st.subheader("1. Headline results (per trade, after costs)")
    _stats_table(g)
    st.caption("Avg net % = average return per trade after costs (the main yardstick). Avg R = return ÷ initial risk, "
               "only when the stop loss is on. Avg worst dip = how far, on average, trades fell below entry before exiting. "
               "Lost ≥10 % = share of trades that lost 10% or more.")

    st.subheader("2. Portfolio view vs NIFTY 50")
    curves = summary.get("curves", {})
    fig = go.Figure()
    for name, c in (("Signals", BLUE), ("Trend-only baseline", AMBER), ("NIFTY 50", GREY)):
        cv = curves.get(name)
        if cv:
            s = pd.Series(cv); s.index = pd.to_datetime(s.index)
            fig.add_trace(go.Scatter(x=s.index, y=s.values, name=name, line=dict(color=c, width=2 if name != "NIFTY 50" else 1.5)))
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#f3fbf9", height=380, margin=dict(l=10, r=10, t=20, b=10), yaxis_title="Growth of 1",
                      legend=dict(orientation="h", y=1.08))
    st.plotly_chart(fig, width="stretch")
    pf = summary.get("portfolio", {})
    st.dataframe(pd.DataFrame([{"Strategy": k, "CAGR %": v.get("cagr"), "Max drawdown %": v.get("max_dd"),
                                "Total %": v.get("total")} for k, v in pf.items()]), hide_index=True, width="stretch")
    st.caption(f"Up to {summary.get('max_pos', 10)} positions at a time, equal slots, compounding at exits. "
               "Signals are rare, so much of the capital sits idle — compare per-trade R first, CAGR second.")

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("3. By setup type")
        _stats_table(summary.get("by_setup", {}))
    with c2:
        st.subheader("4. Earlier vs recent period")
        rows = {}
        for k, v in summary.get("periods", {}).items():
            rows[f"{k} · signals"] = v["signals"]; rows[f"{k} · baseline"] = v["baseline"]
        _stats_table(rows)
        st.caption("If the edge holds in both halves it is less likely to be luck or a single market phase.")

    st.subheader("5. Year by year")
    yr = []
    for y, v in summary.get("by_year", {}).items():
        s, b = v["signals"], v["baseline"]
        yr.append({"Year": y, "Signal trades": s.get("trades", 0), "Signal avg %": s.get("avg_ret"), "Signal hit %": s.get("hit"),
                   "Baseline trades": b.get("trades", 0), "Baseline avg %": b.get("avg_ret"), "Baseline hit %": b.get("hit")})
    ydf = pd.DataFrame(yr)
    if not ydf.empty:
        st.dataframe(ydf.style.map(lambda v: f"color:{GREEN if v > 0 else RED}" if isinstance(v, (int, float)) and pd.notna(v) else "",
                                   subset=["Signal avg %", "Baseline avg %"]).format(precision=2, na_rep="–"),
                     hide_index=True, width="stretch")

    st.subheader("6. Market regime at signal")
    rows = {}
    for k, v in summary.get("by_regime", {}).items():
        rows[f"{k} · signals"] = v["signals"]; rows[f"{k} · baseline"] = v["baseline"]
    _stats_table(rows)

    st.subheader("7. Which checks actually help?")
    att = summary.get("attribution", {})
    if att:
        names = list(att)
        pr = [att[n].get("pass_avg_ret") for n in names]; orr = [att[n].get("other_avg_ret") for n in names]
        fig = go.Figure()
        fig.add_trace(go.Bar(y=names, x=pr, name="Check passed", orientation="h", marker_color=GREEN))
        fig.add_trace(go.Bar(y=names, x=orr, name="Borderline / failed", orientation="h", marker_color=RED))
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#f3fbf9", barmode="group", height=420, margin=dict(l=10, r=10, t=20, b=10), xaxis_title="Average net % per trade",
                          yaxis=dict(autorange="reversed"), legend=dict(orientation="h", y=1.06))
        st.plotly_chart(fig, width="stretch")
        st.caption("Measured on every trend-only baseline trade (all of which pass check 1). A check earns its place "
                   "when trades that passed it did better than trades that did not. Check 9 is not modelled in the backtest.")

    st.subheader("8. Trade log")
    f1, f2, f3 = st.columns(3)
    book = f1.selectbox("Book", ["Signals", "Trend-only baseline", "All"])
    setups = sorted(trades["setup"].dropna().unique())
    pick = f2.multiselect("Setup", setups)
    symq = f3.text_input("Symbol contains").strip().upper()
    t = trades.copy()
    if book == "Signals":
        t = t[t.book == "signal"]
    elif book == "Trend-only baseline":
        t = t[t.book == "baseline"]
    if pick:
        t = t[t.setup.isin(pick)]
    if symq:
        t = t[t.symbol.str.contains(symq, regex=False)]
    show = ["symbol", "industry", "setup", "passes", "signal_date", "entry_date", "entry", "stop", "risk_pct",
            "exit_date", "exit", "exit_reason", "days", "ret_pct", "mae_pct", "r_mult", "regime"]
    show = [c for c in show if c in t.columns]
    st.dataframe(t[show].sort_values("entry_date", ascending=False).head(2000), hide_index=True, width="stretch", height=420)
    st.download_button("⬇️ Download trade log (CSV)", t[show].to_csv(index=False).encode(), "backtest_trades.csv", "text/csv")

    with st.expander("Method, rules and known limits"):
        cfg = meta.get("config", {})
        st.markdown(f"""
**Point-in-time**: every week the *same* scoring code as the live scanner is run on prices up to that day only.
A no-look-ahead test (results identical when future data is removed) is part of the build checks.

**Entries** — *Suitable now*: next session's open, skipped if it opens more than {cfg.get('max_chase_pct')}% above the entry zone.
*On trigger*: the trigger is watched daily for {cfg.get('trigger_window')} sessions (breakout close on volume, pullback to the
20 DMA that holds with a green day, or a close above the 50 DMA with it rising); entry at the next open; cancelled if price closes below the stop.

**Exits** — the whole position at +{cfg.get('target', 5)}% (limit fill; gap-ups fill at the open);
{"daily-close stop at support, exit next open" if cfg.get('use_stop') else "no stop loss"};
time exit after {cfg.get('time_stop_days')} sessions if not up {0.4 * float(cfg.get('target', 5)):.1f}%; hard exit after {cfg.get('horizon')} sessions.
One position per stock at a time. Round-trip cost {cfg.get('cost_pct')}%.

**Baseline** — a plain trend-follower: same dates, enters whenever check 1 passes, same exits. The checklist is only useful if it beats this.

**Without a stop loss** individual trades can fall a long way before the time or hard exit — watch *Avg worst dip*, *Lost ≥10 %* and *Worst %*.

**Limits** — (1) Survivorship bias: today's NIFTY 500 list is used for all years, so stocks that fell out of the index are missing;
results are likely *better* than reality. (2) Check 9 (results dates) is assumed clear because historical results dates are patchy.
(3) Yahoo data can contain occasional bad prints and unadjusted corporate actions; trades with a >30% overnight jump are excluded. (4) Past results do not guarantee future results.
""")


# ----------------------------------------------------------------------------
@st.cache_data(ttl=6 * 3600, show_spinner=False)
def _long_history(symbol: str, years: int):
    import data_fetch as dfh
    period = f"{years + 3}y"
    p = dfh.download_prices([symbol], period=period)
    return p.get(symbol), dfh.download_index(dfh.NIFTY, period), dfh.download_index(dfh.VIX, period)


def single_stock(resolve_fn, sector_for, fill_fn=None):
    st.markdown("Runs the same walk-forward backtest on one stock, live (about 5–15 seconds).")
    c1, c2, c3 = st.columns([3, 1, 1])
    q = c1.text_input("NSE symbol or company name", key="bt_q", placeholder="e.g. HAL")
    years = c2.slider("Years", 3, 10, 8, key="bt_years")
    cost = c3.number_input("Round-trip cost %", 0.0, 1.0, 0.25, 0.05, key="bt_cost")
    chosen = None
    if q:
        exact, cands = resolve_fn(q)
        if exact:
            chosen = exact
        elif cands:
            chosen = st.selectbox("Did you mean…", [f"{s} — {n}" for s, n in cands], key="bt_pick").split(" — ")[0]
        else:
            st.warning("No matching NSE scrip found.")
    if not chosen:
        return
    with st.spinner(f"Backtesting {chosen} over {years} years…"):
        df, nifty, vix = _long_history(chosen, years)
        notes = []
        if fill_fn is not None:
            df, nifty, vix, notes = fill_fn(chosen, df, nifty, vix)
        if df is None or df.empty:
            st.error(f"No price data for {chosen}.")
            return
        sec_name, sec = sector_for(chosen)
        ru = st.session_state.get("rules")
        extra = dict(target=ru.target, use_stop=ru.use_stop) if ru is not None else {}
        cfg = bt.BTConfig(cost_pct=cost, **extra, **{k: v for k, v in st.session_state.get("gate", {}).items()})
        start = (pd.Timestamp.today() - pd.DateOffset(years=years)).strftime("%Y-%m-%d")
        trades, evals = bt.simulate_stock(chosen, df, nifty, vix, sec, sec_name, cfg, start)
        T = bt.trades_frame(trades)
    if T.empty:
        st.info(f"{chosen}: no trades in {evals} evaluations.")
        return
    sig, base = T[T.book == "signal"], T[T.book == "baseline"]
    st.success(f"{chosen}: {evals} weekly evaluations · {len(sig)} signal trades · {len(base)} trend-only trades "
               f"· {cfg.rules.label()}")
    if notes:
        st.caption("Data: Yahoo Finance; NSE MCP nse-bhavcopy — " + "; ".join(notes))
    _stats_table({"Signals combined": bt.stats(sig), "Suitable now": bt.stats(sig[sig.setup == "Suitable now"]),
                  "On trigger (all)": bt.stats(sig[sig.setup != "Suitable now"]), "Trend-only baseline": bt.stats(base)})

    d = df[df.index >= pd.Timestamp(start)]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=d.index, y=d["close"], name="Close", line=dict(color=NAVY, width=1.2)))
    for _, tr in sig.iterrows():
        win = tr.ret_pct > 0
        fig.add_trace(go.Scatter(x=[pd.Timestamp(tr.entry_date), pd.Timestamp(tr.exit_date)], y=[tr.entry, tr.exit],
                                 mode="lines+markers", line=dict(color=GREEN if win else RED, width=3),
                                 marker=dict(size=[9, 7], symbol=["triangle-up", "x"]), showlegend=False,
                                 hovertext=f"{tr.setup}: {tr.ret_pct:+.1f}% ({tr.exit_reason})"))
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#f3fbf9", height=420, margin=dict(l=10, r=10, t=30, b=10),
                      title=f"{chosen} — signal trades (green = gain, red = loss; ▲ entry, ✕ exit)")
    st.plotly_chart(fig, width="stretch")
    show = ["setup", "passes", "signal_date", "entry_date", "entry", "stop", "exit_date", "exit", "exit_reason",
            "days", "ret_pct", "mae_pct", "r_mult", "regime"]
    st.dataframe(sig[show].sort_values("entry_date", ascending=False), hide_index=True, width="stretch")
    st.download_button("⬇️ Download all trades (CSV)", T.to_csv(index=False).encode(), f"{chosen}_backtest.csv", "text/csv")


def render(resolve_fn, sector_for, fill_fn=None):
    st.markdown("Tests the checklist on history: would its **Suitable now** and **on trigger** setups have made money, "
                "after costs, compared with a plain trend-follower and with NIFTY?")
    a, b = st.tabs(["📚 NIFTY 500 backtest (weekly)", "🔬 Backtest one stock (live)"])
    with a:
        stored_results()
    with b:
        single_stock(resolve_fn, sector_for, fill_fn)
