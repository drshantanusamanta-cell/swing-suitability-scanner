"""
Swing Suitability Scanner — NSE
Scans a watchlist with the 10-check swing scorecard (+target% move in ~3 months; target and stop loss are settings)
and narrows it down to: Suitable now / Suitable on trigger / Not suitable.

© Dr Shantanu Samanta · Research, not investment advice.
"""
# 1. Imports --------------------------------------------------------------------
from datetime import date, datetime

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import backtest_ui
import data_fetch as dfh
import nse_mcp as nse
import swing_engine as se
import symbols as sym

# 2. Page config ------------------------------------------------------------
st.set_page_config(page_title="Swing Suitability Scanner", page_icon="🎯", layout="wide")

GREEN, AMBER, RED, NAVY, BLUE = "#1e8e3e", "#e8a317", "#d93025", "#1a2b4c", "#1a73e8"
STATUS_BG = {"pass": "#d7f2dd", "borderline": "#fff1c7", "fail": "#fbd9d6", "n/a": "#eceff3"}
STATUS_ICON = {"pass": "✅", "borderline": "⚠️", "fail": "❌", "n/a": "➖"}
VERDICT_COL = {"Suitable now": GREEN, "Suitable on trigger": AMBER, "Not suitable": RED, "Error": "#777"}

SAMPLE = "SARDAEN, GPIL, SHYAMMETL, JINDALSTEL, NTPC, JSWENERGY, TATAPOWER, HAL, BEL, LT, INFY, HDFCBANK, ICICIBANK, SUNPHARMA, TITAN"

st.markdown(f"""
<style>
.vbox {{border-radius:10px;padding:14px 18px;color:white;margin-bottom:8px}}
.small {{font-size:0.85rem;color:#555}}
div[data-testid="stMetricValue"] {{font-size:1.4rem}}
table.sc {{width:100%;border-collapse:collapse;font-size:0.88rem;table-layout:fixed}}
table.sc th {{background:{NAVY};color:white;padding:6px 8px;text-align:left}}
table.sc td {{background:#ffffff;border-bottom:1px solid #d6e6e2;padding:6px 8px;vertical-align:top;word-wrap:break-word}}
</style>""", unsafe_allow_html=True)


# 3. Cached data helpers ------------------------------------------------------
@st.cache_data(ttl=3600, show_spinner=False)
def cached_prices(symbols: tuple) -> dict:
    return dfh.download_prices(list(symbols))


@st.cache_data(ttl=3600, show_spinner=False)
def cached_index(ticker: str) -> pd.Series:
    return dfh.download_index(ticker)


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def cached_events(symbol: str):
    return dfh.get_events(symbol)


@st.cache_data(ttl=24 * 3600, show_spinner=False)
def cached_sector(symbol: str) -> str:
    return dfh.get_yf_sector(symbol)


@st.cache_data(ttl=24 * 3600, show_spinner=False)
def cached_nifty500():
    return dfh.load_constituents()


@st.cache_data(ttl=24 * 3600, show_spinner=False)
def cached_master() -> pd.DataFrame:
    return sym.load_master()


# ---- NSE MCP (single-company scans only; never the watchlist / NIFTY 500 scan) ----
@st.cache_data(ttl=3600, show_spinner=False)
def nse_fill_stock(symbol: str, yf_df):
    return nse.fill_stock(symbol, yf_df)


@st.cache_data(ttl=3600, show_spinner=False)
def nse_fill_index(name: str, yf_s):
    return nse.fill_index(name, yf_s)


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def nse_actions(symbol: str):
    try:
        return nse.upcoming_actions(symbol)
    except Exception:
        return []


@st.cache_data(ttl=60, show_spinner=False)
def nse_quote(symbol: str):
    return nse.live_quote(symbol)


def sector_for(symbol: str):
    """Sector index for one stock: NIFTY 500 industry mapping first, Yahoo sector as fallback."""
    try:
        _, ex = cached_nifty500()
        name = ex.get(symbol, {}).get("sector", "")
    except Exception:
        name = ""
    name = name or cached_sector(symbol)
    return name, (sector_series(name) if name else None)


def single_company(symbol: str):
    """Yahoo first, NSE bhavcopy fills gaps, NSE corporate actions for events, cm-market live quote."""
    sources = ["Yahoo Finance (yfinance): daily OHLCV, NIFTY 50, India VIX, sector index, results date"]
    notes = []
    df, n_stock = nse_fill_stock(symbol, cached_prices((symbol,)).get(symbol))
    nifty, vix = market_context()
    nifty, n1 = nse_fill_index("Nifty 50", nifty if len(nifty) else None)
    vix, n2 = nse_fill_index("India VIX", vix if len(vix) else None)
    notes += n_stock + n1 + n2
    acts = nse_actions(symbol)
    sources.append("NSE MCP nse-bhavcopy: end-of-day bars to fill gaps, split/bonus factors, upcoming corporate actions")
    quote = nse_quote(symbol)
    if quote:
        sources.append("NSE MCP cm-market: live / last traded price")
    return df, nifty, vix, acts, quote, sources, notes


def bt_fill(symbol: str, df, nifty, vix):
    """Gap-filler for the single-stock backtest (NSE bhavcopy appends sessions Yahoo has not published)."""
    df, a = nse_fill_stock(symbol, df)
    nifty, b = nse_fill_index("Nifty 50", nifty if nifty is not None and len(nifty) else None)
    vix, c = nse_fill_index("India VIX", vix if vix is not None and len(vix) else None)
    return df, nifty, vix, a + b + c


def market_context():
    nifty = cached_index(dfh.NIFTY)
    vix = cached_index(dfh.VIX)
    return nifty, vix


def sector_series(name: str):
    t = dfh.SECTOR_INDEX.get((name or "").upper())
    if not t:
        return None
    s = cached_index(t)
    return s if len(s) else None


def parse_upload(file) -> tuple[list[str], dict]:
    """CSV with a 'symbol' column (optional 'sector_index', 'results_date') or a TradingView .txt export."""
    raw = file.read().decode("utf-8", errors="ignore")
    extras = {}
    try:
        df = pd.read_csv(pd.io.common.StringIO(raw))
        cols = {c.lower().strip(): c for c in df.columns}
        key = next((cols[k] for k in ("symbol", "ticker", "nse symbol", "nse code") if k in cols), None)
        if key is not None:
            syms = []
            for _, r in df.iterrows():
                s = dfh.clean_symbol(r[key])
                if not s or s in syms:
                    continue
                syms.append(s)
                ex = {}
                if "sector_index" in cols and pd.notna(r[cols["sector_index"]]):
                    ex["sector"] = str(r[cols["sector_index"]]).upper().strip()
                elif "industry" in cols and pd.notna(r[cols["industry"]]):
                    ind = str(r[cols["industry"]]).strip()
                    ex["sector"] = dfh.INDUSTRY_TO_INDEX.get(ind, "")
                    ex["industry"] = ind
                if "results_date" in cols and pd.notna(r[cols["results_date"]]):
                    try:
                        ex["results"] = pd.to_datetime(r[cols["results_date"]], dayfirst=True).date()
                    except Exception:
                        pass
                extras[s] = ex
            return syms, extras
    except Exception:
        pass
    return dfh.parse_watchlist(raw), extras


def rules() -> se.Rules:
    return st.session_state.get("rules", se.DEFAULT_RULES)


def run_scan(symbols: list[str], extras: dict, auto_sector: bool, fetch_events: bool, event_min_pass: int):
    nifty, vix = market_context()
    if nifty.empty:
        st.error("Could not download NIFTY 50 from Yahoo Finance. Try again in a minute.")
        return []
    prog = st.progress(0.0, text="Downloading 2 years of daily prices…")
    prices = cached_prices(tuple(symbols))
    results = []
    n = len(symbols)
    for i, s in enumerate(symbols, 1):
        prog.progress(i / n, text=f"Scoring {s} ({i}/{n})")
        df = prices.get(s)
        if df is None or df.empty:
            results.append(se.ScanResult(s, False, error="No price data (check symbol / delisted?)"))
            continue
        ex = extras.get(s, {})
        sec_name = ex.get("sector") or (cached_sector(s) if auto_sector else "")
        sec = sector_series(sec_name) if sec_name else None
        gate = st.session_state.get("gate", {})
        r = se.analyse(s, df, nifty, vix, sec, sec_name, results_date=ex.get("results"), rules=rules(), **gate)
        # Phase 2: look up results / ex-div dates only for promising names (saves time on big lists)
        if r.ok and fetch_events and not ex.get("results") and r.passes >= event_min_pass:
            res_d, exd = cached_events(s)
            if res_d or exd:
                r = se.analyse(s, df, nifty, vix, sec, sec_name, results_date=res_d, exdiv_date=exd, rules=rules(), **gate)
        results.append(r)
    prog.empty()
    return results


# 4. UI pieces ------------------------------------------------------------
def style_table(df: pd.DataFrame):
    check_cols = [c for c in df.columns if c[:2].strip(".").isdigit()]

    def cell(v):
        return f"background-color:{STATUS_BG.get(v, '')};text-align:center" if v in STATUS_BG else ""

    def vcell(v):
        c = VERDICT_COL.get(v)
        return f"background-color:{c};color:white;font-weight:600" if c else ""

    sty = df.style.map(cell, subset=check_cols).map(vcell, subset=["Verdict"])
    fmt = {c: (lambda v: f"{STATUS_ICON.get(v, '')} {v}" if isinstance(v, str) else "") for c in check_cols}
    fmt.update({k: f for k, f in {"Close": "{:.2f}", "% below 52WH": "{:+.1f}%", "Stop": "{:.2f}", "Stop %": "{:.1f}",
                                  "Target": "{:.2f}", "R:R": "{:.2f}", "Pass": "{:.0f}", "Border": "{:.0f}",
                                  "Fail": "{:.0f}"}.items() if k in df.columns})
    sty = sty.format(fmt, na_rep="")
    return sty


def verdict_banner(r: se.ScanResult):
    col = VERDICT_COL.get(r.verdict, "#777")
    st.markdown(
        f"<div class='vbox' style='background:{col}'><b style='font-size:1.25rem'>{r.symbol} — {r.verdict}</b>"
        f"<br>Score {r.passes}/{r.n_checks} passed · {r.borderlines} borderline · {r.fails} failed · Confidence {r.confidence}"
        f" · Close ₹{r.close:,.2f} ({r.pct_below_52wh:+.1f}% vs 52W high) · data to {r.last_date}</div>",
        unsafe_allow_html=True)


def _html_table(headers, rows, widths=None, row_bg=None):
    th = "".join(f"<th style='width:{w}'>{h}</th>" if widths else f"<th>{h}</th>"
                 for h, w in zip(headers, widths or [None] * len(headers)))
    body = ""
    for i, r in enumerate(rows):
        tds = ""
        for j, v in enumerate(r):
            bg = row_bg[i][j] if row_bg else ""
            tds += f"<td style='background:{bg}'>{v}</td>" if bg else f"<td>{v}</td>"
        body += f"<tr>{tds}</tr>"
    return (f"<table class='sc'><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table>")


def scorecard(r: se.ScanResult):
    rows, bgs = [], []
    for c in r.checks:
        rows.append([c.num, f"<b>{c.name}</b>", c.value, f"{STATUS_ICON[c.status]}&nbsp;{c.status.title()}", c.reason])
        bgs.append(["", "", "", STATUS_BG[c.status], ""])
    st.markdown(_html_table(["#", "Check", "Value", "Result", "Why it matters"], rows,
                            ["5%", "15%", "37%", "13%", "30%"], bgs), unsafe_allow_html=True)


def levels_table(r: se.ScanResult):
    lv = r.levels
    rows = [
        ["Mode", "<b>Enter now</b>" if lv.mode == "now" else "<b>Wait for trigger</b>"],
        ["Trigger", lv.trigger],
        ["Entry zone", f"₹{lv.entry_low:,.2f} – ₹{lv.entry_high:,.2f}"],
        ["Stop (daily close)", (f"<span style='color:{RED}'>₹{lv.stop:,.2f} ({-lv.stop_pct:.1f}%)</span>"
                                if lv.stop == lv.stop else "None — stop loss is off")],
        [f"Target +{lv.target_pct:g}%", f"<span style='color:{GREEN}'><b>₹{lv.target:,.2f}</b></span> (whole position)"],
        ["Reward : risk", f"{lv.rr:.2f}" if lv.rr == lv.rr else "n/a without a stop"],
        ["Resistance before target", ", ".join(f"₹{x:,.1f}" for x in lv.resist_in_band) or "None"],
        ["Time exit", lv.time_stop],
    ]
    st.markdown(_html_table(["Level", "Value"], rows, ["35%", "65%"]), unsafe_allow_html=True)


def chart(r: se.ScanResult, df: pd.DataFrame):
    d = df.copy()
    for n in (20, 50, 200):
        d[f"d{n}"] = d["close"].rolling(n).mean()
    d["rsi"] = se.rsi(d["close"])
    d = d.iloc[-190:]
    lv = r.levels
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, row_heights=[0.62, 0.18, 0.2], vertical_spacing=0.03)
    fig.add_trace(go.Candlestick(x=d.index, open=d["open"], high=d["high"], low=d["low"], close=d["close"],
                                 name="Price", increasing_line_color=GREEN, decreasing_line_color=RED), 1, 1)
    for n, c in ((20, "#7b61ff"), (50, BLUE), (200, "#333")):
        fig.add_trace(go.Scatter(x=d.index, y=d[f"d{n}"], name=f"{n} DMA", line=dict(width=1.3, color=c)), 1, 1)
    x0, x1 = d.index[-30], d.index[-1] + pd.Timedelta(days=90)
    fig.add_shape(type="rect", x0=d.index[-1], x1=x1, y0=lv.target * 0.998, y1=lv.target * 1.002, fillcolor=GREEN, opacity=0.5, line_width=0, row=1, col=1)
    fig.add_shape(type="rect", x0=x0, x1=x1, y0=lv.entry_low, y1=lv.entry_high, fillcolor=BLUE, opacity=0.25, line_width=0, row=1, col=1)
    if lv.stop == lv.stop:
        fig.add_hline(y=lv.stop, line=dict(color=RED, dash="dash"), annotation_text=f"Stop {lv.stop:.1f}", row=1, col=1)
    fig.add_hline(y=r.metrics["hi52"], line=dict(color="#999", dash="dot"), annotation_text="52W high", row=1, col=1)
    if lv.trigger_price:
        fig.add_hline(y=lv.trigger_price, line=dict(color=AMBER, width=2), annotation_text=f"Trigger {lv.trigger_price:.1f}", row=1, col=1)
    fig.add_annotation(x=x1, y=lv.target, text=f"Target +{lv.target_pct:g}%", showarrow=False, xanchor="right", yanchor="bottom",
                       font=dict(color=GREEN), row=1, col=1)
    fig.add_trace(go.Bar(x=d.index, y=d["volume"], name="Volume", marker_color="#9db4d6"), 2, 1)
    fig.add_trace(go.Scatter(x=d.index, y=d["rsi"], name="RSI 14", line=dict(color="#7b61ff")), 3, 1)
    for y, c in ((70, RED), (50, "#999"), (45, AMBER)):
        fig.add_hline(y=y, line=dict(color=c, width=0.8, dash="dot"), row=3, col=1)
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#f3fbf9", height=640, xaxis_rangeslider_visible=False, margin=dict(l=10, r=10, t=30, b=10),
                      legend=dict(orientation="h", y=1.04), title=f"{r.symbol} — 9 months daily, next ~3 months shaded")
    fig.update_xaxes(range=[d.index[0], x1])
    st.plotly_chart(fig, width="stretch")


def live_strip(r: se.ScanResult, quote: dict):
    lv = r.levels
    ltp = quote["ltp"]
    parts = [f"<b>{'Live' if nse.market_open() else 'Last traded'} ₹{ltp:,.2f}</b>"
             f" ({(quote.get('pct') or 0):+.2f}%) · NSE {quote.get('time', '')}"]
    if lv.trigger_price:
        parts.append(f"vs trigger {lv.trigger_price:,.1f}: {(ltp / lv.trigger_price - 1) * 100:+.1f}%")
    parts.append(f"vs entry zone {lv.entry_low:,.1f}–{lv.entry_high:,.1f}")
    if lv.stop == lv.stop:
        parts.append(f"vs stop {lv.stop:,.1f}: {(ltp / lv.stop - 1) * 100:+.1f}%")
    parts.append(f"vs target {lv.target:,.1f}: {(ltp / lv.target - 1) * 100:+.1f}%")
    st.markdown(f"<div style='background:#e8f0fe;border-left:5px solid {BLUE};padding:8px 12px;border-radius:6px;"
                f"margin-bottom:8px'>📡 " + " · ".join(parts) +
                "<br><span class='small'>Checks use daily closes; the live price is for monitoring the levels.</span></div>",
                unsafe_allow_html=True)


def detail_view(r: se.ScanResult, df: pd.DataFrame, quote=None, sources=None, notes=None, actions=None):
    if not r.ok:
        st.error(f"{r.symbol}: {r.error}")
        return
    verdict_banner(r)
    if quote:
        live_strip(r, quote)
    if actions:
        st.warning("Upcoming corporate actions (NSE): " + "; ".join(f"{a['exDate']} — {a.get('purpose', '')}" for a in actions))
    c1, c2 = st.columns([3, 2])
    with c1:
        st.subheader("Scorecard — 10 checks")
        scorecard(r)
    with c2:
        st.subheader("Swing levels")
        levels_table(r)
        st.subheader("What would change the verdict")
        for x in r.change_conditions:
            st.markdown(f"- {x}")
    chart(r, df)
    if sources:
        with st.expander("Data sources for this scan"):
            for x in sources:
                st.markdown(f"- {x}")
            for x in notes or []:
                st.markdown(f"- ℹ️ {x}")


# 5. Main ----------------------------------------------------------------
def main():
    st.title("🎯 Swing Suitability Scanner — NSE")
    ru = rules()
    st.caption(f"Ten evidence checks for a **+{ru.target:g}% swing within ~3 months** "
               f"({'stop loss on' if ru.use_stop else 'no stop loss'} — change in the sidebar). Scans a watchlist and narrows it to "
               "**Suitable now**, **Suitable on trigger** or **Not suitable**, with entry, stop, target and reward:risk.")

    with st.sidebar:
        st.header("⚙️ Settings")
        st.markdown("**Trade settings**")
        tgt = st.number_input("Profit target %", 2.0, 15.0, 5.0, 0.5,
                              help="The whole position exits here. Headroom, volatility and base-rate checks scale with it.")
        use_stop = st.toggle("Use stop loss", value=False,
                             help="Off: trades exit only at the target, at the 30-session time exit (if not up 40% of the target) "
                                  "or after 63 sessions. On: daily-close stop at support, reward:risk ≥ 1.75 required (check 5).")
        st.session_state["rules"] = se.Rules(float(tgt), bool(use_stop))
        if not use_stop:
            st.caption("⚠️ Without a stop, single trades can lose 20–30%+ before the time exit — see the Backtest tab.")
        st.divider()
        fetch_events = st.toggle("Look up results / ex-div dates", value=True,
                                 help="Only for stocks scoring at least the minimum below, to keep big scans fast.")
        event_min = st.slider("…for stocks with at least N passes", 0, 10, 4)
        auto_sector = st.toggle("Auto-detect sector index (slower)", value=False,
                                help="Uses Yahoo's sector to pick an NSE sector index for relative strength. "
                                     "Or supply a 'sector_index' column in your CSV.")
        st.divider()
        st.markdown("**Base-rate gate (check 8)**")
        base_pass = st.slider("Pass if hit-rate ≥", 30, 80, 55, 5, format="%d%%") / 100
        base_caution = st.slider("Fail if hit-rate <", 20, 60, 40, 5, format="%d%%") / 100
        base_blocks = st.toggle("Weak base rate blocks 'on trigger'", value=True,
                                help="Your checklist treats a weak base rate as 'Not suitable'. Turn off to still see trigger setups.")
        st.session_state["gate"] = dict(base_pass=base_pass, base_caution=min(base_caution, base_pass), base_blocks=base_blocks)
        st.divider()
        st.markdown("**Market backdrop**")
        try:
            nifty, vix = market_context()
            if len(nifty) > 50:
                n50 = nifty.rolling(50).mean().iloc[-1]
                st.metric("NIFTY 50", f"{nifty.iloc[-1]:,.0f}", f"{(nifty.iloc[-1]/n50-1)*100:+.1f}% vs 50 DMA")
            if len(vix):
                st.metric("India VIX", f"{vix.iloc[-1]:.2f}")
        except Exception:
            st.caption("Backdrop unavailable right now.")

    tab_scan, tab_one, tab_bt, tab_help = st.tabs(["🔎 Watchlist scan", "📈 Single stock", "🧪 Backtest", "ℹ️ Method"])

    # ---- Watchlist scan ----
    with tab_scan:
        try:
            n500_syms, n500_extras = cached_nifty500()
        except Exception as e:
            n500_syms, n500_extras = [], {}
            st.warning(f"NIFTY 500 list not found ({e}). Paste or upload a watchlist instead.")
        source = st.radio("Watchlist", ["NIFTY 500 (default)", "Paste symbols", "Upload file"], horizontal=True,
                          index=0 if n500_syms else 1)
        text, up = "", None
        if source.startswith("NIFTY 500"):
            inds = sorted({v["industry"] for v in n500_extras.values() if v.get("industry")})
            pick_inds = st.multiselect(f"Industries ({len(n500_syms)} stocks in the list — leave empty to scan all)", inds)
            st.caption("Full NIFTY 500 scan takes about 2–4 minutes on Streamlit Cloud; results are cached for an hour.")
        elif source == "Paste symbols":
            text = st.text_area("Symbols (comma / new line; `NSE:XXX` and `.NS` accepted)", SAMPLE, height=110)
        else:
            up = st.file_uploader("CSV with a `symbol` column (NSE index files with `Symbol, Industry` work too), "
                                  "or a TradingView .txt export", type=["csv", "txt"])
            st.caption("Optional CSV columns: `sector_index` (e.g. NIFTY METAL) or `Industry`, `results_date` (dd-mm-yyyy).")
        if st.button("🚀 Scan watchlist", type="primary"):
            if source.startswith("NIFTY 500"):
                symbols = [s_ for s_ in n500_syms if not pick_inds or n500_extras[s_]["industry"] in pick_inds]
                extras = {s_: dict(n500_extras[s_]) for s_ in symbols}
            elif source == "Upload file":
                symbols, extras = parse_upload(up) if up is not None else ([], {})
            else:
                symbols, extras = dfh.parse_watchlist(text), {}
            if not symbols:
                st.error("No valid symbols found.")
            else:
                with st.spinner(f"Scanning {len(symbols)} stocks…"):
                    try:
                        st.session_state["scan_symbols"] = tuple(symbols)
                        st.session_state["scan_extras"] = extras
                        st.session_state["results"] = run_scan(symbols, extras, auto_sector, fetch_events, event_min)
                        st.session_state["scan_time"] = datetime.now().strftime("%d %b %Y %H:%M")
                    except Exception as e:
                        st.error(f"Scan failed: {e}")

        results = st.session_state.get("results")
        if results:
            ok = [r for r in results if r.ok]
            counts = {v: sum(r.verdict == v for r in ok) for v in VERDICT_COL if v != "Error"}
            m = st.columns(4)
            m[0].metric("Scanned", len(results))
            m[1].metric("🟢 Suitable now", counts["Suitable now"])
            m[2].metric("🟡 On trigger", counts["Suitable on trigger"])
            m[3].metric("🔴 Not suitable", counts["Not suitable"])
            st.success(f"Scan complete · {st.session_state.get('scan_time', '')} · "
                       f"{counts['Suitable now'] + counts['Suitable on trigger']} shortlisted")

            shortlisted = counts["Suitable now"] + counts["Suitable on trigger"]
            if not shortlisted:
                st.info("No stock qualifies right now — showing everything ranked by passes, so near-misses are on top.")
            f1, f2 = st.columns([2, 1])
            default = ["Suitable now", "Suitable on trigger"] if shortlisted else \
                ["Suitable now", "Suitable on trigger", "Not suitable", "Error"]
            show = f1.multiselect("Show verdicts", ["Suitable now", "Suitable on trigger", "Not suitable", "Error"],
                                  default=default)
            min_score = f2.slider("Minimum passes", 0, 10, 0)
            table = pd.DataFrame([r.row() for r in results])
            ex_all = st.session_state.get("scan_extras", {})
            if any(v.get("industry") for v in ex_all.values()):
                table.insert(1, "Industry", table["Symbol"].map(lambda x: ex_all.get(x, {}).get("industry", "")))
            order = {"Suitable now": 0, "Suitable on trigger": 1, "Not suitable": 2, "Error": 3}
            table["_o"] = table["Verdict"].map(order)
            table = table.sort_values(["_o", "Pass", "Border"], ascending=[True, False, False]).drop(columns="_o")
            view = table[table["Verdict"].isin(show) & (table["Pass"].fillna(0) >= min_score)]
            if view.empty:
                st.info("Nothing matches these filters — widen the verdict filter to see all stocks.")
            else:
                st.dataframe(style_table(view), hide_index=True, width="stretch", height=min(600, 40 + 35 * len(view)))
            st.download_button("⬇️ Download results (CSV)", table.to_csv(index=False).encode(),
                               f"swing_scan_{date.today():%Y%m%d}.csv", "text/csv")

            st.divider()
            pick_list = [r.symbol for r in sorted(ok, key=lambda r: (order[r.verdict], -r.passes))]
            if pick_list:
                pick = st.selectbox("Open a stock from the scan", pick_list)
                r = next(x for x in ok if x.symbol == pick)
                prices = cached_prices(st.session_state.get("scan_symbols", (pick,)))
                detail_view(r, prices.get(pick))

    # ---- Single stock ----
    with tab_one:
        q = st.text_input("NSE symbol or company name", placeholder="e.g. SARDAEN or Sarda Energy")
        chosen = None
        if q:
            master = cached_master()
            exact, cands = sym.resolve(q, master)
            if exact:
                chosen = exact
            elif cands:
                opts = [f"{s} — {n}" for s, n in cands]
                sel = st.selectbox("Did you mean…", opts)
                chosen = sel.split(" — ")[0]
            else:
                st.warning("No matching NSE scrip found.")
        if chosen:
            with st.spinner(f"Analysing {chosen}…"):
                df, nifty, vix, acts, quote, sources, notes = single_company(chosen)
                if df is None or df.empty:
                    st.error(f"No price data for {chosen} from Yahoo or NSE.")
                else:
                    sec_name, sec = sector_for(chosen)
                    res_d, exd = cached_events(chosen)
                    if acts:
                        exd = min(date.fromisoformat(a["exDate"]) for a in acts)
                    r = se.analyse(chosen, df, nifty, vix, sec, sec_name, res_d, exd,
                                   rules=rules(), **st.session_state.get("gate", {}))
                    detail_view(r, df, quote, sources, notes, acts)

    # ---- Backtest ----
    with tab_bt:
        backtest_ui.render(lambda q_: sym.resolve(q_, cached_master()), sector_for, bt_fill)

    # ---- Method ----
    with tab_help:
        ru = rules()
        st.markdown("""
### The 10 checks (current settings: {lbl})
| # | Check | Supportive for a +{T:g}% swing |
|---|---|---|
| 1 | **Trend** | Close > 50 DMA > 200 DMA, 50 DMA rising |
| 2 | **Momentum** | RSI(14) 50–68 (>68 extended, <45 weak) |
| 3 | **Relative strength** | 3-month return beats NIFTY (and sector index), lead widening |
| 4 | **Headroom** | ≥ {T:g}% to the nearest ceiling (swing highs, falling DMAs, 52W high) or a fresh 52W breakout on volume |
| 5 | **Stop distance** | {c5} |
| 6 | **Volatility fit** | {c6} |
| 7 | **Volume** | Up-day volume > down-day volume (20 sessions) |
| 8 | **Base rate** | In 2 years, ≥ 55% of trend sessions hit +{T:g}%{c8} within 63 sessions |
| 9 | **Event risk** | No results inside the first 3 weeks |
| 10 | **Market backdrop** | NIFTY above its 50 DMA; India VIX < 20 and not spiking |

**Verdict** — *Suitable now*: ≥ 70% of the scored checks pass, including {core} ·
*Suitable on trigger*: trend passes, ≥ 50% pass, base rate not failing — wait for the stated trigger ·
*Not suitable*: everything else. {na}

**Levels** are arithmetic from past prices: entry zone, trigger, {lvl_stop}one target at +{T:g}% for the whole position,
and a time exit (not up {tg:.1f}% after 30 sessions) with a hard exit at 63 sessions.

**Data sources**
- **Yahoo Finance** (yfinance): NSE daily OHLCV, NIFTY 50, NSE sector indices, India VIX, results/ex-dividend calendar — all scans.
- **NSE MCP `nse-bhavcopy`** — *single-company scans only*: fills missing or lagging sessions (split/bonus-adjusted with NSE's factors),
  NIFTY 50 / India VIX gaps, and upcoming corporate actions (dividend, bonus, split ex-dates).
- **NSE MCP `cm-market`** — *single-company scans only*: live / last traded price shown against the levels.
- The watchlist / NIFTY 500 scan and the weekly backtest use Yahoo only (speed and consistency).

Results dates from Yahoo can be missing or stale — always confirm on the NSE filing.
""".format(
            lbl=ru.label(), T=ru.target, tg=ru.time_gain,
            c5=(f"Logical support ≤ {ru.max_stop:.1f}% away (reward:risk ≥ 1.75) but outside 1.5×ATR noise"
                if ru.use_stop else "Not scored — stop loss is off"),
            c6=(f"1σ 3-month move ≥ {ru.target:g}% and ATR ≤ {ru.atr_max:.1f}%" if ru.use_stop
                else f"1σ 3-month move ≥ {ru.target:g}%"),
            c8=(f" before −{ru.max_stop:.1f}%" if ru.use_stop else ""),
            core=("checks 1, 4 and 5" if ru.use_stop else "checks 1 and 4"),
            na=("" if ru.use_stop else "With the stop off, check 5 is shown as n/a and the score is out of 9."),
            lvl_stop=(f"stop (daily close, capped at {ru.stop_cap:.1f}%), " if ru.use_stop else "no stop loss, ")))

    st.divider()
    st.caption("© Dr Shantanu Samanta · Research, not investment advice. I am not a SEBI-registered advisor. "
               "Swing levels are arithmetic from past prices, not recommendations; past hit rates do not guarantee future results.")


if __name__ == "__main__":
    main()
