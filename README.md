# 🎯 Swing Suitability Scanner — NSE

Scans a watchlist of NSE stocks with a **10-check swing scorecard** and narrows it down to
**Suitable now**, **Suitable on trigger** or **Not suitable** for a **+5% move within ~3 months**,
with entry zone, trigger and target for every stock.
The **profit target** (default 5%) and **stop loss** (default off) are sidebar settings, and every
target-dependent check scales with them.

© Dr Shantanu Samanta · Research, not investment advice.

## Files

| File | What it does |
|---|---|
| `app.py` | The Streamlit app (watchlist scan, single-stock view, method page) |
| `swing_engine.py` | The 10 checks, verdict and levels. Contains no Streamlit code, so a FastAPI + React front-end can reuse it |
| `backtest.py` | Walk-forward backtest engine. It replays `swing_engine.analyse()` on data cut at each date, so no future data is used |
| `backtest_ui.py` | Backtest tab: stored NIFTY 500 results and a live single-stock backtest |
| `run_backtest.py` | Full NIFTY 500 backtest job (run weekly by GitHub Actions; writes `backtest/`) |
| `.github/workflows/weekly-backtest.yml` | Sunday 06:47 IST schedule plus a manual "Run workflow" button |
| `nse_mcp.py` | NSE MCP connections (`nse-bhavcopy`, `cm-market`), used for single-company scans only |
| `data_fetch.py` | Yahoo Finance data (NSE prices, NIFTY 50, sector indices, India VIX, results dates) |
| `symbols.py` | Symbol picker: an exact symbol opens directly, otherwise you get a list of probable scrips |
| `nifty500_constituents.csv` | Default watchlist: the NSE NIFTY 500 list (same file as the Forward Matrix app, 8 Dec 2026). Industry sets each stock's sector index |
| `sample_watchlist.csv` | Example upload with the optional `sector_index` and `results_date` columns |
| `requirements.txt` | Python packages |
| `.streamlit/config.toml` | Theme |

No API keys or secrets are needed.

## Deploy (about 5 minutes)

### Step 1: Put the code on GitHub
1. On github.com click **New**, name the repository (for example `swing-scanner`), and click **Create**.
2. Click **uploading an existing file**, drag in every file and the `.streamlit` folder, then click **Commit**.

### Step 2: Deploy on Streamlit Community Cloud
1. Go to share.streamlit.io and click **New app**.
2. Pick the repo, set **Main file path** to `app.py`, and click **Deploy**.
3. Add the new URL to your `streamlit-keep-awake` list so the app doesn't sleep.

## Using it
- **Default watchlist: NIFTY 500.** Optionally filter by industry. A full scan takes about 2–4 minutes and is cached for an hour.
  After each NSE rebalance, replace `nifty500_constituents.csv` with NSE's new file (same columns).
- **Your own list:** paste symbols (`SARDAEN`, `NSE:SARDAEN` and `SARDAEN.NS` all work), or upload a CSV with a
  `symbol` column, or a TradingView watchlist `.txt` export. Optional CSV columns:
  - `sector_index`: for example `NIFTY METAL`. Enables relative strength against the sector.
  - `results_date`: `dd-mm-yyyy`. Overrides Yahoo's date, which can be missing or stale.
- Filter by verdict and minimum passes, download the CSV, and open any stock for its scorecard, levels and chart.
- **Single stock:** type a symbol or company name. NSE's own servers fill missing or lagging sessions,
  flag upcoming dividend/bonus/split ex-dates and show the live price against your levels.
- **Backtest:** the NIFTY 500 results are refreshed weekly by GitHub Actions. You can also backtest any one stock live.
  Rules: entry at the next open; the whole position exits at the target (default +5%); optional daily-close stop
  (default off); a time exit after 30 sessions if the trade isn't up 40% of the target; a 63-session hard exit; and
  0.25% round-trip cost. Results are compared with a trend-only trader and with NIFTY.
  Known limits: today's NIFTY 500 list is used for every year (survivorship bias), and results dates aren't modelled.

## Running locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Settings
| Setting | Default | Effect |
|---|---|---|
| Profit target % | 5 | The whole position exits here. Headroom ≥ target, volatility (1σ 3-month move ≥ target) and base rate (+target within 63 sessions) scale with it |
| Use stop loss | Off | Off: check 5 is n/a and the score is out of 9. On: stop at support, which must be within target ÷ 1.75 (reward:risk ≥ 1.75) and is capped at 1.125 × that |

At a 7% target with the stop on, the stop thresholds (4.0% maximum stop, 4.5% cap, 3.5% ATR) and the base-rate test (+7% before −4%) are the same as the original checklist. Headroom and volatility now key to the single target, not the old 8% top of the band.

## Weekly backtest
The workflow in `.github/workflows/weekly-backtest.yml` runs every Sunday with the default settings (+5% target, no stop)
and commits fresh `backtest/` files. For other settings run `python run_backtest.py --target 7 --stop` locally.
Streamlit Cloud then redeploys automatically. To run it now, open **Actions → Weekly NIFTY 500 backtest → Run workflow**.

## Notes
- Yahoo data can lag by a session. Confirm results dates on the NSE filing.
- For speed, results dates are looked up only for stocks with at least N passes (set N in the sidebar).
- The engine's thresholds sit at the top of `swing_engine.py`.
