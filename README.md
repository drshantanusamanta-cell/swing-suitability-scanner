# 🎯 Swing Suitability Scanner — NSE

Scans a watchlist of NSE stocks with a **10-check swing scorecard** and narrows it down to
**Suitable now**, **Suitable on trigger** or **Not suitable** for a **6–8% move within ~3 months**,
with entry zone, trigger, stop, +6% / +8% targets and reward:risk for every stock.

© Dr Shantanu Samanta · Research, not investment advice.

## Files

| File | What it does |
|---|---|
| `app.py` | The Streamlit app (watchlist scan, single-stock view, method page) |
| `swing_engine.py` | The 10 checks, verdict and levels. Contains no Streamlit code, so a FastAPI + React front-end can reuse it |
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
- **Single stock:** type a symbol or company name.

## Running locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Notes
- Yahoo data can lag by a session. Confirm results dates on the NSE filing.
- For speed, results dates are looked up only for stocks with at least N passes (set N in the sidebar).
- The engine's thresholds sit at the top of `swing_engine.py`.
