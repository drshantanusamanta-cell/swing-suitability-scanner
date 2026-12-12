# Rule-revision experiment — pre-registration

Written 12 Dec 2026, **before** any variant was evaluated. Nothing below is changed after the results are known.

**Amendment, 12 Dec 2026, 09:45 IST, before any experiment result existed:** at the user's request the trade rules
changed to a **single +5% target for the whole position and no stop loss**. Exits and checks below are updated
accordingly; the 13 rules, the split, the selection rule and the success criterion are unchanged in spirit. Results are
judged on **average net % per trade** (R needs a stop).

## Data
- Every weekly evaluation of 497 NIFTY 500 stocks (current list), Dec 2018 – Dec 2026, from `dump_evaluations.py`.
- Point-in-time: the live engine scores each date using only data up to that date.
- Every candidate enters at the **next open**, with the **same exits** as the app's backtest: the whole position at +5%,
  **no stop loss**, a time exit after 30 sessions if not up 2%, and a 63-session hard exit. Round-trip cost is 0.25%.
- One position per stock at a time. Trades with a >30% overnight jump (corporate-action artefacts) are excluded.
- Check 9 is assumed clear in all variants.

## Split
- **Training:** entries before 1 Sep 2023. **Test:** entries from 1 Sep 2023 onward.

## Candidate rules (13)
Score units: pass = 1, borderline = 0.5. Check 5 (stop distance) is n/a with no stop, so it isn't scored.

| ID | Rule |
|---|---|
| A | Trend-only baseline: check 1 passes |
| B | Original "Suitable now" (no-stop version): ≥ 7 of the 9 scored checks pass, including checks 1 and 4 |
| C | Original, relaxed: check 1 passes, ≥ 5 of 9 pass, base rate not failing |
| D | Drop headroom: check 1 passes, ≥ 5 passes among the other 8 scored checks (checks 4 and 5 ignored) |
| E | Trend + Volume (checks 1 and 7 pass) |
| F | Trend + Volume + Market backdrop (checks 1, 7 and 10 pass) |
| G | Trend + Volume + Relative strength (checks 1, 7 and 3 pass) |
| H | Trend + Volume + Momentum (checks 1, 7 and 2 pass) |
| I | Weighted score (volume ×2, headroom ×0, stop ×0, others ×1; max 9) ≥ 5.5, check 1 passes |
| J | Same weighted score ≥ 6.5 |
| K | Same weighted score ≥ 7.5 |
| L | Trend + Volume, headroom **not** passing (price near its ceilings) |
| M | Trend + Volume + Market backdrop, headroom not passing |

## Selection rule (training only)
- Pick the variant with the highest **average net % per trade** among those with **at least 500 training trades**.
- Baseline A is the reference and can't be selected.

## Test (run once)
- Report the selected variant **and every other variant** on the test period: trades, target-hit %, average net %, profit factor,
  worst trade, share of trades losing ≥ 10%, and a bootstrap 90% interval for (variant avg % − baseline avg %).
- Also report a 10-slot portfolio against the baseline and NIFTY 50.

## Success criterion
The selected variant's test average net % must beat the baseline's, and the lower bound of the 90% bootstrap interval for
the difference must be above 0. Otherwise the revision is **not** adopted.
