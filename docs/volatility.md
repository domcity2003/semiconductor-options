# Can chip peers improve forecasts of implied volatility?

This study measures whether options in other semiconductor names help forecast the change in a stock's options-implied volatility by the next available archive snapshot. A risk desk can use the result to judge whether a sector input earns a place in an end-of-day volatility forecast.

## Data and measurement

The universe is NVDA, AMD, AVGO and MU. The broad-market comparison is VXN, Cboe's Nasdaq-100 volatility index. The downloader pins the options archive to a DoltHub revision, caches results by month, and hashes the options and benchmark inputs in the output report. The raw source files stay local. [Options archive](https://www.dolthub.com/repositories/post-no-preference/options) · [VXN daily closes from Cboe](https://cdn.cboe.com/api/global/us_indices/daily_prices/VXN_History.csv)

For each date, symbol and expiration, select the call and put closest to 0.50 absolute delta, within 0.35–0.65, from the archive's published delta and IV. Require positive bids, uncrossed quotes and a full spread no larger than 30% of midpoint. Average the call and put variances. Interpolate total variance across the maturities bracketing 30 calendar days and convert back to annualized volatility. Reject missing call/put pairs and skip a date for a symbol when available expirations do not reach both sides of 30 days. An exact 30-day pair is sufficient.

## Forecast comparison

- **Unchanged IV** predicts a change of zero.
- **Baseline** uses the target name's IV level and latest change, plus VXN's level and latest change over the same interval.
- **Peer model** adds the average latest IV change of the other three chip names.

Each chip gets its own linear fit using 2022–2024 data. The evaluation covers January 2025 through June 2026. Both models use the same eligible rows. The target is the change in IV, in volatility points, to the next date with qualifying quotes for any study name and a VXN close. Both the preceding and succeeding snapshot dates must be within five calendar days, and missing quotes stay missing. Labels touching the test period are excluded from fitting. The test reports mean absolute and root mean squared forecast errors, breakdowns by name and year, and a paired 10-snapshot moving-block bootstrap on the difference in daily mean absolute error.

This is a retrospective after-close forecast. The archive supplies dates without verified publication timestamps or point-in-time vintages. The archive cadence and coverage affect which dates enter the sample and how long the forecast spans. The near-50-delta call and put can come from different strikes, and the study takes source delta and IV as given. VXN reflects a broad strip of Nasdaq-100 options, and the index includes some target stocks. Exposure to the same sector news can move all names. The result measures incremental forecast accuracy.

## Result

Run on November 28, 2026 (US Central) at archive revision `g62ld6ke9mq3k00pk6bkjkl1kubrk6rt`. Fitting used 857 name-days on 216 dates. The test used 874 name-days on 228 dates. The archive is sparse: 74% of test forecasts span one calendar day and most of the rest span a weekend.

| Test period, Jan 2025 – Jun 2026 | Mean absolute error (vol points) | RMSE (vol points) |
| --- | ---: | ---: |
| Unchanged IV | **2.19** | **3.47** |
| Baseline | 2.43 | 3.64 |
| Baseline + chip peers | 2.43 | 3.62 |

**The peers added nothing.** Daily mean absolute error improved by −0.006 vol points, with a 95% block-bootstrap interval of −0.036 to +0.037. Peers helped slightly for MU, AVGO and NVDA and hurt AMD.

**Both fitted models lost to the unchanged forecast,** in every name and in both test years, and the gap was widest in 2026 (2.33 vs 1.90). Relationships fitted on 2022–24 did not carry over to 2025–26. Over horizons of one to a few days, these inputs do not predict the change in 30-day implied volatility better than assuming no change, and the peer input cannot rescue a baseline that already trails the naive forecast.

Worth testing next: refit on a rolling window instead of one fixed 2022–24 fit, shrink the coefficients toward zero, and test longer horizons, where volatility mean reversion is better documented.

## Reproduce

```sh
uv sync --locked
uv run --locked python -m chipmm.volatility --download
```

The study writes `runs/eod/summary.json`. Run again without `--download` to use the cached inputs.
