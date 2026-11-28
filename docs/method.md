# Research protocol

Draft specification · 2026-11-28, US Central · Built with Codex

## One trade and its outcome

Use NVDA, AMD and AVGO calls and puts with 7–28 calendar days to expiry and absolute log strike-to-spot distance at most 0.05. Measure exact-touch trades against a positive, uncrossed NBBO with observable hedge inputs and exit marks. Let `s` be +1 for a customer buy at the ask and −1 for a sell at the bid. The maker owns `−s` option shares and hedges with `s × delta` shares of stock. Markout in dollars per option share is

```
s × (trade price − later option midpoint)
  + s × delta × (later stock midpoint − pre-trade stock midpoint)
  − option fee per share − hedge spread fraction × |delta| × stock spread
```

If a customer buys at $2.04, the option reaches $2.12 and the hedge earns $0.03, the maker's gross markout is −$0.05 per option share, or −$5 for a standard contract. The stock hedge stays fixed over the outcome window. Delta is supplied with the inputs or inferred from the option midpoint using a European model with no dividends and zero rates. The cost term approximates one stock execution. The endpoints are midpoint valuations. An executable option unwind, hedge unwind, inventory and venue rebates would change the economics.

## Features and evaluation

- Each equity predictor is a five-minute midpoint return ending strictly before a cutoff one second before the print. Staleness checks apply at both endpoints. The peer return equally weights the two other chip stocks. The option NBBO is the book just before the trade, so the study is conditional on contemporaneous option state. A policy announced a second earlier would also need an earlier option book.
- The baseline uses option spread, midpoint, delta, maturity, moneyness, symbol, time of day and returns in the stock and QQQ. The peer model adds peer return with side and delta interactions. Both fit standardized ridge regressions. Score each bid/ask separately and use the print side to identify the observed opportunity. Print size is excluded from the model.
- Develop on 2024–2025. Train on the first 80% of covered development sessions and calibrate retention thresholds on the last 20%. Freeze the pipeline, universe and primary statistic before the January–June 2026 holdout.
- Primary setting is a 30-second markout and a 75% target retention rate. Report actual retention, average markout, worst observed day, and the paired daily markout difference with a day-level bootstrap. Resampling days preserves within-day dependence and assumes independence across days. A separate retrospective equal-count check uses holdout score ranks to keep exactly the same number of prints per model.
- Report 50% and 90% targets, per-symbol and earnings-day cuts, and disagreement examples. In development check 5- and 60-second markouts, 3- and 5-second equity feature lags, and cost and quote-age sensitivity. Disclose how the eligible sample changes with each run.

Repeated prints may belong to one order. Normalized OPRA data lacks trade-condition detail for identifying all complex-order legs. Exact-touch classification introduces selection bias and carried-forward quote snapshots can mask staleness. Equity quotes from a subset of venues can differ from the national book. Publish covered sessions and filtering counts alongside any findings.

Higher markouts at similar retention would justify further investigation. A result concentrated in one name or a few dates narrows the claim. A flat result would show how little this simple signal adds in the covered population and horizon. [HftBacktest queue model](https://github.com/nkaz001/hftbacktest/blob/master/hftbacktest/src/backtest/models/queue.rs) · [Order-flow imbalance study](https://github.com/GasparCoquet/order-flow-imbalance)
