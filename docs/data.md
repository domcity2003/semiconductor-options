# Historical input and pilot

A session is one US trading day. The proposed coverage pilot is **February 24 through March 7, 2025**, ten sessions with two earnings events. The expanded study targets about 600 trading days. [NVIDIA February 26 release](https://nvidianews.nvidia.com/news/nvidia-announces-financial-results-for-fourth-quarter-and-fiscal-2025) · [Broadcom March 6 release](https://investors.broadcom.com/news-releases/news-release-details/broadcom-inc-announces-first-quarter-fiscal-year-2025-financial)

| Input | Dataset and schema |
|---|---|
| NVDA, AMD and AVGO option prints and pre-trade NBBO | OPRA.PILLAR `tcbbo` |
| One-second quotes for the same option contracts | OPRA.PILLAR `cbbo-1s` |
| NVDA, AMD, AVGO and QQQ equity quotes | EQUS.MINI `bbo-1s` |
| Option terms for optional independent cross-check | OPRA.PILLAR `definition` |

Use historical pay-as-you-go pricing. Databento advertises $125 in signup credits for historical data. On the Data Request page, price the three required rows above separately and compare the combined quote with the credit balance on the billing page. For the two OPRA requests, use the same option parent symbols (`NVDA.OPT`, `AMD.OPT`, `AVGO.OPT`). For the equity request, use raw symbols (`NVDA`, `AMD`, `AVGO`, `QQQ`). Include March 7 in the date range. If the full-chain quote is too high, price a narrower set of contracts before submitting a batch. [Historical pricing and credits](https://databento.com/docs/faqs/usage-pricing-and-data-credits) · [Options symbology](https://databento.com/docs/examples/options/equity-options-introduction)

Use separate daily DBN files with all requested symbols per schema. If full chains cost too much, select a fixed grid of listed strikes around the prior close and near-term expiries known at selection time. Record how the prior-close grid limits coverage after large moves. Use raw stock prices on the same split scale as each contract. Quote timestamps represent interval end, and a trade-only interval can carry forward the previous BBO. [OPRA specifications](https://databento.com/docs/datasets/opra-pillar) · [Equities Mini specifications](https://databento.com/docs/datasets/equs-mini) · [BBO timestamps](https://databento.com/docs/schemas/bbo)

## Manifest

Keep manifests in `data/`. Use one entry per New York trading date and explicit exchange hours, including early closes. Paths are relative to the manifest. An optional `earnings_reaction_sessions` mapping lists companies whose earnings affect each date. Supply a complete calendar for the period if using earnings cohorts.

```json
{
  "holdout_start": "2026-01-01",
  "event_settings": {"horizon_seconds": 30, "feature_lag_seconds": 1},
  "study_settings": {"fee_per_share": 0.005, "bootstrap_samples": 2000},
  "earnings_reaction_sessions": {"2025-02-27": ["NVDA"]},
  "sessions": [
    {
      "date": "2025-02-27",
      "open": "2025-02-27T09:30:00-05:00",
      "close": "2025-02-27T16:00:00-05:00",
      "format": "databento",
      "trades": "2025-02-27/tcbbo.dbn.zst",
      "quotes": "2025-02-27/cbbo-1s.dbn.zst",
      "stocks": "2025-02-27/bbo-1s.dbn.zst"
    }
  ]
}
```

```sh
uv sync --locked --all-extras
uv run --locked --all-extras chipmm audit data/pilot.json --output runs/pilot
uv run --locked --all-extras chipmm run data/full.json --output runs/full
```

For other vendors use `"format": "canonical"` with CSV or Parquet. Trade columns are `ts, symbol, contract, strike, expiry, right, price, size, bid, ask` with optional signed long-option `delta`. Option quote columns are `ts, contract, bid, ask`. Stock columns are `ts, symbol, bid, ask`. Use UTC availability timestamps, USD prices, ISO expiry dates, exact contract keys across option feeds, C/P rights, and stock symbols matching the trade underlyings plus QQQ.

Market inputs, event files and generated reports stay local. Review provider and publisher terms before sharing market-derived output.
