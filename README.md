# Semiconductor options research

**Can options prices in other chip stocks improve a forecast of the next change in a chip stock's implied volatility?**

The end-of-day study builds a comparable 30-day implied-volatility series for NVDA, AMD, AVGO and MU from historical call and put quotes. It compares a forecast using the stock's own volatility and the Nasdaq-100 volatility index against the same forecast with information from the other three chips. Each model is fitted on 2022–2024 and evaluated from January 2025 through June 2026.

**Result: no.** Over 874 test forecasts, adding the peers changed mean absolute error by −0.006 vol points (95% interval −0.036 to +0.037). Both fitted models also lost to the simplest forecast, "no change": 2.43 vs 2.19 vol points. Relationships fitted on 2022–24 did not hold in 2025–26.

Run the study with free archival data. The [research note](docs/volatility.md) describes the filters, chronological split and limits.

```sh
uv sync --locked
uv run --locked python -m chipmm.volatility --download
```

## Intraday markout prototype

The intraday experiment asks whether a market maker can use moves in peer stocks to improve the 30-second hedged markout of the trades it retains at comparable activity. On a fictional tape with a planted peer effect, the peer model adds **2.61¢ per option share** at equal trade counts. The same comparison yields **−0.02¢** when the effect is removed. The [data plan](docs/data.md) and [protocol](docs/method.md) specify the real trade and quote inputs needed to test this hypothesis.

### Reproduce the simulated tape

```sh
uv sync --locked --all-extras
uv run --locked chipmm demo
uv run --locked chipmm demo --null --output runs/null
uv run --locked --all-extras pytest -q
```

Open `runs/demo/report.md` for the comparison and `runs/demo/report.json` for coverage, trade examples and day-level results. Each run generates 48 fictional sessions and 6,048 eligible prints from a fixed seed.

```mermaid
flowchart LR
    A[Option print and prevailing quote] --> D[Timestamp-aligned trade opportunity]
    B[Lagged stock and QQQ quotes] --> D
    D --> E[Baseline score]
    D --> F[Peer-aware score]
    C[Later option and stock quotes] --> G[Hedged markout]
    E --> H[Frozen holdout comparison]
    F --> H
    G --> H
```

The comparison measures which observed prints each policy would retain. A consolidated feed gives the reported trades and quotes. Hypothetical queue position, inventory and desk P&L remain unobserved.
