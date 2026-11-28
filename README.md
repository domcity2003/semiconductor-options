# Semiconductor options markouts

**Can moves in other chip stocks help an options market maker avoid bad trades without giving up volume?**

An options market maker loses money when it trades with someone who knows where the price is going next: it sells a call, and the stock rises. This project asks a narrow version of that question. If NVDA options are trading and AMD and AVGO just moved, does that move warn the maker before NVDA follows?

Two models score each bid and ask in NVDA, AMD and AVGO options. Both see the option quote, the stock and QQQ. The second also sees the last five minutes of returns in the other two chip stocks. Each model keeps the trades it scores best, and the test compares what the maker earned 30 seconds later on the trades kept, after a delta hedge in the stock and fees. Thresholds are set on earlier data and frozen before the test period.

**Status: the pipeline is tested, and the real-data run is next.** On a simulated tape with a hidden peer effect, the peer model finds it: **+2.61¢ per option share** at equal trade counts. On a simulated tape with no effect, it finds nothing: **−0.02¢**. This shows the test does not invent an edge. The real run uses Databento OPRA option trades and quotes for a 10-day pilot around the February 2025 NVIDIA and Broadcom earnings ([capture plan](docs/data.md), [research protocol](docs/method.md)).

## Reproduce the demo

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
