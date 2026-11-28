import json

import pandas as pd

from chipmm.cli import _daily_input, _run
from chipmm.synthetic import demo_sessions


def test_manifest_audit_runs_without_a_holdout(tmp_path):
    trades, quotes, stocks = next(demo_sessions())
    for table, name in ((trades, "trades"), (quotes, "quotes"), (stocks, "stocks")):
        table.to_parquet(tmp_path / f"{name}.parquet", index=False)
    day = "2025-02-03"
    config = {
        "earnings_reaction_sessions": {day: ["NVDA"]},
        "sessions": [
            {
                "date": day,
                "open": f"{day}T09:30:00-05:00",
                "close": f"{day}T16:00:00-05:00",
                "trades": "trades.parquet",
                "quotes": "quotes.parquet",
                "stocks": "stocks.parquet",
            }
        ],
    }
    output = tmp_path / "output"
    _run(
        _daily_input(tmp_path, config),
        config=config,
        source={"type": "synthetic"},
        output=output,
        audit_only=True,
    )
    report = json.loads((output / "report.json").read_text(encoding="utf-8"))
    assert report["method"] == "coverage_only"
    assert report["coverage"][0]["eligible_universe"] == len(trades)
    events = pd.read_parquet(output / "events.parquet")
    assert len(events) == len(trades)
    assert set(events.loc[events.symbol == "NVDA", "earnings_regime"]) == {
        "own_earnings"
    }
    assert set(events.loc[events.symbol == "AMD", "earnings_regime"]) == {
        "peer_earnings"
    }
