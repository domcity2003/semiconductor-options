import json
from datetime import UTC, timedelta

import numpy as np
import pandas as pd
import pytest

from chipmm.study import evaluate


def sample():
    rng = np.random.default_rng(11)
    rows = []
    for day in pd.date_range("2024-01-02", periods=12, freq="B"):
        for i in range(50):
            peer = float(rng.normal())
            side = 1 if i % 2 else -1
            markout = peer * side + float(rng.normal(scale=0.03))
            rows.append(
                {
                    "ts": (
                        day.to_pydatetime() + timedelta(hours=15, seconds=i)
                    ).replace(tzinfo=UTC),
                    "session": day.strftime("%Y-%m-%d"),
                    "symbol": "AMD",
                    "contract": "AMD-test",
                    "side": side,
                    "option_mid": 2.0,
                    "spread": 0.1,
                    "own_return": float(rng.normal()),
                    "market_return": float(rng.normal()),
                    "peer_return": peer,
                    "delta": 0.5,
                    "dte": 14,
                    "abs_log_moneyness": 0.01,
                    "target": markout,
                    "raw_target": markout,
                    "size": 1,
                    "stock_spread": 0.02,
                }
            )
    return pd.DataFrame(rows)


def test_split_keeps_holdout_out_of_training_and_calibration():
    events = sample()
    first = evaluate(events, holdout_start="2024-01-15", bootstrap_samples=30)
    changed = events.copy()
    changed.loc[changed.session >= "2024-01-15", "target"] += 10000
    second = evaluate(changed, holdout_start="2024-01-15", bootstrap_samples=30)
    assert max(first["train_sessions"]) < min(first["calibration_sessions"])
    assert max(first["calibration_sessions"]) < min(first["holdout_sessions"])
    assert [x["peer"]["threshold"] for x in first["curves"]] == [
        x["peer"]["threshold"] for x in second["curves"]
    ]
    assert first["mean_squared_error"]["peer"] < first["mean_squared_error"]["baseline"]
    assert (
        first["curves"][0]["retrospective_equal_count"]["baseline"]["trades"]
        == first["curves"][0]["retrospective_equal_count"]["peer"]["trades"]
    )
    assert first["by_symbol_at_75pct"][0]["symbol"] == "AMD"
    json.dumps(first, allow_nan=False)


def test_costs_and_validity():
    events = sample()
    free = evaluate(
        events,
        holdout_start="2024-01-15",
        bootstrap_samples=20,
        fee_per_share=0,
        hedge_spread_fraction=0,
    )
    costly = evaluate(
        events,
        holdout_start="2024-01-15",
        bootstrap_samples=20,
        fee_per_share=0.01,
        hedge_spread_fraction=0.5,
    )
    assert costly["curves"][0]["peer"]["mean_net_markout_per_share"] == pytest.approx(
        free["curves"][0]["peer"]["mean_net_markout_per_share"] - 0.015
    )
    events.loc[0, "side"] = 0
    with pytest.raises(ValueError, match="Side"):
        evaluate(events, holdout_start="2024-01-15")


def test_missing_timestamp_and_nonfinite_cost_rejected():
    events = sample()
    events.loc[0, "ts"] = pd.NaT
    with pytest.raises(ValueError, match="Timestamp"):
        evaluate(events, holdout_start="2024-01-15")
    with pytest.raises(ValueError, match="Costs"):
        evaluate(sample(), holdout_start="2024-01-15", fee_per_share=float("nan"))
