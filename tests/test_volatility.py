import numpy as np
import pandas as pd
import pytest

from chipmm.volatility import CHIPS, panel, surface


def test_surface_requires_two_sides_and_interpolates_total_variance():
    quotes = pd.DataFrame(
        [
            {
                "date": "2025-02-03",
                "act_symbol": symbol,
                "expiration": expiry,
                "call_put": right,
                "vol": vol,
            }
            for symbol, expiry, vol, rights in [
                ("NVDA", "2025-02-23", 0.30, ["Call", "Put"]),
                ("NVDA", "2025-03-15", 0.40, ["Call", "Put"]),
                ("AMD", "2025-02-23", 0.30, ["Call", "Put"]),
                ("AMD", "2025-03-15", 0.40, ["Call"]),
            ]
            for right in rights
        ]
    )
    result = surface(quotes).iloc[0]
    assert result["NVDA"] == pytest.approx(np.sqrt((20 * 0.30**2 + 40 * 0.40**2) / 60))
    assert np.isnan(result["AMD"])


def test_panel_preserves_missing_observations_and_dates():
    dates = pd.to_datetime(
        ["2025-01-02", "2025-01-03", "2025-01-06", "2025-01-07", "2025-01-17"]
    )
    values = pd.DataFrame(
        {symbol: [0.3, 0.33, 0.35, 0.37, 0.39] for symbol in (*CHIPS, "VXN")},
        index=dates,
    )
    rows = panel(values)
    nvda = rows[rows["symbol"] == "NVDA"]
    assert nvda["date"].tolist() == list(dates[1:3])
    assert nvda["target_date"].tolist() == list(dates[2:4])
    assert nvda["own_change"].tolist() == pytest.approx([3, 2])
    assert nvda["target"].tolist() == pytest.approx([2, 2])
    values.loc[dates[1], "AMD"] = np.nan
    assert "NVDA" not in panel(values)["symbol"].values
