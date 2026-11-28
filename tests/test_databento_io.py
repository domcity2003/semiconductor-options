from datetime import date
from types import SimpleNamespace

import pandas as pd
import pytest

from chipmm.databento_io import normalize_options, normalize_stocks

_CONTRACT = "NVDA  260116C00150000"
_ADJUSTED = "NVDA1 260116C00150000"
_BOUNDARY = pd.Timestamp("2026-01-02T14:30:02Z")


def test_trade_and_quote_clocks_and_cross_day_symbol_mapping():
    trade_time = pd.Timestamp("2026-01-02T14:30:01.900Z")
    trades = pd.DataFrame(
        {
            "symbol": [_CONTRACT, _ADJUSTED, _CONTRACT],
            "instrument_id": [2, 3, 7],
            "ts_event": pd.Timestamp("2026-01-02T14:30:01.888Z"),
            "rtype": 194,
            "action": "T",
            "side": "N",
            "price": [3.01, 2.50, 2.99],
            "size": [6, 7, 8],
            "bid_px_00": 2.99,
            "ask_px_00": 3.01,
        },
        index=pd.DatetimeIndex([trade_time] * 3, name="ts_recv"),
    )
    quotes = pd.DataFrame(
        {
            "ts_recv": [_BOUNDARY.value],
            "ts_event": [pd.Timestamp("2026-01-02T14:30:01.400Z")],
            "symbol": [_CONTRACT],
            "instrument_id": [25],
            "rtype": 192,
            "bid_px_00": [3.00],
            "ask_px_00": [3.02],
        }
    )
    definitions = pd.DataFrame(
        {
            "raw_symbol": [_CONTRACT],
            "instrument_class": ["C"],
            "expiration": [pd.Timestamp("2026-01-16T00:00:00Z").value],
            "strike_price": [150.0],
        }
    )
    normalized_trades, normalized_quotes = normalize_options(
        trades, quotes, definitions, "NVDA"
    )
    assert normalized_trades["size"].tolist() == [6, 8]
    assert normalized_trades["ts"].tolist() == [trade_time, trade_time]
    assert normalized_trades["strike"].tolist() == [150.0, 150.0]
    assert normalized_trades["expiry"].tolist() == ["2026-01-16", "2026-01-16"]
    assert normalized_trades["right"].tolist() == ["C", "C"]
    assert normalized_quotes["ts"].tolist() == [_BOUNDARY]
    assert normalized_trades["contract"].unique().tolist() == [_CONTRACT]
    assert normalized_quotes["contract"].tolist() == [_CONTRACT]

    with pytest.raises(ValueError, match="definitions disagree"):
        normalize_options(trades, quotes, definitions.assign(strike_price=151), "NVDA")


def test_stock_interval_quote_retains_invalid_book_boundary():
    raw = pd.DataFrame(
        {
            "symbol": ["QQQ", "QQQ", "QQQ"],
            "bid_px_00": [501.01, 501.02, 501.00],
            "ask_px_00": [501.02, 501.03, 501.01],
            "rtype": 195,
            "flags": [128, 128 + 4, 128 + 8],
        },
        index=pd.date_range(_BOUNDARY, periods=3, freq="s", name="ts_recv"),
    )
    stocks = normalize_stocks(raw, "QQQ")
    assert stocks["ts"].tolist() == [_BOUNDARY, pd.Timestamp("2026-01-02T14:30:03Z")]
    assert stocks.loc[0, "bid"] == 501.01
    assert pd.isna(stocks.loc[1, "bid"])
    with pytest.raises(ValueError, match="Unexpected record types"):
        normalize_stocks(raw.assign(rtype=193))


def test_rejects_when_interval_clock_is_missing():
    raw = pd.DataFrame(
        {
            "ts_event": [_BOUNDARY],
            "symbol": ["QQQ"],
            "bid_px_00": [501],
            "ask_px_00": [502],
        }
    )
    with pytest.raises(ValueError, match="ts_recv"):
        normalize_stocks(raw)


def test_opra_dbn_round_trip_preserves_subsecond_order_and_decimal_prices(tmp_path):
    pytest.importorskip("databento")
    dbn = pytest.importorskip("databento_dbn")
    interval = SimpleNamespace(
        start_date=date(2026, 1, 2), end_date=date(2026, 1, 3), symbol="123"
    )
    mapping = SimpleNamespace(raw_symbol=_CONTRACT, intervals=[interval])
    timestamp = _BOUNDARY.value
    levels = dbn.ConsolidatedBidAskPair(2_990_000_000, 3_010_000_000, 1, 2, 31, 31)

    def write(schema, record):
        metadata = dbn.Metadata(
            "OPRA.PILLAR",
            timestamp - 1_000_000_000,
            dbn.SType.RAW_SYMBOL,
            dbn.SType.INSTRUMENT_ID,
            schema,
            symbols=[_CONTRACT],
            mappings=[mapping],
            end=timestamp + 1_000_000_000,
        )
        path = tmp_path / f"{schema}.dbn"
        path.write_bytes(metadata.encode() + bytes(record))
        return path

    trades = write(
        dbn.Schema.TCBBO,
        dbn.CMBP1Msg(
            dbn.RType.TCBBO,
            31,
            123,
            timestamp - 40,
            3_010_000_000,
            1,
            dbn.Action.TRADE,
            dbn.Side.NONE,
            timestamp - 20,
            levels=levels,
        ),
    )
    quotes = write(
        dbn.Schema.CBBO_1S,
        dbn.CBBOMsg(
            dbn.RType.CBBO_1S,
            31,
            123,
            timestamp - 40,
            3_010_000_000,
            1,
            dbn.Side.NONE,
            timestamp,
            levels=levels,
        ),
    )
    normalized_trades, normalized_quotes = normalize_options(trades, quotes)
    assert normalized_trades.loc[0, "contract"] == _CONTRACT
    assert normalized_trades.loc[0, "ts"].value == timestamp - 20
    assert normalized_quotes.loc[0, "ts"].value == timestamp
    assert normalized_quotes.loc[0, "bid"] == 2.99
    assert normalized_trades.loc[0, "price"] == 3.01
