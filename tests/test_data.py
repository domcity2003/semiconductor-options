import pandas as pd
import pytest

from chipmm.data import build_events

TIME = pd.Timestamp("2025-01-06T15:00:00Z")
PEERS = {"NVDA": ("AMD", "AVGO")}


def make_tape():
    trades = pd.DataFrame(
        [
            {
                "ts": TIME,
                "symbol": "NVDA",
                "contract": "NVDA CALL",
                "strike": 100,
                "expiry": "2025-01-17",
                "right": "C",
                "price": 2.1,
                "size": 2,
                "bid": 1.9,
                "ask": 2.1,
                "delta": 0.5,
            },
        ]
    )
    quotes = pd.DataFrame(
        [
            {
                "ts": TIME + pd.Timedelta(offset, unit="s"),
                "contract": "NVDA CALL",
                "bid": bid,
                "ask": ask,
            }
            for offset, bid, ask in [(31, 8.9, 9.1), (30, 2.2, 2.4), (29, 2, 2.2)]
        ]
    )
    tape = {
        "NVDA": [
            (-302, 100),
            (-301, 300),
            (-2, 102),
            (-1, 103),
            (0, 400),
            (30, 104),
            (31, 600),
        ],
        "AMD": [(-302, 200), (-2, 210), (-1, 400)],
        "AVGO": [(-302, 300), (-2, 297), (-1, 400)],
        "QQQ": [(-302, 500), (-2, 505), (-1, 600)],
    }
    stocks = pd.DataFrame(
        [
            {
                "ts": TIME + pd.Timedelta(offset, unit="s"),
                "symbol": symbol,
                "bid": mid - 0.1,
                "ask": mid + 0.1,
            }
            for symbol, observations in tape.items()
            for offset, mid in observations
        ]
    ).iloc[::-1]
    return trades, quotes, stocks


def test_strict_causal_features_and_exact_label_cutoff():
    trades, quotes, stocks = make_tape()
    events, audit = build_events(trades, quotes, stocks, PEERS)
    result = events.iloc[0]
    assert result["side"] == 1
    assert result["own_return"] == pytest.approx(0.02)
    assert result["peer_return"] == pytest.approx(0.02)
    assert result["market_return"] == pytest.approx(0.01)
    assert result["stock_spread"] == pytest.approx(0.2)
    assert result["raw_target"] == pytest.approx(-0.2)
    assert result["target"] == pytest.approx(0.3)
    assert result["dte"] == 11
    assert audit["output_events"] == 1


def test_bid_side_put_hedge_sign():
    trades, quotes, stocks = make_tape()
    trades.loc[0, ["price", "right", "delta"]] = [1.9, "P", -0.5]
    events, _ = build_events(trades, quotes, stocks, PEERS)
    result = events.iloc[0]
    assert result["side"] == -1
    assert result["raw_target"] == pytest.approx(0.4)
    assert result["target"] == pytest.approx(0.9)


def test_locked_latest_book_is_missing_even_with_older_valid_book():
    trades, quotes, stocks = make_tape()
    quotes.loc[1, "bid"] = quotes.loc[1, "ask"]
    events, audit = build_events(trades, quotes, stocks, PEERS)
    assert events.empty
    assert audit["missing_after_trade_filters"]["option_mark"] == 1


def test_required_peer_does_not_disappear_from_basket():
    trades, quotes, stocks = make_tape()
    stocks = stocks.loc[stocks["symbol"] != "AVGO"]
    events, audit = build_events(trades, quotes, stocks, PEERS)
    assert events.empty
    assert audit["missing_after_trade_filters"]["peer_return"] == 1


def test_ambiguous_side_and_early_close_are_counted():
    trades, quotes, stocks = make_tape()
    trades = pd.concat(
        [
            trades,
            trades.assign(price=2.0),
            trades.assign(ts=TIME + pd.Timedelta(3, unit="h")),
        ]
    )
    events, audit = build_events(
        trades,
        quotes,
        stocks,
        PEERS,
        sessions={"2025-01-06": ("2025-01-06T14:30:00Z", "2025-01-06T18:00:00Z")},
    )
    assert len(events) == 1
    assert audit["invalid_or_ambiguous_trade"] == 1
    assert audit["outside_session_window"] == 1


def test_rejects_conflicting_quote_order_at_same_timestamp():
    trades, quotes, stocks = make_tape()
    quotes = pd.concat([quotes, quotes.iloc[[1]].assign(bid=2.1)])
    with pytest.raises(ValueError, match="conflicting contract quotes"):
        build_events(trades, quotes, stocks, PEERS)


def test_old_option_mark_exceeds_quote_age_limit():
    trades, quotes, stocks = make_tape()
    quotes = quotes.iloc[[2]].assign(ts=TIME + pd.Timedelta(27, unit="s"))
    events, audit = build_events(trades, quotes, stocks, PEERS)
    assert events.empty
    assert audit["missing_after_trade_filters"]["option_mark"] == 1


def test_empty_trade_input():
    trades, quotes, stocks = make_tape()
    events, audit = build_events(trades.iloc[:0], quotes, stocks, PEERS)
    assert events.empty
    assert audit["input_trades"] == 0


def test_missing_delta_is_inferred_from_lagged_spot():
    trades, quotes, stocks = make_tape()
    trades.loc[0, "strike"] = 102
    events, audit = build_events(trades.drop(columns="delta"), quotes, stocks, PEERS)
    assert audit["output_events"] == 1
    assert 0 < events.loc[0, "delta"] < 1
