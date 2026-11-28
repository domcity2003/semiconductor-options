"""Point-in-time joins and maker markouts for observed option trades."""

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from .pricing import infer_delta

NY = "America/New_York"
TRADE_COLUMNS = (
    "ts",
    "symbol",
    "contract",
    "strike",
    "expiry",
    "right",
    "price",
    "size",
    "bid",
    "ask",
    "delta",
)
QUOTE_COLUMNS = ("ts", "contract", "bid", "ask")
STOCK_COLUMNS = ("ts", "symbol", "bid", "ask")


def _prepare(frame, columns, feed):
    missing = set(columns) - set(frame.columns)
    if missing:
        raise ValueError(f"{feed} is missing columns: {', '.join(sorted(missing))}")
    frame = frame.loc[:, list(columns)].copy().reset_index(drop=True)
    frame["ts"] = pd.to_datetime(frame["ts"], utc=True, format="mixed").astype(
        "datetime64[ns, UTC]"
    )
    if frame["ts"].isna().any():
        raise ValueError(f"{feed} has missing timestamps")
    for key in ("contract", "symbol"):
        if key in frame:
            if frame[key].isna().any():
                raise ValueError(f"{feed} has missing {key} values")
            frame[key] = frame[key].astype(str)
    for key in ("bid", "ask", "strike", "price", "size", "delta"):
        if key in frame:
            frame[key] = pd.to_numeric(frame[key], errors="coerce").astype(float)
    frame["session"] = frame["ts"].dt.tz_convert(NY).dt.strftime("%Y-%m-%d")
    return frame


def _valid_book(frame):
    return (
        np.isfinite(frame["bid"])
        & np.isfinite(frame["ask"])
        & (frame["bid"] > 0)
        & (frame["ask"] > frame["bid"])
    )


def _book(frame, group):
    frame = frame.drop_duplicates()
    if frame.duplicated([group, "ts"]).any():
        raise ValueError(f"conflicting {group} quotes at the same timestamp")
    frame = frame.copy()
    valid = _valid_book(frame)
    frame["mid"] = ((frame["bid"] + frame["ask"]) / 2).where(valid)
    frame["width"] = (frame["ask"] - frame["bid"]).where(valid)
    return frame[["ts", "session", group, "mid", "width"]].sort_values("ts")


def _asof(events, book, group, cutoff, max_age, *, exact, earliest=None):
    lookup = events[["session", group]].assign(cutoff=cutoff, event=events.index)
    matches = pd.merge_asof(
        lookup.sort_values("cutoff"),
        book,
        left_on="cutoff",
        right_on="ts",
        by=["session", group],
        direction="backward",
        tolerance=max_age,
        allow_exact_matches=exact,
    )
    matches = matches.set_index("event").reindex(events.index)
    latest_book = matches[["mid", "width"]]
    return (
        latest_book
        if earliest is None
        else latest_book.where(matches["ts"] >= earliest)
    )


def _session_bounds(events, sessions):
    local = events["ts"].dt.tz_convert(NY)
    if sessions is None:
        weekday = local.dt.dayofweek < 5
        wall_date = local.dt.tz_localize(None).dt.normalize()
        opens = wall_date + pd.Timedelta(570, unit="min")
        closes = wall_date + pd.Timedelta(16, unit="h")
        return (
            opens.dt.tz_localize(NY).dt.tz_convert("UTC").where(weekday),
            closes.dt.tz_localize(NY).dt.tz_convert("UTC").where(weekday),
        )
    opens = pd.to_datetime(
        events["session"].map({day: times[0] for day, times in sessions.items()}),
        utc=True,
    )
    closes = pd.to_datetime(
        events["session"].map({day: times[1] for day, times in sessions.items()}),
        utc=True,
    )
    return opens, closes


def _basket_returns(events, stock_book, cutoff, lag, age, opens, symbols):
    """Compute same-session, equally weighted returns with complete coverage."""
    basket = events[["session"]].assign(symbol=symbols)
    now = _asof(basket, stock_book, "symbol", cutoff, age, exact=False, earliest=opens)[
        "mid"
    ]
    then = _asof(
        basket, stock_book, "symbol", cutoff - lag, age, exact=False, earliest=opens
    )["mid"]
    return now / then - 1


def build_events(
    trades: pd.DataFrame,
    quotes: pd.DataFrame,
    stocks: pd.DataFrame,
    peers: Mapping[str, Sequence[str]],
    *,
    horizon_seconds: int = 30,
    lookback_seconds: int = 300,
    feature_lag_seconds: float = 1,
    quote_max_age_seconds: int = 2,
    stock_max_age_seconds: int = 2,
    sessions: Mapping[str, tuple[str, str]] | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Join observed trade events to data available before the trade and at its markout.

    Timestamps denote availability in UTC. A supplied session schedule maps New York
    date strings to UTC opening and closing timestamps. Otherwise assume weekdays
    have regular hours. Equity inputs must contain QQQ as the market proxy.
    Returns use midpoint prices. Spread and maker markouts are in dollars per
    share. The equity hedge starts at the pre-trade equity midpoint. The
    provider's prevailing trade NBBO supplies contemporaneous option state,
    so these are results conditional on observed trade opportunities.
    """
    durations = (
        horizon_seconds,
        lookback_seconds,
        feature_lag_seconds,
        quote_max_age_seconds,
        stock_max_age_seconds,
    )
    if not all(np.isfinite(value) and value > 0 for value in durations):
        raise ValueError("horizons and quote age limits must be finite and positive")
    horizon, lag, feature_lag, quote_age, stock_age = (
        pd.Timedelta(value, unit="s") for value in durations
    )
    trade_input = trades if "delta" in trades else trades.assign(delta=np.nan)
    trade = _prepare(trade_input, TRADE_COLUMNS, "trades")
    option_book = _book(_prepare(quotes, QUOTE_COLUMNS, "quotes"), "contract")
    stock_book = _book(_prepare(stocks, STOCK_COLUMNS, "stocks"), "symbol")
    audit = {"input_trades": len(trade)}

    peer_map = {symbol: tuple(group) for symbol, group in peers.items()}
    for symbol, group in peer_map.items():
        if (
            not group
            or symbol in group
            or "QQQ" in group
            or len(set(group)) != len(group)
        ):
            raise ValueError(f"invalid peer basket for {symbol}")
    missing = set(trade["symbol"]) - set(peer_map)
    if missing:
        raise ValueError(f"missing peer baskets: {', '.join(sorted(missing))}")

    trade["option_mid"] = (trade["bid"] + trade["ask"]) / 2
    trade["spread"] = trade["ask"] - trade["bid"]
    trade["side"] = np.select(
        [
            np.isclose(trade["price"], trade["ask"], rtol=0, atol=1e-8),
            np.isclose(trade["price"], trade["bid"], rtol=0, atol=1e-8),
        ],
        [1, -1],
        default=0,
    )
    expiry = pd.to_datetime(trade["expiry"], format="%Y-%m-%d", errors="coerce")
    trade["dte"] = (expiry - pd.to_datetime(trade["session"])).dt.days
    valid_trade = (
        _valid_book(trade)
        & (trade["side"] != 0)
        & trade["right"].isin(["C", "P"])
        & np.isfinite(trade["size"])
        & (trade["size"] > 0)
        & np.isfinite(trade["strike"])
        & (trade["strike"] > 0)
        & (trade["dte"] >= 0)
    )
    opens, closes = _session_bounds(trade, sessions)
    in_session = (trade["ts"] - feature_lag - lag > opens) & (
        trade["ts"] + horizon < closes
    )
    audit["outside_session_window"] = int((~in_session).sum())
    audit["invalid_or_ambiguous_trade"] = int((in_session & ~valid_trade).sum())
    trade = trade.loc[in_session & valid_trade].copy()
    opens = opens.loc[trade.index]
    expiry = expiry.loc[trade.index]

    now = trade["ts"]
    cutoff = now - feature_lag
    spot = _asof(
        trade, stock_book, "symbol", cutoff, stock_age, exact=False, earliest=opens
    )["mid"]
    own_lag = _asof(
        trade,
        stock_book,
        "symbol",
        cutoff - lag,
        stock_age,
        exact=False,
        earliest=opens,
    )["mid"]
    own = _asof(
        trade, stock_book, "symbol", now, stock_age, exact=False, earliest=opens
    )
    end = now + horizon
    after_trade = now + pd.Timedelta(1, unit="ns")
    own_end = _asof(
        trade, stock_book, "symbol", end, stock_age, exact=True, earliest=after_trade
    )["mid"]
    opt_end = _asof(
        trade, option_book, "contract", end, quote_age, exact=True, earliest=after_trade
    )["mid"]
    trade["own_return"] = spot / own_lag - 1
    trade["stock_spread"] = own["width"]
    trade["abs_log_moneyness"] = np.abs(np.log(trade["strike"] / spot))
    trade["market_return"] = _basket_returns(
        trade, stock_book, cutoff, lag, stock_age, opens, "QQQ"
    )

    trade["peer_return"] = np.nan
    for symbol, rows in trade.groupby("symbol", sort=False):
        basket = [
            _basket_returns(
                rows,
                stock_book,
                cutoff.loc[rows.index],
                lag,
                stock_age,
                opens.loc[rows.index],
                peer,
            )
            for peer in peer_map[symbol]
        ]
        trade.loc[rows.index, "peer_return"] = pd.concat(basket, axis=1).mean(
            axis=1, skipna=False
        )

    missing_delta = trade["delta"].isna()
    if missing_delta.any():
        expiry_close = (
            (expiry + pd.Timedelta(16, unit="h"))
            .dt.tz_localize(NY)
            .dt.tz_convert("UTC")
        )
        years = (expiry_close - now) / pd.Timedelta(365, unit="D")
        trade.loc[missing_delta, "delta"] = infer_delta(
            trade.loc[missing_delta, "option_mid"].to_numpy(),
            spot.loc[missing_delta].to_numpy(),
            trade.loc[missing_delta, "strike"].to_numpy(),
            years.loc[missing_delta].to_numpy(),
            trade.loc[missing_delta, "right"].to_numpy(),
        )
    trade["raw_target"] = trade["side"] * (trade["price"] - opt_end)
    trade["target"] = trade["raw_target"] + trade["side"] * trade["delta"] * (
        own_end - own["mid"]
    )
    coverage = {
        "option_mark": opt_end.notna(),
        "equity_mark": own_end.notna(),
        "hedge_entry": own["mid"].notna(),
        "own_return": trade["own_return"].notna(),
        "market_return": trade["market_return"].notna(),
        "peer_return": trade["peer_return"].notna(),
        "valid_delta": (
            trade["delta"].between(-1, 1)
            & (trade["delta"] * trade["right"].map({"C": 1, "P": -1}) >= 0)
        ),
    }
    audit["missing_after_trade_filters"] = {
        field: int((~available).sum()) for field, available in coverage.items()
    }
    complete = pd.DataFrame(coverage).all(axis=1)
    events = trade.loc[complete].sort_values("ts", kind="stable").reset_index(drop=True)
    audit["output_events"] = len(events)
    return events, audit
