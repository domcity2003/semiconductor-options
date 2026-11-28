"""Read local Databento exports into the study's canonical input tables."""

from pathlib import Path

import numpy as np
import pandas as pd

type Source = pd.DataFrame | str | Path

_RECORD_TYPES = {"definition": 19, "cbbo-1s": 192, "tcbbo": 194, "bbo-1s": 195}
_BAD_RECV = 1 << 3
_MAYBE_BAD_BOOK = 1 << 2
_OSI = r"^(?P<symbol>[A-Z0-9]{1,6}) {0,5}(?P<date>[0-9]{6})(?P<right>[CP])(?P<strike>[0-9]{8})$"


def _frame(source: Source, schemas: tuple[str, ...]) -> pd.DataFrame:
    if isinstance(source, pd.DataFrame):
        data = source
    else:
        path = Path(source)
        if not path.name.lower().endswith((".dbn", ".dbn.zst")):
            raise ValueError("Expected a local .dbn or .dbn.zst export")
        try:
            import databento
        except ImportError as exc:
            raise ImportError(
                "Install the optional databento package to read DBN files"
            ) from exc

        store = databento.DBNStore.from_file(path)
        if store.metadata.schema not in schemas:
            raise ValueError(
                f"{path.name} has schema {store.metadata.schema}; expected one of {schemas}"
            )
        data = store.to_df(price_type="float", pretty_ts=True, map_symbols=True)

    if "rtype" in data:
        allowed = [_RECORD_TYPES[schema] for schema in schemas]
        if not data["rtype"].isin(allowed).all():
            raise ValueError(f"Unexpected record types; expected one of {schemas}")
    if data.index.name == "ts_recv" and "ts_recv" not in data:
        return data.reset_index()
    return data.reset_index(drop=True)


def _require(data: pd.DataFrame, columns: tuple[str, ...]) -> None:
    missing = sorted(set(columns) - set(data))
    if missing:
        raise ValueError(f"Databento input missing columns: {', '.join(missing)}")


def _timestamp(values: pd.Series) -> pd.Series:
    if pd.api.types.is_float_dtype(values):
        raise ValueError(
            "Use datetime strings or integer nanoseconds for Databento timestamps"
        )
    return pd.to_datetime(values, utc=True, errors="raise")


def _price(values: pd.Series) -> pd.Series:
    # The file reader requests decimal-dollar floats. Match that convention for frames.
    numeric = pd.to_numeric(values).astype(float)
    if (numeric.abs() >= 1e8).any():
        raise ValueError(
            "Expected decimal-dollar prices; decode DBN with price_type='float'"
        )
    return numeric.where(np.isfinite(numeric))


def _read_book(
    source: Source, schemas: tuple[str, ...], *, trade: bool
) -> pd.DataFrame:
    data = _frame(source, schemas)
    _require(data, ("ts_recv", "symbol", "bid_px_00", "ask_px_00"))
    if data["symbol"].isna().any():
        raise ValueError(
            "Unmapped instrument IDs; enable raw symbol mapping on the export"
        )
    data = data.rename(
        columns={"ts_recv": "ts", "bid_px_00": "bid", "ask_px_00": "ask"}
    )
    data["ts"] = _timestamp(data["ts"])
    if "flags" in data:
        flags = data["flags"].astype("uint8")
        data = data.loc[(flags & _BAD_RECV).eq(0)]
        uncertain = (flags.loc[data.index] & _MAYBE_BAD_BOOK).ne(0)
        if trade:
            data = data.loc[~uncertain].copy()
        else:
            data = data.copy()
            # Keep invalid quotes in sequence so a prior good quote cannot replace them.
            data.loc[uncertain, ["bid", "ask"]] = np.nan
    if data["ts"].isna().any():
        raise ValueError("Missing Databento receive/interval timestamp")
    if not trade and not data["ts"].eq(data["ts"].dt.floor("s")).all():
        raise ValueError("Expected a one-second interval end in ts_recv")
    for field in ("bid", "ask"):
        data[field] = _price(data[field])
    return data


def _option_terms(values: pd.Series) -> pd.DataFrame:
    raw = values.astype("string")
    terms = raw.str.extract(_OSI)
    # The raw symbol is the stable cross-day key, even if the instrument ID changes.
    if raw.isna().any() or terms["symbol"].isna().any() or raw.str.len().ne(21).any():
        raise ValueError("Expected mapped 21-character OPRA raw symbols in OCC format")
    terms["contract"] = raw
    terms["expiry"] = pd.to_datetime(
        "20" + terms.pop("date"), format="%Y%m%d", errors="raise"
    ).dt.strftime("%Y-%m-%d")
    terms["strike"] = terms["strike"].astype(float) / 1_000
    return terms


def _option_book(data: pd.DataFrame, symbol: str | None) -> pd.DataFrame:
    terms = _option_terms(data["symbol"])
    data = pd.concat([data.drop(columns="symbol"), terms], axis=1)
    if symbol is None:
        # Standard equity roots use letters. Common adjusted roots end with a number.
        return data.loc[data["symbol"].str.fullmatch("[A-Z]+")].copy()
    return data.loc[data["symbol"].eq(symbol)].copy()


def _check_definitions(source: Source, contracts: pd.Index) -> None:
    data = _frame(source, ("definition",))
    _require(data, ("raw_symbol", "instrument_class", "expiration", "strike_price"))
    data = data.loc[data["raw_symbol"].isin(contracts)]
    missing = contracts.difference(data["raw_symbol"])
    if len(missing):
        raise ValueError(f"OPRA definitions missing {len(missing)} input contracts")

    terms = _option_terms(data["raw_symbol"])
    expiry = _timestamp(data["expiration"]).dt.strftime("%Y-%m-%d")
    strike = _price(data["strike_price"])
    if not (
        data["instrument_class"].eq(terms["right"]).all()
        and expiry.eq(terms["expiry"]).all()
        and np.isclose(strike, terms["strike"], rtol=0, atol=1e-8).all()
    ):
        raise ValueError("OPRA definitions disagree with OCC symbol terms")


def normalize_options(
    trades_raw: Source,
    quotes_raw: Source,
    definitions_raw: Source | None = None,
    symbol: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Normalize OPRA TCBBO and CBBO-1s. Raw frames use decoded decimal-dollar prices.

    TCBBO includes the NBBO immediately before each reported trade. CBBO uses its
    interval end rather than the (possibly carried-forward) last trade timestamp.
    Trade condition and complex-leg tags are unavailable in the normalized schema.
    """
    trades = _option_book(_read_book(trades_raw, ("tcbbo",), trade=True), symbol)
    quotes = _option_book(_read_book(quotes_raw, ("cbbo-1s",), trade=False), symbol)
    _require(trades, ("price", "size"))
    if "action" in trades and not trades["action"].eq("T").all():
        raise ValueError("Expected trade-only TCBBO")
    trades["price"] = _price(trades["price"])
    trades["size"] = pd.to_numeric(trades["size"])
    if definitions_raw is not None:
        contracts = pd.Index(
            pd.concat([trades["contract"], quotes["contract"]]).unique()
        )
        _check_definitions(definitions_raw, contracts)
    trade_columns = [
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
    ]
    quote_columns = ["ts", "contract", "bid", "ask"]
    return (
        trades[trade_columns].sort_values("ts", kind="stable", ignore_index=True),
        quotes[quote_columns].sort_values("ts", kind="stable", ignore_index=True),
    )


def normalize_stocks(raw: Source, symbol: str | None = None) -> pd.DataFrame:
    """Normalize equity BBO-1s or CBBO-1s from a single consistent equity feed."""
    stocks = _read_book(raw, ("bbo-1s", "cbbo-1s"), trade=False)
    if symbol is not None:
        stocks = stocks.loc[stocks["symbol"].eq(symbol)]
    return stocks[["ts", "symbol", "bid", "ask"]].sort_values(
        "ts", kind="stable", ignore_index=True
    )
