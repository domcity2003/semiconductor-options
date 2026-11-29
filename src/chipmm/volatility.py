"""End-of-day semiconductor implied-volatility study."""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from itertools import pairwise
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np
import pandas as pd

SOURCE = "https://www.dolthub.com/api/v1alpha1/post-no-preference/options"
REVISION = "g62ld6ke9mq3k00pk6bkjkl1kubrk6rt"
MARKET_SOURCE = (
    "https://cdn.cboe.com/api/global/us_indices/daily_prices/VXN_History.csv"
)
CHIPS = ("NVDA", "AMD", "AVGO", "MU")
START = "2022-01-01"
SPLIT = pd.Timestamp("2025-01-01")
END = "2026-07-01"


def query(statement: str) -> list[dict]:
    sql = " ".join(statement.split())
    try:
        with urlopen(
            f"{SOURCE}/master?{urlencode({'q': sql})}", timeout=25
        ) as response:
            result = json.load(response)
    except HTTPError as error:
        raise RuntimeError(error.read().decode("utf-8", errors="replace")) from error
    if result["query_execution_status"] != "Success":
        raise RuntimeError(result["query_execution_message"])
    return result["rows"]


def download(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    ref_path = folder / "source.txt"
    if ref_path.exists() and ref_path.read_text().strip() != REVISION:
        raise ValueError(f"Cache in {folder} uses a different DoltHub revision")
    ref_path.write_text(REVISION + "\n")
    market = folder / "cboe-vxn.csv"
    if not market.exists():
        with urlopen(MARKET_SOURCE, timeout=25) as response:
            temporary = market.with_suffix(".tmp")
            temporary.write_bytes(response.read())
            temporary.replace(market)
    symbols = ", ".join(f"'{symbol}'" for symbol in CHIPS)

    def fetch(start: pd.Timestamp, stop: pd.Timestamp) -> list[dict]:
        dates = ", ".join(
            f"'{date.date()}'" for date in pd.bdate_range(start, stop, inclusive="left")
        )
        if not dates:
            return []
        try:
            rows = query(
                f"""
                WITH ranked AS (
                    SELECT date, act_symbol, expiration, strike, call_put, vol, delta, bid, ask,
                           ROW_NUMBER() OVER (
                               PARTITION BY date, act_symbol, expiration, call_put
                               ORDER BY ABS(ABS(delta) - 0.5), (ask - bid) / (ask + bid), strike
                           ) AS quote_rank
                    FROM option_chain AS OF '{REVISION}'
                    WHERE date IN ({dates})
                      AND act_symbol IN ({symbols}) AND DATEDIFF(expiration,date) BETWEEN 14 AND 50
                      AND call_put IN ('Call', 'Put') AND ABS(delta) BETWEEN 0.35 AND 0.65
                      AND bid > 0 AND ask >= bid AND (ask - bid) / (ask + bid) <= 0.15
                      AND vol > 0 AND vol <= 3
                )
                SELECT date, act_symbol, expiration, strike, call_put, vol, delta, bid, ask
                FROM ranked WHERE quote_rank = 1
                ORDER BY date, act_symbol, expiration, call_put
            """,
            )
            if len(rows) < 1000:
                return rows
        except (OSError, RuntimeError):
            if (stop - start).days <= 1:
                raise
        if (stop - start).days <= 1:
            raise ValueError(f"Results exceed pagination threshold for {start.date()}")
        midpoint = start + pd.Timedelta(int((stop - start).days) // 2, unit="D")
        return fetch(start, midpoint) + fetch(midpoint, stop)

    def cache(window: tuple[pd.Timestamp, pd.Timestamp]) -> None:
        start, stop = window
        path = folder / f"{start:%Y-%m}.json"
        if path.exists():
            return
        rows = fetch(start, stop)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(rows, separators=(",", ":")), encoding="utf-8")
        temporary.replace(path)
        print(f"{start:%Y-%m}: {len(rows):,} quotes", flush=True)

    months = pd.date_range(START, END, freq="MS")
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(cache, pairwise(months)))


def surface(quotes: pd.DataFrame) -> pd.DataFrame:
    quotes = quotes.assign(
        date=pd.to_datetime(quotes["date"]),
        dte=(
            pd.to_datetime(quotes["expiration"]) - pd.to_datetime(quotes["date"])
        ).dt.days,
        variance=pd.to_numeric(quotes["vol"]) ** 2,
    )
    one_right = (
        quotes.pivot(
            index=["date", "act_symbol", "dte"], columns="call_put", values="variance"
        )
        .reindex(columns=["Call", "Put"])
        .dropna()
    )
    values = one_right.mean(axis=1).rename("variance").reset_index()
    results = []
    for (date, symbol), group in values.groupby(["date", "act_symbol"]):
        group = group.sort_values("dte")
        if group["dte"].iloc[0] <= 30 <= group["dte"].iloc[-1]:
            total_variance = np.interp(
                30, group["dte"], group["variance"] * group["dte"]
            )
            results.append((date, symbol, np.sqrt(total_variance / 30)))
    return (
        pd.DataFrame(results, columns=["date", "symbol", "iv"])
        .pivot(index="date", columns="symbol", values="iv")
        .reindex(
            index=pd.DatetimeIndex(quotes["date"].unique(), name="date").sort_values(),
            columns=CHIPS,
        )
    )


def panel(iv: pd.DataFrame) -> pd.DataFrame:
    # Shift on the union of available snapshot dates, before applying completeness filters.
    change = iv.diff() * 100
    gaps = iv.index.to_series().diff().dt.days
    target = change.shift(-1).where(gaps.shift(-1).between(1, 5), axis=0)
    change = change.where(gaps.between(1, 5), axis=0)
    rows = []
    for symbol in CHIPS:
        peers = [peer for peer in CHIPS if peer != symbol]
        rows.append(
            pd.DataFrame(
                {
                    "date": iv.index,
                    "target_date": iv.index.to_series().shift(-1),
                    "symbol": symbol,
                    "own_iv": iv[symbol] * 100,
                    "own_change": change[symbol],
                    "market_iv": iv["VXN"] * 100,
                    "market_change": change["VXN"],
                    "peer_change": change[peers].mean(axis=1, skipna=False),
                    "target": target[symbol],
                }
            )
        )
    return pd.concat(rows, ignore_index=True).dropna().sort_values(["date", "symbol"])


def evaluate(rows: pd.DataFrame) -> dict:
    train = rows[rows["target_date"] < SPLIT]
    test = rows[rows["date"] >= SPLIT].copy()
    train_counts = train.groupby("symbol").size().reindex(CHIPS, fill_value=0)
    test_counts = test.groupby("symbol").size().reindex(CHIPS, fill_value=0)
    if (train_counts < 60).any() or (test_counts < 40).any():
        raise ValueError("Each chip requires at least 60 development and 40 test observations")
    baseline = ["own_iv", "own_change", "market_iv", "market_change"]
    for label, factors in [
        ("baseline", baseline),
        ("peers", [*baseline, "peer_change"]),
    ]:
        for symbol in CHIPS:
            training = train[train["symbol"] == symbol]
            testing = test["symbol"] == symbol
            coefficients = np.linalg.lstsq(
                np.c_[np.ones(len(training)), training[factors]],
                training["target"],
                rcond=None,
            )[0]
            test.loc[testing, label] = (
                np.c_[np.ones(testing.sum()), test.loc[testing, factors]] @ coefficients
            )
    test["unchanged"] = 0.0
    models = ["unchanged", "baseline", "peers"]
    losses = test[models].sub(test["target"], axis=0).abs()
    by_date = pd.DataFrame(
        {"date": test["date"], "loss_gain": losses["baseline"] - losses["peers"]}
    )
    daily = by_date.groupby("date")["loss_gain"].mean().to_numpy()
    rng = np.random.default_rng(729)
    block = 10
    starts = rng.integers(
        0, len(daily) - block + 1, size=(4000, int(np.ceil(len(daily) / block)))
    )
    samples = daily[
        (starts[..., None] + np.arange(block)).reshape(4000, -1)[:, : len(daily)]
    ]
    test_dates = test.drop_duplicates("date")
    horizons = (test_dates["target_date"] - test_dates["date"]).dt.days
    return {
        "train": {
            "dates": train["date"].nunique(),
            "observations": len(train),
            "observations_by_symbol": train_counts.to_dict(),
        },
        "test": {
            "dates": test["date"].nunique(),
            "observations": len(test),
            "observations_by_symbol": test_counts.to_dict(),
            "first_signal_date": str(test["date"].min().date()),
            "last_target_date": str(test["target_date"].max().date()),
            "horizon_calendar_days": horizons.value_counts().sort_index().to_dict(),
        },
        "mae_vol_points": losses.mean().to_dict(),
        "per_symbol_mae": losses.groupby(test["symbol"]).mean().to_dict(orient="index"),
        "per_year_mae": losses.groupby(test["date"].dt.year)
        .mean()
        .to_dict(orient="index"),
        "date_weighted_mae_gain": float(daily.mean()),
        "date_weighted_mae_gain_ci95": np.quantile(
            samples.mean(axis=1), [0.025, 0.975]
        ).tolist(),
        "rmse_vol_points": test[models]
        .sub(test["target"], axis=0)
        .pow(2)
        .mean()
        .pow(0.5)
        .to_dict(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("data/eod"))
    parser.add_argument("--output", type=Path, default=Path("runs/eod"))
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    if args.download:
        download(args.cache)
    if (args.cache / "source.txt").read_text().strip() != REVISION:
        raise ValueError(f"Expected options archive revision {REVISION}")
    months = pd.date_range(START, END, freq="MS")[:-1]
    paths = [args.cache / f"{month:%Y-%m}.json" for month in months]
    quotes = pd.DataFrame(
        row
        for path in paths
        for row in json.loads(path.read_bytes())
        if row["act_symbol"] in CHIPS
    )
    market = pd.read_csv(
        args.cache / "cboe-vxn.csv", index_col="DATE", parse_dates=["DATE"]
    )
    vxn = market.loc[START:"2026-06-30", "CLOSE"].div(100).rename("VXN").dropna()
    iv = surface(quotes).join(vxn, how="inner")
    result = evaluate(panel(iv))
    result["source_commit"] = REVISION
    result["quote_rows"] = len(quotes)
    result["iv_observations"] = iv.count().to_dict()
    result["input_sha256"] = hashlib.sha256(
        quotes.to_csv(index=False).encode() + vxn.to_csv().encode()
    ).hexdigest()
    args.output.mkdir(parents=True, exist_ok=True)
    report = json.dumps(result, indent=2) + "\n"
    (args.output / "summary.json").write_text(report)
    print(report, end="")


if __name__ == "__main__":
    main()
