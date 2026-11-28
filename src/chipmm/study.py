from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

# Option features describe the prevailing book at the print. The incoming
# side is an input to separate bid/ask scores, never a direction forecast.
_FEATURES = (
    "own_return",
    "market_return",
    "spread",
    "option_mid",
    "delta",
    "dte",
    "abs_log_moneyness",
)
_REQUIRED = {
    "ts",
    "session",
    "symbol",
    "contract",
    "side",
    "option_mid",
    "spread",
    "own_return",
    "market_return",
    "peer_return",
    "delta",
    "target",
    "size",
    "raw_target",
    "stock_spread",
    "dte",
    "abs_log_moneyness",
}


def _design(frame: pd.DataFrame, peers: bool, symbols: tuple[str, ...]) -> np.ndarray:
    side = frame["side"].to_numpy(dtype=float)
    columns = [side]
    for name in (*_FEATURES, *(("peer_return",) if peers else ())):
        value = frame[name].to_numpy(dtype=float)
        columns.extend((value, side * value))
    local_time = frame["ts"].dt.tz_convert("America/New_York").dt
    minutes_from_open = local_time.hour * 60 + local_time.minute - 570
    columns.extend((minutes_from_open, minutes_from_open**2))
    columns.extend(
        (frame["symbol"] == symbol).to_numpy(dtype=float) for symbol in symbols
    )
    for name in ("own_return", "market_return"):
        move = frame[name].to_numpy(dtype=float)
        columns.extend(
            (np.abs(move), side * frame["delta"].to_numpy(dtype=float) * move)
        )
    if peers:
        columns.append(
            side
            * frame["delta"].to_numpy(dtype=float)
            * frame["peer_return"].to_numpy(dtype=float)
        )
    return np.column_stack(columns)


def _fit(train: pd.DataFrame, y: np.ndarray, peers: bool, ridge: float = 10.0):
    symbols = tuple(sorted(train["symbol"].unique()))
    x = _design(train, peers, symbols)
    center = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale < 1e-12] = 1.0
    x -= center
    x /= scale
    # Centering leaves the intercept unpenalized. Ridge stabilizes the small
    # normal system and avoids constructing a second trade-by-feature matrix.
    intercept = y.mean()
    gram = x.T @ x + ridge * np.eye(len(center))
    coef = np.linalg.solve(gram, x.T @ (y - intercept))
    return center, scale, intercept, coef, symbols


def _predict(frame: pd.DataFrame, model, peers: bool) -> np.ndarray:
    center, scale, intercept, coef, symbols = model
    x = _design(frame, peers, symbols)
    x -= center
    x /= scale
    return intercept + x @ coef


def _daily_difference(
    frame: pd.DataFrame, first: np.ndarray, second: np.ndarray, outcome: np.ndarray
) -> np.ndarray:
    # Per-session contribution includes zeros for sessions with no selected trades.
    work = pd.DataFrame(
        {
            "session": frame["session"].to_numpy(),
            "difference": (first.astype(float) - second.astype(float)) * outcome,
        }
    )
    return work.groupby("session", sort=True)["difference"].sum().to_numpy()


def _interval(
    values: np.ndarray, samples: int, rng: np.random.Generator
) -> list[float]:
    if len(values) < 2:
        return [float("nan"), float("nan")]
    # Resample whole days, preserving within-day dependence and paired strategies.
    means = np.empty(samples)
    for i in range(samples):
        means[i] = rng.choice(values, size=len(values), replace=True).mean()
    return [float(v) for v in np.quantile(means, [0.025, 0.975])]


def evaluate(
    events: pd.DataFrame,
    *,
    holdout_start: str,
    trade_rates: tuple[float, ...] = (0.5, 0.75, 0.9),
    bootstrap_samples: int = 500,
    seed: int = 0,
    fee_per_share: float = 0.0,
    hedge_spread_fraction: float = 0.5,
    fill_model: str = "all",
) -> dict[str, Any]:
    """Compare event-filtered markouts using a chronological train/calibrate/test split.

    A row represents an observed trade. Scores can be calculated for both sides
    before a trade, but observed trades do not reveal queue position or new fills.
    Outputs are conditional trade-selection diagnostics, not simulated desk P&L.
    Target is maker markout per option share including the edge at the observed
    trade and the delta hedge's underlying price move. Fee and one hedge spread
    charge are subtracted below; no closing hedge or inventory costs are inferred.
    """
    missing = _REQUIRED - set(events.columns)
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")
    if fill_model != "all":
        raise ValueError(
            "Only observed-trade event selection is supported (fill_model='all')"
        )
    if (
        not np.isfinite([fee_per_share, hedge_spread_fraction]).all()
        or fee_per_share < 0
        or hedge_spread_fraction < 0
    ):
        raise ValueError("Costs must be nonnegative")
    if (
        bootstrap_samples < 2
        or not trade_rates
        or any(not 0 < r < 1 for r in trade_rates)
    ):
        raise ValueError(
            "Use at least two bootstrap samples and trade rates strictly between 0 and 1"
        )
    frame = events.copy()
    frame["ts"] = pd.to_datetime(frame["ts"], utc=True, errors="raise")
    if frame["ts"].isna().any():
        raise ValueError("Timestamp must be present")
    frame["session"] = frame["session"].astype(str)
    dates = pd.to_datetime(frame["session"], format="%Y-%m-%d", errors="raise")
    if not (dates.dt.strftime("%Y-%m-%d") == frame["session"]).all():
        raise ValueError("Session must be an ISO date")
    numeric = [
        "side",
        "option_mid",
        "spread",
        "own_return",
        "market_return",
        "peer_return",
        "delta",
        "target",
        "size",
        "raw_target",
        "stock_spread",
        "dte",
        "abs_log_moneyness",
    ]
    frame[numeric] = frame[numeric].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(frame[numeric].to_numpy(dtype=float)).all():
        raise ValueError(
            "Numeric data must be finite; filter missing observations first"
        )
    if not frame["side"].isin([-1, 1]).all() or (frame["size"] <= 0).any():
        raise ValueError("Side must be -1 or +1 and size must be positive")
    if (frame[["option_mid", "spread", "stock_spread"]] < 0).any().any():
        raise ValueError("Midpoints and spreads must be nonnegative")
    if not (
        frame["ts"].dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d")
        == frame["session"]
    ).all():
        raise ValueError("Session must match timestamp in New York")
    frame = frame.sort_values(["ts", "contract"], kind="stable").reset_index(drop=True)
    holdout = pd.Timestamp(holdout_start).strftime("%Y-%m-%d")
    sessions = sorted(frame["session"].unique())
    development = [s for s in sessions if s < holdout]
    test_days = [s for s in sessions if s >= holdout]
    if len(development) < 2 or not test_days:
        raise ValueError(
            "Need at least two development sessions and one holdout session"
        )
    calibration_count = max(1, int(np.ceil(len(development) * 0.2)))
    train_days, calibration_days = (
        development[:-calibration_count],
        development[-calibration_count:],
    )
    train = frame[frame.session.isin(train_days)].copy()
    calibration = frame[frame.session.isin(calibration_days)].copy()
    test = frame[frame.session.isin(test_days)].copy()

    def net(df: pd.DataFrame) -> np.ndarray:
        return (
            df["target"]
            - fee_per_share
            - hedge_spread_fraction * df["delta"].abs() * df["stock_spread"]
        ).to_numpy()

    train_y, test_y = net(train), net(test)
    raw_markout = test["raw_target"].to_numpy()
    hedge_markout = test["target"].to_numpy() - raw_markout
    half_spread = test["spread"].to_numpy() / 2
    paid_cost = test["target"].to_numpy() - test_y
    rng = np.random.default_rng(seed)
    scores = {}
    mse = {}
    for label, peers in (("baseline", False), ("peer", True)):
        model = _fit(train, train_y, peers)
        scores[label] = {
            "calibration": _predict(calibration, model, peers),
            "test": _predict(test, model, peers),
        }
        mse[label] = float(np.mean((scores[label]["test"] - test_y) ** 2))
    curves = []
    daily = []
    examples = []
    by_symbol = []
    by_earnings_regime = []
    for rate in trade_rates:
        selected = {}
        stats = {}
        for label in ("baseline", "peer"):
            threshold = float(np.quantile(scores[label]["calibration"], 1 - rate))
            keep = scores[label]["test"] >= threshold
            selected[label] = keep
            count = int(keep.sum())
            stats[label] = {
                "threshold": threshold,
                "selected_trades": count,
                "realized_trade_rate": float(keep.mean()),
                "mean_net_markout_per_share": float(test_y[keep].mean())
                if count
                else None,
                "net_markout_sum_per_share": float(test_y[keep].sum()),
                "size_weighted_markout": float(
                    np.sum(test_y[keep] * test["size"].to_numpy()[keep])
                ),
                "selected_contracts": float(test["size"].to_numpy()[keep].sum()),
                "mean_components_per_share": {
                    key: float(component[keep].mean()) if count else None
                    for key, component in (
                        ("spread_capture", half_spread),
                        ("option_repricing", raw_markout - half_spread),
                        ("stock_hedge", hedge_markout),
                        ("cost", -paid_cost),
                    )
                },
            }
        delta = _daily_difference(test, selected["peer"], selected["baseline"], test_y)
        ci = _interval(delta, bootstrap_samples, rng)
        # Retrospective ranking forces equal counts on this holdout. It uses the
        # holdout score distribution and is a diagnostic, not a deployable rule.
        matched_count = max(1, min(len(test), round(rate * len(test))))
        matched = {}
        for label in ("baseline", "peer"):
            order = np.argsort(-scores[label]["test"], kind="stable")
            kept = order[:matched_count]
            matched[label] = {
                "trades": matched_count,
                "mean_net_markout_per_share": float(test_y[kept].mean()),
            }
        for label in ("baseline", "peer"):
            daily_sums = pd.DataFrame(
                {
                    "session": test["session"].to_numpy(),
                    "value": selected[label].astype(float) * test_y,
                }
            )
            daily_sums = daily_sums.groupby("session")["value"].sum()
            stats[label]["worst_day_net_markout_sum_per_share"] = float(
                daily_sums.min()
            )
            tail_days = max(1, int(np.ceil(len(daily_sums) / 10)))
            stats[label]["worst_decile_mean_daily_sum_per_share"] = float(
                daily_sums.nsmallest(tail_days).mean()
            )
        if np.isclose(rate, 0.75):
            for field, output in (
                ("symbol", by_symbol),
                ("earnings_regime", by_earnings_regime),
            ):
                if field not in test:
                    continue
                for key, group in test.groupby(field, sort=True):
                    mask = test.index.isin(group.index)
                    item = {
                        field: str(key),
                        "observed_trades": len(group),
                        "sessions": group["session"].nunique(),
                    }
                    for label in ("baseline", "peer"):
                        keep = selected[label] & mask
                        item[label] = {
                            "selected_trades": int(keep.sum()),
                            "mean_net_markout_per_share": float(test_y[keep].mean())
                            if keep.any()
                            else None,
                        }
                    output.append(item)
        curves.append(
            {
                "requested_rate": float(rate),
                "retrospective_equal_count": matched,
                "baseline": stats["baseline"],
                "peer": stats["peer"],
                "paired_daily_sum_difference": float(delta.mean()),
                "paired_daily_sum_difference_ci95": ci
                if np.isfinite(ci).all()
                else None,
            }
        )
        for day in test_days:
            mask = test["session"].to_numpy() == day
            row = {"requested_rate": float(rate), "session": day}
            for label in ("baseline", "peer"):
                keep = selected[label] & mask
                row[label + "_trades"] = int(keep.sum())
                row[label + "_net_markout_sum_per_share"] = float(test_y[keep].sum())
            daily.append(row)
        # Counterexamples show selected trades whose inclusion differs between models.
        different = np.flatnonzero(selected["baseline"] != selected["peer"])
        if len(different):
            ordered = different[np.argsort(test_y[different])]
            for index in np.unique(np.concatenate((ordered[:3], ordered[-3:]))):
                row = test.iloc[index]
                examples.append(
                    {
                        "requested_rate": float(rate),
                        "ts": row["ts"].isoformat(),
                        "symbol": str(row["symbol"]),
                        "contract": str(row["contract"]),
                        "side": int(row["side"]),
                        "spread": float(row["spread"]),
                        "own_return": float(row["own_return"]),
                        "market_return": float(row["market_return"]),
                        "peer_return": float(row["peer_return"]),
                        "raw_markout_per_share": float(row["raw_target"]),
                        "net_markout_per_share": float(test_y[index]),
                        "baseline_selected": bool(selected["baseline"][index]),
                        "peer_selected": bool(selected["peer"][index]),
                    }
                )
    return {
        "method": "observed_trade_selection",
        "train_sessions": train_days,
        "calibration_sessions": calibration_days,
        "holdout_sessions": test_days,
        "counts": {
            "train": len(train),
            "calibration": len(calibration),
            "holdout": len(test),
        },
        "mean_squared_error": mse,
        "curves": curves,
        "daily": daily,
        "examples": examples,
        "by_symbol_at_75pct": by_symbol,
        "by_earnings_regime_at_75pct": by_earnings_regime,
        "assumptions": {
            "latency_simulated": False,
            "fill_model": fill_model,
            "fee_per_share": float(fee_per_share),
            "hedge_spread_fraction": float(hedge_spread_fraction),
            "note": "Observed trade filtering only; no queue, inventory, closing hedge, or latency simulation. Thresholds calibrated on development trades. Differences in holdout trade rate can affect comparisons.",
        },
    }
