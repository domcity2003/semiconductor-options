"""Build daily datasets and run a frozen conditional-markout comparison."""

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from .data import build_events
from .databento_io import normalize_options, normalize_stocks
from .study import evaluate
from .synthetic import PEERS, demo_sessions


def _read(path):
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    if path.suffix == ".csv":
        return pd.read_csv(path)
    raise ValueError(f"Expected CSV or Parquet: {path}")


def _daily_input(root, config):
    """Normalize one trading day at a time to bound the quote-join memory cost."""
    seen = set()
    for entry in sorted(config["sessions"], key=lambda row: row["date"]):
        day = entry["date"]
        if day in seen:
            raise ValueError(f"Duplicate session in manifest: {day}")
        seen.add(day)
        trades, quotes, stocks = (
            root / entry[key] for key in ("trades", "quotes", "stocks")
        )
        if entry.get("format", "canonical") == "databento":
            definitions = (
                root / entry["definitions"] if entry.get("definitions") else None
            )
            trade_frame, quote_frame = normalize_options(trades, quotes, definitions)
            stock_frame = normalize_stocks(stocks)
        elif entry.get("format", "canonical") == "canonical":
            trade_frame, quote_frame, stock_frame = map(_read, (trades, quotes, stocks))
        else:
            raise ValueError(f"Unknown input format for {day}")
        local_day = (
            pd.to_datetime(trade_frame["ts"], utc=True, format="mixed")
            .dt.tz_convert("America/New_York")
            .dt.strftime("%Y-%m-%d")
        )
        if (local_day != day).any():
            raise ValueError(f"Trade input includes dates outside session {day}")
        if "open" not in entry or "close" not in entry:
            raise ValueError(f"Manifest must specify exchange open and close for {day}")
        opens, closes = pd.Timestamp(entry["open"]), pd.Timestamp(entry["close"])
        if (
            opens.tzinfo is None
            or closes.tzinfo is None
            or opens >= closes
            or any(
                t.tz_convert("America/New_York").date().isoformat() != day
                for t in (opens, closes)
            )
        ):
            raise ValueError(f"Invalid exchange hours for {day}")
        session = {day: (opens, closes)}
        yield day, session, trade_frame, quote_frame, stock_frame


def _demo_input(peer_effect):
    for trades, quotes, stocks in demo_sessions(peer_effect=peer_effect):
        day = trades["ts"].iloc[0].tz_convert("America/New_York").date().isoformat()
        yield day, None, trades, quotes, stocks


def _run(inputs, *, config, source, output, audit_only=False):
    audits, event_chunks = [], []
    peers = config.get("peers", PEERS)
    earnings = config.get("earnings_reaction_sessions")
    for day, session, trades, quotes, stocks in inputs:
        events, audit = build_events(
            trades,
            quotes,
            stocks,
            peers,
            sessions=session,
            **config.get("event_settings", {}),
        )
        eligible = events["dte"].between(7, 28) & (events["abs_log_moneyness"] <= 0.05)
        audits.append(
            {"session": day, "eligible_universe": int(eligible.sum()), **audit}
        )
        eligible_events = events.loc[eligible].copy()
        if earnings is not None:
            reporters = set(earnings.get(day, []))
            regime = {
                symbol: (
                    "own_earnings"
                    if symbol in reporters
                    else "peer_earnings"
                    if reporters.intersection(basket)
                    else "other"
                )
                for symbol, basket in peers.items()
            }
            eligible_events["earnings_regime"] = eligible_events["symbol"].map(regime)
        event_chunks.append(eligible_events)
    if not event_chunks:
        raise ValueError("No input sessions")
    events = pd.concat(event_chunks, ignore_index=True)
    report = {"method": "coverage_only"}
    if not audit_only:
        report = evaluate(
            events,
            holdout_start=config["holdout_start"],
            **config.get("study_settings", {}),
        )
    report["source"] = source
    report["event_settings"] = config.get("event_settings", {})
    report["coverage"] = audits
    output.mkdir(parents=True, exist_ok=True)
    events.to_parquet(output / "events.parquet", index=False)
    (output / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    if not audit_only:
        (output / "report.md").write_text(_markdown(report), encoding="utf-8")
    print(f"{source['type']} | {len(events):,} eligible events | output {output}")


def _format(value, digits=2):
    return "—" if value is None else f"{value:.{digits}f}"


def _markdown(report):
    source = report["source"]["type"]
    start, end = report["holdout_sessions"][0], report["holdout_sessions"][-1]
    counts = report["counts"]
    lines = [
        "# Conditional markout comparison",
        "",
        (
            f"Source **{source}**. Holdout **{start} to {end}**. "
            f"Training {counts['train']:,}, calibration {counts['calibration']:,}, "
            f"holdout {counts['holdout']:,} observed trades."
        ),
        "",
        "Thresholds were frozen before the holdout. Markouts use option midpoint exits.",
        "A proposed quote can be scored on either side. The observed print determines",
        "which side enters the comparison. Queue position and desk P&L are unobserved.",
        "",
        "| Target retention | Baseline actual | Peer actual | Baseline ¢ / share | Peer ¢ / share |",
        "|---:|---:|---:|---:|---:|",
    ]
    for row in report["curves"]:
        baseline, peer = row["baseline"], row["peer"]
        means = [item["mean_net_markout_per_share"] for item in (baseline, peer)]
        means = [_format(mean * 100 if mean is not None else None) for mean in means]
        lines.append(
            f"| {row['requested_rate']:.0%} | {baseline['realized_trade_rate']:.1%} | "
            f"{peer['realized_trade_rate']:.1%} | {means[0]} | {means[1]} |"
        )
    primary = next(
        (row for row in report["curves"] if row["requested_rate"] == 0.75), None
    )
    if primary is not None:
        matched = primary["retrospective_equal_count"]
        delta = 100 * (
            matched["peer"]["mean_net_markout_per_share"]
            - matched["baseline"]["mean_net_markout_per_share"]
        )
        equal_count = matched["peer"]["trades"]
        lines += [
            "",
            (
                f"At the 75% target, each model retained {equal_count:,} prints in the "
                f"retrospective equal-count check. Peer minus baseline was **{delta:+.2f}¢** per share."
            ),
            "This check uses holdout score ranks. Frozen thresholds determine the table above.",
        ]
    lines += [
        "",
        "See `report.json` for paired day-level comparisons, coverage and trade examples.",
    ]
    if source == "synthetic":
        lines += [
            "",
            "All prices and trades are fictional. This run exercises the code.",
        ]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("demo", help="Run deterministic fictional data")
    demo.add_argument("--null", action="store_true", help="Remove planted peer impact")
    demo.add_argument("--output", type=Path, default=Path("runs/demo"))
    for name, help_text in (
        ("run", "Run the frozen study on locally acquired market data"),
        ("audit", "Build events and measure coverage before evaluating any signal"),
    ):
        command = commands.add_parser(name, help=help_text)
        command.add_argument("manifest", type=Path)
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "demo":
            config = {
                "holdout_start": "2025-03-24",
                "study_settings": {"fee_per_share": 0.005},
            }
            source = {
                "type": "synthetic",
                "peer_effect_planted": not args.null,
                "seed": 420,
            }
            _run(
                _demo_input(not args.null),
                config=config,
                source=source,
                output=args.output,
            )
        else:
            raw = args.manifest.read_bytes()
            config = json.loads(raw)
            source = {
                "type": "user-supplied",
                "manifest_sha256": hashlib.sha256(raw).hexdigest(),
            }
            _run(
                _daily_input(args.manifest.parent, config),
                config=config,
                source=source,
                output=args.output,
                audit_only=args.command == "audit",
            )
    except (KeyError, OSError, ValueError) as exc:
        parser.exit(1, f"chipmm: {exc}\n")


if __name__ == "__main__":
    main()
