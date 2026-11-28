"""Generate deterministic, fictional inputs with an optional known peer effect."""

from datetime import timedelta

import numpy as np
import pandas as pd

PEERS = {"NVDA": ("AMD", "AVGO"), "AMD": ("NVDA", "AVGO"), "AVGO": ("NVDA", "AMD")}
SYMBOLS = (*PEERS, "QQQ")


def demo_sessions(*, seed=420, peer_effect=True):
    """Yield schema-compatible days and their known ground-truth configuration."""
    rng = np.random.default_rng(seed)
    for day in pd.bdate_range("2025-02-03", periods=48):
        start = (
            (day + timedelta(hours=10))
            .tz_localize("America/New_York")
            .tz_convert("UTC")
        )
        timeline = pd.date_range(start, periods=2040, freq="1s")
        common = rng.normal(0, 0.013, (len(timeline), 1))
        idiosyncratic = rng.normal(0, 0.027, (len(timeline), len(SYMBOLS)))
        spot = 100 + np.cumsum(common + idiosyncratic, axis=0)
        stocks = pd.concat(
            [
                pd.DataFrame(
                    {
                        "ts": timeline,
                        "symbol": name,
                        "bid": spot[:, i] - 0.01,
                        "ask": spot[:, i] + 0.01,
                    }
                )
                for i, name in enumerate(SYMBOLS)
            ],
            ignore_index=True,
        )
        trade_rows, quote_rows = [], []
        for i, name in enumerate(PEERS):
            peer_indices = [SYMBOLS.index(peer) for peer in PEERS[name]]
            expiry = (day + timedelta(days=14)).date().isoformat()
            for j in range(320 + i * 5, len(timeline) - 60, 40):
                right = str(rng.choice(["C", "P"]))
                delta = 0.5 if right == "C" else -0.5
                side = int(rng.choice([-1, 1]))
                contract = f"{name}-{expiry}-100-{right}"
                mid = round(3 + delta * (spot[j, i] - 100), 2)
                spread = float(rng.choice([0.04, 0.06, 0.08]))
                bid, ask = round(mid - spread / 2, 2), round(mid + spread / 2, 2)
                peer_move = np.mean(
                    spot[j - 2, peer_indices] - spot[j - 302, peer_indices]
                )
                drift = rng.normal(0, 0.065)
                if peer_effect:
                    drift += 0.28 * peer_move
                trade_rows.append(
                    (
                        timeline[j],
                        name,
                        contract,
                        100,
                        expiry,
                        right,
                        ask if side == 1 else bid,
                        1,
                        bid,
                        ask,
                        delta,
                    )
                )
                for horizon in (5, 30):
                    future_mid = (
                        mid + delta * (spot[j + horizon, i] - spot[j, i]) + drift
                    )
                    quote_rows.append(
                        (
                            timeline[j + horizon],
                            contract,
                            future_mid - spread / 2,
                            future_mid + spread / 2,
                        )
                    )
        trades = pd.DataFrame(
            trade_rows,
            columns=[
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
            ],
        )
        quotes = pd.DataFrame(quote_rows, columns=["ts", "contract", "bid", "ask"])
        yield trades, quotes, stocks
