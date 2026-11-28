"""Approximate hedge ratios from European option prices."""

import numpy as np
from scipy.special import ndtr


def infer_delta(option_mid, spot, strike, years, right, *, rate=0.0):
    """Invert BSM with no dividends, then return signed long-option delta.

    Inputs broadcast. Quotes outside the model bounds or implied-volatility
    bracket return NaN. The returned delta is frozen for one markout.
    """
    mid, spot, strike, years, right = np.broadcast_arrays(
        option_mid, spot, strike, years, right
    )
    mid, spot, strike, years = (
        value.astype(float) for value in (mid, spot, strike, years)
    )
    valid = (
        np.isfinite(mid)
        & np.isfinite(spot)
        & np.isfinite(strike)
        & np.isfinite(years)
        & (spot > 0)
        & (strike > 0)
        & (years > 0)
        & np.isin(right, ["C", "P"])
        & np.isfinite(rate)
    )
    result = np.full(mid.shape, np.nan)
    mid, spot, strike, years = (value[valid] for value in (mid, spot, strike, years))
    is_call = right[valid] == "C"
    discounted_strike = strike * np.exp(-rate * years)
    forward_log_moneyness = np.log(spot / strike) + rate * years
    root_time = np.sqrt(years)

    def price_and_delta(volatility):
        vol_time = volatility * root_time
        first = forward_log_moneyness / vol_time + vol_time / 2
        second = first - vol_time
        call_delta = ndtr(first)
        call_price = spot * call_delta - discounted_strike * ndtr(second)
        put_price = discounted_strike * ndtr(-second) - spot * ndtr(-first)
        return np.where(is_call, call_price, put_price), call_delta - ~is_call

    low = np.full(mid.shape, 0.0001)
    high = np.full(mid.shape, 5.0)
    bracketed = (price_and_delta(low)[0] < mid) & (mid < price_and_delta(high)[0])
    for _ in range(40):
        vol = (low + high) / 2
        too_low = price_and_delta(vol)[0] < mid
        low = np.where(too_low, vol, low)
        high = np.where(too_low, high, vol)
    delta = price_and_delta((low + high) / 2)[1]
    result[valid] = np.where(bracketed, delta, np.nan)
    return result
