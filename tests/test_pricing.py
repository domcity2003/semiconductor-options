import numpy as np
from scipy.special import ndtr

from chipmm.pricing import infer_delta


def test_inverts_prices_with_known_call_and_put_delta():
    vol_time = 0.4 * np.sqrt(14 / 365)
    mid = 100 * (ndtr(vol_time / 2) - ndtr(-vol_time / 2))
    actual = infer_delta([mid, mid], 100, 100, 14 / 365, ["C", "P"])
    np.testing.assert_allclose(actual, [ndtr(vol_time / 2), -ndtr(-vol_time / 2)])


def test_invalid_or_unbracketed_quotes():
    assert np.isnan(infer_delta([10, 110, np.nan], 100, 70, 0.1, "C")).all()
