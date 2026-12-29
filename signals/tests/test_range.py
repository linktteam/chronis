import math
import numpy as np
import pytest
from chronis_signals import constants as K, forecast
from chronis_signals.series import cuts, scales, target, team_value
from made_up import person


def brute(x, p, rows, c, n0):
    out = []
    for cut, _ in rows:
        sq = [(target(x, p, q.t) - v) ** 2 for q, v in rows if q.t + 7 <= cut.t and target(x, p, q.t) is not None]
        out.append(math.sqrt((n0 * (c * cut.sd) ** 2 + sum(sq)) / (n0 + len(sq))))
    return out


def setup(seed):
    X, p = person(seed, T=90, missing=0.35)
    x, p = np.where(p, X[:, 0], 0.0).tolist(), p.tolist()
    rows = [(c, team_value(c)) for c in cuts(x, p, 1)]
    return x, p, rows


@pytest.mark.parametrize("seed", range(4))
def test_scales_use_only_finished_windows(seed):
    x, p, rows = setup(seed)
    assert scales(x, p, rows, 0.6, 14) == pytest.approx(brute(x, p, rows, 0.6, 14), rel=1e-12)


@pytest.mark.parametrize("seed", range(4))
def test_harness_scales_equal_module_scales(seed):
    import lib, studies
    x, p, rows = setup(seed)
    r = lib.one_series(studies.Series("steps", x, p, 1))
    assert lib.scale(r, r["four"], 0.6, 14) == pytest.approx(scales(x, p, rows, 0.6, 14), rel=1e-12)


def test_range_is_built_from_the_constants():
    X, p = person(11)
    x = np.where(p, X[:, 0], 0.0).tolist()
    rows = [(c, team_value(c)) for c in cuts(x, p.tolist(), 0)]
    half = K.Z * scales(x, p.tolist(), rows, K.C, K.N0)[-1]
    f = forecast(X, p, 0).features[0]
    assert (f.high - f.value, f.value - f.low) == pytest.approx((half, half), rel=1e-10)
