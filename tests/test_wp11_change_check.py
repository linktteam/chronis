"""WP11 step 3b: change_check. Made-up data only."""
import numpy as np
import pytest

from backbone.hssm import change_check as C


def _dense_scores(r, U, present, phi, cand):
    H = np.zeros((len(present), len(cand)))
    for j, (s, e) in enumerate(cand):
        H[s:e, j] = 1.0
    Q = C._quasi_difference(H, present, phi)
    Q = Q - U @ (U.T @ Q)
    n = np.sqrt((Q ** 2).sum(0))
    return np.where(n > 1e-4, (r @ Q) / np.maximum(n, 1e-4), 0.0)


@pytest.mark.parametrize("phi", [0.0, 0.3, 0.9])
def test_running_sums_equal_the_column_by_column_search(phi):
    g = np.random.default_rng(3)
    present = g.random(80) > 0.1
    dow = np.arange(80) % 7
    U = np.linalg.svd(C._quasi_difference(C._design(present, dow, 0, [(20, 40)]), present, phi), full_matrices=False)[0]
    r = g.normal(size=int(present.sum()))
    r -= U @ (U.T @ r)
    cand = C._candidates(present)
    assert np.allclose(C._scores(r, U, present, phi, cand), _dense_scores(r, U, present, phi, cand), atol=1e-8)
