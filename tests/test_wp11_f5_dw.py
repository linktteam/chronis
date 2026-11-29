"""WP11 F5 Part 3a: the label-free prototype DW1 (`f5_dw.py`), its wiring into the study scripts, and the dwell diagnosis helpers (`f5_dwell.py`)."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "integration_report", "wp11", "scripts"))
import f5_dw as W  # noqa: E402


def _correlated(seed=0, T=150, F=12):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(F, F))
    C = A @ A.T / F + 0.1 * np.eye(F)
    reg = np.repeat([0, 1, 2, 0, 1], T // 5)
    mu = rng.normal(0, 3, (3, F))
    return mu[reg] + rng.normal(size=(T, F)) @ np.linalg.cholesky(C).T, reg, C


def test_differences_use_only_consecutive_present_fitting_rows():
    X = np.arange(12, dtype=float).reshape(6, 2) ** 2
    X[2] = np.nan
    D = W.consecutive_differences(X)
    assert D.shape == (3, 2)                                            # pairs (0,1), (3,4), (4,5)
    assert np.allclose(D[0], X[1] - X[0]) and np.allclose(D[1], X[4] - X[3])
    D2 = W.consecutive_differences(X, fit_rows=np.array([1, 1, 1, 1, 1, 0], dtype=bool))
    assert D2.shape == (2, 2)
    X[4, 1] = np.nan                                                     # a partially missing row is not used either
    assert W.consecutive_differences(X).shape == (1, 2)


def test_dw1_decorrelates_the_within_regime_noise_without_labels():
    X, reg, C = _correlated()
    Y, Wm = W.diff_whiten(X)
    res = np.vstack([Y[reg == r] - Y[reg == r].mean(axis=0) for r in range(3)])
    c = np.cov(res.T)
    corr = c / np.sqrt(np.outer(np.diag(c), np.diag(c)))
    raw = np.vstack([X[reg == r] - X[reg == r].mean(axis=0) for r in range(3)])
    craw = np.corrcoef(raw.T)
    off = ~np.eye(12, dtype=bool)
    assert np.abs(corr[off]).max() < 0.35 and np.abs(craw[off]).max() > 0.5
    assert 0.3 < np.diag(c).mean() < 0.8                                  # differences have twice the noise variance: about one half after whitening


def test_dw1_keeps_absent_rows_absent_and_is_deterministic():
    X, _, _ = _correlated()
    X[[3, 70]] = np.nan
    X[10, 4] = np.nan
    Y1, W1 = W.diff_whiten(X)
    Y2, W2 = W.diff_whiten(X)
    assert np.isnan(Y1[[3, 70, 10]]).all() and not np.isnan(np.delete(Y1, [3, 10, 70], axis=0)).any()
    assert np.array_equal(Y1, Y2, equal_nan=True) and np.array_equal(W1, W2)


def test_dw1_uses_only_the_fitting_rows_for_the_estimate():
    X, _, _ = _correlated()
    rows = np.arange(len(X)) < 120
    Xb = X.copy()
    Xb[120:] *= 50.0                                                     # changing the held-out rows must not change the transform
    _, Wa = W.diff_whiten(X, fit_rows=rows)
    _, Wb = W.diff_whiten(Xb, fit_rows=rows)
    assert np.array_equal(Wa, Wb)


def test_dw1_is_robust_to_the_differences_that_cross_a_regime_change():
    X, reg, _ = _correlated()
    _, Wm = W.diff_whiten(X)
    D = W.consecutive_differences(X)
    plain = W.whitening_matrix(np.cov(D.T))                              # without the robust step the jumps inflate the estimate
    jump = X[30] - X[29]
    assert np.linalg.norm(jump @ Wm) > np.linalg.norm(jump @ plain)


def test_dw1_refuses_too_few_pairs_and_floors_eigenvalues():
    with pytest.raises(ValueError):
        W.diff_whiten(np.random.default_rng(0).normal(size=(10, 12)))
    C = np.diag([1.0, 1e-12])
    Wm = W.whitening_matrix(C)
    assert np.isfinite(Wm).all() and Wm[1, 1] == pytest.approx(1 / np.sqrt(W.EIG_FLOOR))
    assert (W.IDENTITY, W.MCD_RANDOM_STATE, W.EIG_FLOOR) == ("baseline+dw1", 0, 1e-6)


def test_the_pack_arm_dw_ignores_the_planted_labels():
    import f5_pack as P
    X, reg, _ = _correlated()
    a, kept = P.apply_arm("DW", X, reg)
    b, _ = P.apply_arm("DW", X, np.zeros_like(reg))
    assert kept is None and np.array_equal(a, b) and "DW" in P.ARMS


def test_own_generator_cells_with_a_transform_or_stored_states():
    import f5_k_range as S
    dw = S.jobs_for_cell("2:120:B:DW")
    st = S.jobs_for_cell("3:120:A:S")
    plain = S.jobs_for_cell("3:120:A")
    assert len(dw) == 18 and all(j["tf"] == "DW" and j["planted_k"] == 2 and j["arm"] == "B" for j in dw)
    assert all(j["states"] is True and "tf" not in j for j in st)
    assert all("tf" not in j and "states" not in j for j in plain)        # the stored baseline cells keep their keys
    with pytest.raises(AssertionError):
        S.jobs_for_cell("3:120:A:XX")


def test_dwell_planted_start_and_reading():
    import f5_dwell as Dw
    X, reg, _ = _correlated()
    st = Dw.planted_start(X, reg, np.ones(len(X), dtype=bool))
    assert st["mu"].shape == (3, 12) and st["var"].shape == (3, 12) and np.allclose(st["A"].sum(axis=1), 1.0) and np.allclose(np.diag(st["A"]), 0.0)
    assert st["dur_mu"] == pytest.approx(np.full(3, np.log(30.0))) and (st["dur_sigma"] >= Dw.SIGMA_FLOOR).all()
    assert Dw.planted_runs([0, 0, 1, 1, 1, 0]) == [2, 3, 1]
    assert Dw.reading(7, 3, 10) == "OPTIMISATION PROBLEM" and Dw.reading(6, 4, 10) == "MIXED" and Dw.reading(2, 7, 10) == "MODEL PREFERS SWITCHING"
