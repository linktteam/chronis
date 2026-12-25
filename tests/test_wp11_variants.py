"""WP11 F5: the opt-in engine variants in product code (`backbone/hssm/variants.py`, `fit_hssm(model_type=...)`). Default path unchanged (bit-identity batteries)."""
import contextlib
import io
import logging
import warnings

import numpy as np
import pytest

from backbone.hssm import variants as V
from backbone.hssm.config import ColdStartConfig
from backbone.hssm.fitting import fit_hssm


def _data(seed=0, T=150, F=6, D=20.0, sep=2.5, corr=True):
    rng = np.random.default_rng(seed)
    reg, r = [], 0
    while len(reg) < T:
        reg += [r] * int(rng.geometric(1 / D))
        r = (r + 1 + int(rng.integers(0, 2))) % 3
    reg = np.asarray(reg[:T])
    mu = rng.normal(0, sep, (3, F))
    L = np.linalg.cholesky(np.full((F, F), 0.6) + 0.4 * np.eye(F)) if corr else np.eye(F)
    return mu[reg] + rng.normal(size=(T, F)) @ L.T, reg


def _fit(X, **kw):
    logging.disable(logging.CRITICAL)
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        warnings.simplefilter("ignore")
        return fit_hssm(X, n_initializations=3, max_iter=40, random_seed=0, allow_fast_test_fit=True, config=ColdStartConfig(min_present_sessions=1), **kw)


def test_known_model_types_and_refusal_of_an_unknown_name():
    assert V.KNOWN_MODEL_TYPES == ("baseline", "baseline+dw1", "baseline+dw1+b1", "baseline+dw1+b1+tf", "dual_timescale", "dual", "full_hssm")
    for name in V.KNOWN_MODEL_TYPES:
        assert V.require_known_model_type(name) == name
    for bad in ("baseline+foo", "", "Baseline", None, "baseline+b1"):
        with pytest.raises(ValueError):
            V.require_known_model_type(bad)


def test_fit_hssm_refuses_an_unknown_model_type_before_fitting():
    X, _ = _data()
    with pytest.raises(ValueError, match="unknown HSSM model_type"):
        fit_hssm(X, model_type="baseline+dw2")


def test_dw1_is_the_study_transform_and_uses_the_calendar_lattice():
    import os
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "integration_report", "wp11", "scripts"))
    import f5_dw
    X, _ = _data()
    X[[4, 40]] = np.nan
    Y, W = V.dw1_transform(X)
    Ys, Ws = f5_dw.diff_whiten(X)
    assert np.array_equal(W, Ws) and np.array_equal(Y, Ys, equal_nan=True)
    ts = np.arange(150.0)
    ts[75:] += 10                                                        # a 10-day gap: rows 74 and 75 are not consecutive days
    D_rows = V.consecutive_differences(X)
    D_cal = V.consecutive_differences(V.calendar_rows(X, ts))
    assert len(D_cal) == len(D_rows) - 1


def test_dw1_makes_a_row_with_any_missing_feature_missing():
    X, _ = _data()
    X[10, 2] = np.nan
    Y, _ = V.dw1_transform(X)
    assert np.isnan(Y[10]).all() and not np.isnan(Y[11]).any()


def test_b1_time_scale_fallback_and_dwell_formula():
    rng = np.random.default_rng(0)
    assert V.persistence_tau(rng.normal(size=(150, 6))) is None
    X, _ = _data()
    tau = V.persistence_tau(V.dw1_transform(X)[0])
    assert tau is not None and tau > 1.0
    assert V.b1_mean_dwell(10.0, 3, 45) == pytest.approx(1.5 / (1 - np.exp(-0.1)))
    assert V.b1_mean_dwell(10.0, 2, 45) == pytest.approx(2.0 / (1 - np.exp(-0.1)))
    assert V.b1_mean_dwell(0.1, 3, 45) == V.B1_D_MIN and V.b1_mean_dwell(1e6, 3, 45) == 45
    assert (V.B1_LAGS, V.B1_R_MIN, V.B1_MIN_LAGS, V.B1_LOG_SD, V.MCD_RANDOM_STATE, V.EIG_FLOOR) == (tuple(range(1, 11)), 0.05, 3, 0.5, 0, 1e-6)


def test_fixed_dwell_model_keeps_its_dwell_and_counts_fewer_parameters():
    from backbone.hssm.model import GaussianHSMM
    X, _ = _data(1)
    m = V.fixed_dwell_class(12.0)(n_regimes=3, n_features=X.shape[1], max_duration=45, seed=2).fit(X, n_iter=30)
    b = GaussianHSMM(n_regimes=3, n_features=X.shape[1], max_duration=45, seed=2).fit(X, n_iter=30)
    assert np.allclose(np.exp(np.asarray(m.dur_mu) + np.asarray(m.dur_sigma) ** 2 / 2), 12.0)
    assert m.n_params() == b.n_params() - 6 and m.model_identity == "baseline+dw1+b1"


def test_variant_fits_carry_their_identity_and_metadata_and_the_baseline_does_not():
    X, _ = _data(2)
    base = _fit(X, candidate_ks=(2, 3))
    dw = _fit(X, candidate_ks=(2, 3), model_type="baseline+dw1")
    b1 = _fit(X, candidate_ks=(2, 3), model_type="baseline+dw1+b1")
    assert base.model_identity == "ExplicitDurationSwitchingBaselineV1" and "engine_variant" not in base.convergence_metadata
    assert dw.model_identity == "baseline+dw1" and dw.convergence_metadata["engine_variant"]["name"] == "baseline+dw1"
    assert np.asarray(dw.convergence_metadata["engine_variant"]["whitening_matrix"]).shape == (6, 6)
    m = b1.convergence_metadata["engine_variant"]
    assert b1.model_identity == "baseline+dw1+b1" and m["b1_applied"] is True and set(m["b1_mean_dwell_by_k"]) == {2, 3}
    d = np.exp(np.asarray(b1.duration_parameters["duration_mu"]) + np.asarray(b1.duration_parameters["duration_sigma"]) ** 2 / 2)
    assert np.allclose(d, m["b1_mean_dwell_by_k"][b1.K])


def test_b1_without_a_time_scale_falls_back_to_dw1_and_says_so(monkeypatch):
    X, _ = _data(5)
    monkeypatch.setattr(V, "persistence_tau", lambda G: None)            # a record without a usable time scale
    r = _fit(X, candidate_ks=(2,), model_type="baseline+dw1+b1")
    d = _fit(X, candidate_ks=(2,), model_type="baseline+dw1")
    assert np.array_equal(r.p_t_estimate, d.p_t_estimate) and r.BIC == d.BIC
    m = r.convergence_metadata["engine_variant"]
    assert m["b1_applied"] is False and m["b1_tau_days"] is None


def test_the_restart_loop_builds_the_given_model_class():
    from backbone.hssm.fitting import fit_with_random_restarts
    X, _ = _data(3)
    cls = V.fixed_dwell_class(9.0)
    model, _ = fit_with_random_restarts(X, n_regimes=2, n_features=6, n_init=2, n_iter=20, bypass_init_gate=True, model_cls=cls)
    assert isinstance(model, cls)
    model2, _ = fit_with_random_restarts(X, n_regimes=2, n_features=6, n_init=2, n_iter=20, bypass_init_gate=True)
    assert type(model2).__name__ == "GaussianHSMM"


def test_dw1_with_timestamps_differs_only_where_the_calendar_has_a_gap():
    X, _ = _data(4)
    ts = np.arange(150.0)
    _, W0 = V.dw1_transform(X, ts)                                       # contiguous calendar: the same as rows
    _, W1 = V.dw1_transform(X)
    assert np.array_equal(W0, W1)
    tsg = ts.copy()
    tsg[75:] += 10                                                       # a gap: the pair across it is not a pair of consecutive days
    _, W2 = V.dw1_transform(X, tsg)
    assert not np.array_equal(W1, W2)


def test_whitening_floors_a_near_zero_eigenvalue():
    Wm = V.whitening_matrix(np.diag([1.0, 1e-12]))
    assert np.isfinite(Wm).all() and Wm[1, 1] == pytest.approx(1 / np.sqrt(V.EIG_FLOOR)) and Wm[0, 0] == pytest.approx(1.0)


def test_a_growing_autocorrelation_gives_no_time_scale(monkeypatch):
    X, _ = _data(6)
    monkeypatch.setattr(V, "_autocorr", lambda z, h: 0.1 + 0.02 * h)
    assert V.persistence_tau(V.dw1_transform(X)[0]) is None
