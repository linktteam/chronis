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
    assert len(dw) == 18 and all(j.get("tf") == "DW" and j["planted_k"] == 2 and j["arm"] == "B" for j in dw)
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


# ---- Part 3b: B1 dwell from persistence
def _sticky(seed=0, T=150, D=20.0, F=6, sep=2.0):
    rng = np.random.default_rng(seed)
    reg, r = [], 0
    while len(reg) < T:
        reg += [r] * int(rng.geometric(1 / D))
        r = (r + 1 + rng.integers(0, 2)) % 3
    reg = np.asarray(reg[:T])
    mu = rng.normal(0, sep, (3, F))
    return mu[reg] + rng.normal(size=(T, F)), reg


def test_b1_time_scale_grows_with_the_planted_dwell():
    import f5_b1 as B
    taus = {D: np.median([B.persistence_tau(_sticky(s, D=D)[0]) for s in range(6)]) for D in (5.0, 20.0)}
    assert taus[20.0] > 2 * taus[5.0]


def test_b1_needs_persistence_and_returns_none_on_white_noise(monkeypatch):
    import f5_b1 as B
    assert B.persistence_tau(np.random.default_rng(0).normal(size=(150, 6))) is None
    monkeypatch.setattr(B, "autocorr", lambda z, h: 0.1 + 0.02 * h)            # an autocorrelation that grows with the lag has no time scale
    assert B.persistence_tau(_sticky(0)[0]) is None


def test_b1_mean_dwell_formula_and_clip():
    import f5_b1 as B
    tau = 10.0
    assert B.mean_dwell(tau, 3, 45) == pytest.approx(1.5 / (1 - np.exp(-0.1)))
    assert B.mean_dwell(tau, 2, 45) == pytest.approx(2.0 / (1 - np.exp(-0.1)))
    assert B.mean_dwell(0.1, 3, 45) == B.D_MIN and B.mean_dwell(1e6, 3, 45) == 45
    assert (B.LAGS, B.R_MIN, B.MIN_LAGS, B.LOG_SD, B.D_MIN, B.IDENTITY) == (tuple(range(1, 11)), 0.05, 3, 0.5, 2.0, "baseline+dw1+b1")


def test_b1_model_keeps_its_dwell_fixed_and_counts_fewer_parameters():
    import f5_b1 as B
    from backbone.hssm.model import GaussianHSMM
    X, _ = _sticky(1)
    cls = B.fixed_dwell_class(15.0)
    m = cls(n_regimes=3, n_features=X.shape[1], max_duration=45, seed=3).fit(X, n_iter=30)
    base = GaussianHSMM(n_regimes=3, n_features=X.shape[1], max_duration=45, seed=3).fit(X, n_iter=30)
    mean = np.exp(np.asarray(m.dur_mu) + np.asarray(m.dur_sigma) ** 2 / 2)
    assert np.allclose(mean, 15.0) and np.allclose(m.dur_sigma, B.LOG_SD)
    assert m.n_params() == base.n_params() - 6 and m.model_identity == "baseline+dw1+b1"


def test_b1_class_substitution_is_undone_after_the_call():
    import f5_b1 as B
    import backbone.hssm.fitting as fitting
    old = fitting.GaussianHSMM
    with pytest.raises(RuntimeError):
        with B.model_class(B.fixed_dwell_class(10.0)):
            assert fitting.GaussianHSMM is not old
            raise RuntimeError("inside")
    assert fitting.GaussianHSMM is old


def test_the_p2_reading_helps_not_hurt_hurts():
    import f5_p3a as A
    assert A.hurt_reading(10, 11) == "HELPS" and A.hurt_reading(10, 10) == "NOT HURT" and A.hurt_reading(10, 9) == "NOT HURT" and A.hurt_reading(10, 8) == "HURTS"
    assert A.NOT_HURT == 1


def test_b1_autocorrelation_uses_only_pairs_of_present_days():
    import f5_b1 as B
    z = np.array([1.0, 2.0, np.nan, 4.0, 3.0, 5.0, 4.0, 6.0])
    zc = z[~np.isnan(z)]
    a, b = z[:-1], z[1:]
    ok = ~np.isnan(a) & ~np.isnan(b)
    expected = np.mean((a[ok] - zc.mean()) * (b[ok] - zc.mean())) / zc.var()
    assert B.autocorr(z, 1) == pytest.approx(expected) and np.isfinite(B.autocorr(z, 1))


# ---- Part 3d candidates
def test_full_covariance_candidates_fit_keep_the_dwell_and_count_parameters():
    import f5_hq as HQ
    from backbone.hssm.model import GaussianHSMM
    rng = np.random.default_rng(0)
    X, _ = _sticky(2)
    X = X @ (np.eye(6) + 0.8 * np.ones((6, 6)) / 6)                     # correlated features
    base = GaussianHSMM(n_regimes=3, n_features=6, max_duration=45, seed=1).fit(X, n_iter=25)
    for mode, cov in (("TF", 21), ("RS", 63)):
        m = HQ.full_cov_class(12.0, mode)(n_regimes=3, n_features=6, max_duration=45, seed=1).fit(X, n_iter=25)
        assert m.fit_state_.name != "REJECTED_UPDATE" and np.all(np.diff(m.log_likelihood_history_) > -1e-4)   # the penalised objective is monotone
        assert m.n_params() == base.n_params() - 6 - 18 + cov and m.model_identity == HQ.IDENT[mode]
        assert np.allclose(np.exp(np.asarray(m.dur_mu) + np.asarray(m.dur_sigma) ** 2 / 2), 12.0)
        ev = np.linalg.eigvalsh(m.cov)
        assert (ev > 0).all() and np.allclose(m.var, np.stack([np.diag(c) for c in m.cov]))
        if mode == "TF":
            assert np.allclose(m.cov[0], m.cov[1]) and np.allclose(m.cov[1], m.cov[2])
        else:
            assert not np.allclose(m.cov[0], m.cov[1])


def test_full_covariance_loglik_equals_the_gaussian_density_and_ignores_missing_rows():
    import f5_hq as HQ
    from scipy.stats import multivariate_normal
    X, _ = _sticky(3)
    m = HQ.full_cov_class(10.0, "RS")(n_regimes=2, n_features=6, max_duration=45, seed=0).fit(X, n_iter=10)
    Xm = X.copy()
    Xm[5] = np.nan
    Xm[9, 2] = np.nan                                                    # a partially missing row: the marginal density of the observed features
    ll = m._emission_loglik(Xm)
    assert ll[5].tolist() == [0.0, 0.0]
    assert ll[7, 1] == pytest.approx(multivariate_normal(m.mu[1], m.cov[1]).logpdf(X[7]))
    o = np.array([True, True, False, True, True, True])
    assert ll[9, 0] == pytest.approx(multivariate_normal(m.mu[0][o], m.cov[0][np.ix_(o, o)]).logpdf(X[9][o]))


def test_full_covariance_m_step_is_the_declared_shrinkage():
    import f5_hq as HQ
    X, _ = _sticky(5)
    m = HQ.full_cov_class(10.0, "RS")(n_regimes=2, n_features=6, max_duration=45, seed=0)
    m._init_params(X)
    assert m.nu == 8.0 and np.allclose(m.target, np.diag(np.diag(np.cov(X.T))))
    post = np.zeros((len(X), 2))
    post[:75, 0] = 1.0
    post[75:, 1] = 1.0
    m._m_step(X, post, np.zeros((len(X), 2, 45)), np.zeros((2, 2)))
    D = X[:75] - X[:75].mean(axis=0)
    assert np.allclose(m.cov[0], (D.T @ D + 8.0 * m.target) / (75 + 8.0))


def test_persistence_init_uses_smoothed_clusters_and_only_the_special_run():
    import f5_hq as HQ
    X, reg = _sticky(4, sep=1.0)
    st = HQ.persistence_init(X, 3, 20.0)
    assert st["window"] == 10 and st["mu"].shape == (3, 6) and (st["var"] > 0).all()
    assert np.allclose(HQ.moving_average(np.arange(10.0)[:, None], 3)[1:-1, 0], np.arange(1.0, 9.0))
    cls = HQ.pi_class(20.0, X, special_seed=7)
    a, b = cls(n_regimes=3, n_features=6, max_duration=45, seed=7), cls(n_regimes=3, n_features=6, max_duration=45, seed=8)
    a._init_params(X)
    b._init_params(X)
    assert np.allclose(a.mu, st["mu"]) and not np.allclose(b.mu, st["mu"]) and a.model_identity == "baseline+dw1+b1+pi"
