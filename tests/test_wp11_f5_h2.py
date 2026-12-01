"""WP11 F5 H2 (criteria Part 3f): segment-aware explicit duration with two output layers (`f5_h2.py`), on small synthetic data."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "integration_report", "wp11", "scripts"))
import f5_h2 as H  # noqa: E402


def _segments(seed=0, T=150, F=4, sep=2.5, runs=None):
    rng = np.random.default_rng(seed)
    if runs is None:
        runs, r = [], 0
        while sum(n for _, n in runs) < T:
            runs.append((r, int(rng.integers(10, 25))))
            r = (r + 1 + int(rng.integers(0, 2))) % 3
    lab = np.concatenate([[k] * n for k, n in runs])[:T]
    mu = rng.normal(0, sep, (3, F))
    return mu[lab] + rng.normal(size=(T, F)), lab


def _fit(X, K=3, alpha=1.0, seed=1, n_iter=40):
    return H.h2_class(15.0, alpha)(n_regimes=K, n_features=X.shape[1], seed=seed).fit(X, n_iter=n_iter)


def _runs(x):
    out, n = [], 1
    for t in range(1, len(x)):
        if x[t] == x[t - 1]:
            n += 1
        else:
            out.append(n)
            n = 1
    return out + [n]


def test_duration_law_is_exactly_zero_below_the_minimum_and_normalised():
    lp = H.duration_logpmf(np.array([np.log(10.0), np.log(30.0)]), np.array([0.5, 0.3]))
    assert lp.shape == (2, H.DMAX_H2) and np.all(np.isneginf(lp[:, : H.D_MIN - 1])) and np.all(np.isfinite(lp[:, H.D_MIN - 1:]))
    assert np.allclose(np.exp(lp).sum(axis=1), 1.0)
    r = H.residual_logpmf(lp)
    assert np.allclose(np.exp(r).sum(axis=1), 1.0) and np.all(np.isfinite(r[:, :H.D_MIN]))           # the censored first phase may be short
    s = H.log_survival(lp)
    assert np.allclose(s[:, : H.D_MIN], 0.0) and np.all(np.diff(s, axis=1) <= 1e-12)
    assert (H.D_MIN, H.DMAX_H2, H.PRIOR_SD, H.SIG_LO, H.SIG_HI, H.D_DEFAULT, H.ALPHA_SPARSE) == (7, 90, 0.5, 0.1, 1.0, 14.0, 0.5)


def test_h2_fits_monotonically_and_recovers_segments():
    import f5_forced_k as F
    X, lab = _segments()
    m = _fit(X)
    assert m.fit_state_.name != "REJECTED_UPDATE" and np.all(np.diff(m.log_likelihood_history_) > -1e-4)
    ph = m.phase_states(X)
    assert F.macro_f1(F.map_labels(ph, lab, "STRICT"), lab) > 0.95
    assert min(_runs(ph)[1:-1]) >= H.D_MIN                                   # interior phases respect the minimum
    assert m.Dmax == H.DMAX_H2 and m.model_identity == "baseline+dw1+b1+tf+h2"
    lp = m._duration_logpmf()
    assert np.all(np.isneginf(lp[:, : H.D_MIN - 1]))


def test_stored_loglik_is_plain_and_n_params_counts_a_tied_covariance():
    X, _ = _segments(1)
    m = _fit(X)
    assert m.log_likelihood_ + m._penalty() == pytest.approx(m.log_likelihood_history_[-1])
    from scipy.special import logsumexp
    plain = float(logsumexp(m._forward(X)[3][-1]))
    m._forward_backward(X)                                                    # the monitored value at the final parameters is the plain one plus the penalty
    assert m.log_likelihood_ == pytest.approx(plain + m._penalty(), rel=1e-9)
    K, F = 3, 4
    assert m.n_params() == (K - 1) + K * (K - 2) + 2 * K * F + 2 * K - K * F + F * (F + 1) // 2      # the engine's count, K F variances replaced by one tied covariance


def test_the_daily_layer_is_causal():
    X, _ = _segments(2)
    m = _fit(X)
    a = m.filtered_states(X)
    Y = X.copy()
    Y[100:] = Y[100:] + 5.0                                                   # changing the future does not change the past
    b = m.filtered_states(Y)
    assert np.array_equal(a[:100], b[:100])


def test_the_daily_layer_on_day_t_uses_only_days_up_to_t():
    X, _ = _segments(10, sep=0.9)
    m = _fit(X)
    full = m.filtered_states(X)
    assert all(m.filtered_states(X[:t])[-1] == full[t - 1] for t in range(2, len(X) + 1))


def test_a_short_stretch_is_in_the_daily_layer_but_not_a_phase():
    X, lab = _segments(3, runs=[(0, 40), (1, 4), (0, 36), (2, 40), (1, 30)])
    m = _fit(X)
    ph, dl = m.phase_states(X), m.filtered_states(X)
    stretch = slice(40, 44)
    assert len(set(ph[stretch].tolist())) == 1 and ph[40] == ph[39]          # the phase layer keeps the surrounding phase
    assert any(dl[stretch] != ph[39])                                         # the daily layer shows something else on some of those days


def test_sparsity_prior_changes_the_identity_and_keeps_rows_stochastic():
    X, _ = _segments(4)
    m = _fit(X, alpha=H.ALPHA_SPARSE)
    assert m.model_identity == "baseline+dw1+b1+tf+h2s" and np.allclose(m.A.sum(axis=1), 1.0) and np.allclose(np.diag(m.A), 0.0)
    assert np.all(np.diff(m.log_likelihood_history_) > -1e-4)


def test_duration_prior_pulls_toward_the_person_dwell_on_little_evidence():
    X, _ = _segments(5, T=40)
    near = H.h2_class(12.0)(n_regimes=2, n_features=4, seed=0).fit(X, n_iter=30)
    far = H.h2_class(60.0)(n_regimes=2, n_features=4, seed=0).fit(X, n_iter=30)
    mean = lambda m: np.exp(m.dur_mu + m.dur_sigma ** 2 / 2)  # noqa: E731
    assert np.mean(mean(far)) > np.mean(mean(near))


def test_first_and_last_phases_are_censored_and_may_be_short():
    X, lab = _segments(6, T=120, runs=[(2, 3), (0, 40), (1, 40), (2, 33), (0, 4)])
    m = _fit(X)
    ph = m.phase_states(X)
    r = _runs(ph)
    assert r[0] == 3 and r[-1] == 4                                          # a 3-day first phase and a 4-day last phase are allowed (left- and right-censored)
    assert min(r[1:-1]) >= H.D_MIN
    entry0 = m._forward(X)[4][0]
    with np.errstate(divide="ignore"):
        expect = np.log(m.pi)[:, None] + H.residual_logpmf(m._duration_logpmf())
    assert np.allclose(entry0[np.isfinite(expect)], expect[np.isfinite(expect)]) and np.all(np.isfinite(entry0[:, :3]))


def test_duration_m_step_ignores_the_censored_first_segment():
    X, _ = _segments(7)
    m = _fit(X)
    post, ep, xi = m._forward_backward(X)
    ep0 = np.zeros_like(ep)
    ep0[0] = 1.0                                                              # entries only at t = 0
    before_mu, before_sig = m.dur_mu.copy(), m.dur_sigma.copy()
    m._m_step(X, post, ep0, xi)
    assert np.array_equal(m.dur_mu, before_mu) and np.array_equal(m.dur_sigma, before_sig)


def test_m_step_covariance_is_the_declared_shrinkage_and_dirichlet_map():
    X, _ = _segments(8)
    m = _fit(X, alpha=H.ALPHA_SPARSE)
    post, ep, _ = m._forward_backward(X)
    c = np.array([[0.0, 3.0, 0.2], [1.0, 0.0, 1.0], [0.4, 0.0, 0.0]])
    m._m_step(X, post, ep, c)
    a = np.maximum(c + H.ALPHA_SPARSE - 1.0, H.A_FLOOR)
    np.fill_diagonal(a, 0.0)
    assert np.allclose(m.A, a / a.sum(axis=1, keepdims=True))
    assert m.nu == X.shape[1] + 2.0
    S = sum(((X - m.mu[k]) * post[:, k][:, None]).T @ (X - m.mu[k]) for k in range(3))
    assert np.allclose(m.cov[0], H._floor((S + m.nu * m.target) / (post.sum() + m.nu))) and np.allclose(m.cov[1], m.cov[0])


def test_prior_mean_of_the_log_dwell():
    m = H.h2_class(14.0)(n_regimes=2, n_features=3, seed=0)
    assert m._prior_mean(0.5) == pytest.approx(np.log(14.0) - 0.125)


def test_duration_m_step_includes_the_prior():
    X, _ = _segments(9)
    m = H.h2_class(10.0)(n_regimes=3, n_features=4, seed=1).fit(X, n_iter=20)
    post, ep, xi = m._forward_backward(X)
    ep1 = np.zeros_like(ep)
    ep1[5, 0, 29] = 0.01                                                      # almost no evidence: one light entry of a 30-day phase
    m._m_step(X, post, ep1, xi)
    assert abs(m.dur_mu[0] - m._prior_mean(m.dur_sigma[0])) < 0.2 and m.dur_mu[0] < np.log(20.0)
