"""WP11 step 3a (criteria Part 3g): C1 (`baseline+dw1+b1+tf`) in product code. Synthetic data only."""
import os
import sys

import numpy as np
import pytest

from backbone.hssm import variants as V
from backbone.hssm.fitting import fit_hssm, fit_with_random_restarts
from backbone.hssm.monitoring import baseline_predictive_increments
from tests.test_wp11_variants import _data, _fit

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "integration_report", "wp11", "scripts"))


def _restarts(cls, Y, K=3, n_init=3):
    return fit_with_random_restarts(Y, n_regimes=K, n_features=Y.shape[1], n_init=n_init, n_iter=40, bypass_init_gate=True, model_cls=cls)[0]


def _prepared(seed=0, **kw):
    X, _ = _data(seed, **kw)
    return V.dw1_transform(X)[0]


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_the_product_class_is_the_study_class_bit_for_bit(seed):
    import f5_hq
    Y = _prepared(seed)
    Y[[7, 90]] = np.nan
    for K in (2, 3):
        a = _restarts(V.tied_cov_class(14.0), Y, K)
        b = _restarts(f5_hq.full_cov_class(14.0, "TF"), Y, K)
        for name in ("mu", "cov", "var", "A", "pi", "dur_mu", "dur_sigma"):
            assert np.array_equal(getattr(a, name), getattr(b, name)), name
        assert a.log_likelihood_ == b.log_likelihood_ and a.bic(150) == b.bic(150) and a.n_params() == b.n_params()


def test_the_covariance_is_tied_full_and_counted():
    Y = _prepared(1)
    F = Y.shape[1]
    m = _restarts(V.tied_cov_class(14.0), Y)
    b = _restarts(V.fixed_dwell_class(14.0), Y)
    assert m.n_params() == b.n_params() - 3 * F + F * (F + 1) // 2
    covs = m.emission_covariances
    assert len(covs) == 3 and all(np.array_equal(c, covs[0]) for c in covs) and np.abs(covs[0] - np.diag(np.diag(covs[0]))).max() > 0
    assert np.allclose(m.var, np.diag(covs[0]))


def test_the_m_step_is_the_declared_shrinkage():
    Y = _prepared(2)
    Y[5] = np.nan
    T, F, K = len(Y), Y.shape[1], 3
    m = V.tied_cov_class(14.0)(n_regimes=K, n_features=F, max_duration=45, seed=0)
    m._init_params(Y)
    W = np.random.default_rng(0).dirichlet(np.ones(K), size=T)
    entry = np.full((T, K, 45), 0.05 / 45)
    m._m_step(Y, W, entry, np.ones((K, K)) - np.eye(K))
    ok = ~np.isnan(Y).any(axis=1)
    target = np.diag(np.diag(np.cov(Y[ok].T)))
    S = sum(((Y[ok] - m.mu[k]) * W[ok, k][:, None]).T @ (Y[ok] - m.mu[k]) for k in range(K))
    assert np.allclose(m.cov[0], (S + (F + 2) * target) / (W[ok].sum() + F + 2), rtol=1e-12, atol=0)


def test_the_likelihood_is_plain_after_the_fit_and_em_monitors_the_penalised_value():
    Y = _prepared(0)
    m = V.tied_cov_class(14.0)(n_regimes=3, n_features=Y.shape[1], max_duration=45, seed=1).fit(Y, n_iter=100)
    assert m.converged_
    plain = float(np.sum(baseline_predictive_increments(m, Y)))
    assert m.log_likelihood_ == pytest.approx(plain, abs=1e-8)
    assert m.log_likelihood_history_[-1] == pytest.approx(plain + m._penalty(), abs=1e-8)
    assert abs(m._penalty()) > 1
    m._forward_backward(Y)                                     # any later pass (collapse measures, the state pass of fit_hssm)
    assert m.log_likelihood_ == pytest.approx(plain, abs=1e-8)
    assert m.is_log_likelihood_monotonic(1e-4)


def test_a_restored_mean_brings_back_its_covariance():
    Y = _prepared(0)
    m = V.tied_cov_class(14.0)(n_regimes=2, n_features=Y.shape[1], max_duration=45, seed=0)
    m._init_params(Y)
    old_mu, old_cov = m.mu.copy(), m.cov.copy()
    W = np.random.default_rng(1).dirichlet(np.ones(2), size=len(Y))
    m._m_step(Y, W, np.full((len(Y), 2, 45), 0.05 / 45), np.ones((2, 2)) - np.eye(2))
    assert not np.array_equal(m.cov, old_cov)
    m.mu = old_mu.copy()                                       # what the monotonicity guard does
    m._sync_cov()
    assert np.array_equal(m.cov, old_cov) and np.array_equal(m.var, np.stack([np.diag(c) for c in old_cov]))


def test_fit_hssm_runs_c1_with_identity_metadata_and_plain_bic():
    X, reg = _data(2)
    r = _fit(X, candidate_ks=(2, 3), model_type="baseline+dw1+b1+tf")
    m = r.convergence_metadata["engine_variant"]
    assert r.model_identity == "baseline+dw1+b1+tf" and m["name"] == r.model_identity and m["b1_applied"] is True and m.get("tf_applied") is True
    assert r.model.model_identity == "baseline+dw1+b1+tf" and set(m["b1_mean_dwell_by_k"]) == {2, 3}
    Y = V.dw1_transform(X)[0]
    plain = float(np.sum(baseline_predictive_increments(r.model, Y)))
    n = int((~np.isnan(Y).any(axis=1)).sum())
    assert r.BIC == pytest.approx(-2 * plain + r.model.n_params() * np.log(n), abs=1e-6)
    cov = r.model.emission_covariances[0]
    assert np.abs(cov - np.diag(np.diag(cov))).max() > 0


def test_c1_without_a_time_scale_falls_back_to_dw1_and_says_so(monkeypatch):
    X, _ = _data(5)
    monkeypatch.setattr(V, "persistence_tau", lambda G: None)
    r = _fit(X, candidate_ks=(2,), model_type="baseline+dw1+b1+tf")
    d = _fit(X, candidate_ks=(2,), model_type="baseline+dw1")
    assert np.array_equal(r.p_t_estimate, d.p_t_estimate) and r.BIC == d.BIC
    m = r.convergence_metadata["engine_variant"]
    assert r.model_identity == "baseline+dw1+b1+tf" and m.get("tf_applied") is False and m["b1_applied"] is False
    assert "tf_applied" not in d.convergence_metadata["engine_variant"]


def test_b1_alone_keeps_its_diagonal_model_and_metadata():
    X, _ = _data(2)
    r = _fit(X, candidate_ks=(2,), model_type="baseline+dw1+b1")
    assert r.model_identity == "baseline+dw1+b1" and "tf_applied" not in r.convergence_metadata["engine_variant"] and not hasattr(r.model, "cov")
