"""WP11 F5 (b): the population-prior study helpers (`f5_prior.py`, `f5_pop.py`), on small synthetic data."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "integration_report", "wp11", "scripts"))
import f5_pop as PO  # noqa: E402
import f5_prior as PR  # noqa: E402


def _blob_data(seed=0, T=60, F=6):
    rng = np.random.default_rng(seed)
    reg = np.repeat([0, 1, 2, 0, 1, 2], T // 6)[:T]
    mu = rng.normal(0, 1.5, (3, F))
    return mu[reg] + rng.normal(size=(T, F)), reg, mu


def test_prior_em_is_monotone_on_short_windows_and_reports_the_plain_loglik():
    X, reg, mu = _blob_data()
    cls = PR.prior_class(10.0, mu + 0.1)
    for seed in range(4):
        for T in (14, 21, 30, 60):
            m = cls(n_regimes=3, n_features=6, max_duration=45, seed=seed).fit(X[:T], n_iter=60)
            assert m.fit_state_.name == "CONVERGED" and np.all(np.diff(m.log_likelihood_history_) > -1e-6)
    m = cls(n_regimes=3, n_features=6, max_duration=45, seed=0).fit(X, n_iter=60)
    assert m.log_likelihood_ + m._penalty() == pytest.approx(m.log_likelihood_history_[-1])     # stored = plain; EM monitored the penalised value
    assert m.model_identity == "baseline+dw1+b1+prior"


def test_prior_pulls_the_means_toward_the_population_on_few_days():
    X, reg, mu = _blob_data(1)
    far = mu + 3.0
    a = PR.prior_class(10.0, far, n0=50.0)(n_regimes=3, n_features=6, max_duration=45, seed=0).fit(X[:21], n_iter=60)
    b = PR.prior_class(10.0, far, n0=1e-9)(n_regimes=3, n_features=6, max_duration=45, seed=0).fit(X[:21], n_iter=60)
    dist = lambda m: min(np.linalg.norm(m.mu[k] - far[j]) for k in range(3) for j in range(3))  # noqa: E731
    assert dist(a) < dist(b)


def test_blend_uses_the_population_covariance_when_the_user_has_too_few_pairs():
    X, _, _ = _blob_data(2, T=60, F=6)
    pop = dict(C_pop=np.eye(6) * 2.0, tau_pop=12.0, means_z=np.zeros((3, 6)))
    short = PR.blend(X[:6], pop)                                              # 5 pairs <= F + 1
    assert short["own_cov"] is False and np.allclose(short["W"], np.eye(6) / np.sqrt(2.0)) and short["tau"] == 12.0
    full = PR.blend(X, pop)
    C_u, m = PR.user_noise(X)
    assert full["own_cov"] is True and m == 59
    assert np.allclose(np.linalg.inv(full["W"] @ full["W"]), (m * C_u + PR.M0 * pop["C_pop"]) / (m + PR.M0))
    assert (PR.M0, PR.N0) == (30.0, 5.0)


def test_population_summary_and_leave_one_out():
    e = {str(u): dict(C=np.eye(2) * (u + 1), tau=float(u + 5), means_z=np.full((2, 2), float(u))) for u in range(4)}
    pop = PO.loo_population(e, 2)
    assert pop["n_users"] == 3 and np.allclose(pop["C_pop"], np.eye(2) * np.mean([1, 2, 4])) and pop["tau_pop"] == 6.0
    assert 2.0 not in np.asarray(pop["means_z"])[:, 0].tolist()


def test_population_entry_returns_means_in_z_units():
    W = np.array([[2.0, 0.0], [0.0, 0.5]])
    mu_z = np.array([[1.0, 2.0], [3.0, 4.0]])
    per_k = {"2": dict(ok=True, bic=1.0, n_converged=10, collapsed=False, mu=(mu_z @ W).tolist()), "3": dict(ok=True, bic=2.0, n_converged=10, collapsed=False, mu=[[0, 0]] * 3)}
    e = PO.population_entry(dict(W=W.tolist(), C=np.eye(2).tolist(), tau=7.0, per_k=per_k))
    assert np.allclose(e["means_z"], mu_z) and e["tau"] == 7.0


def test_selected_k_skips_collapsed_and_unconverged():
    pk = {"2": dict(ok=True, bic=10.0, collapsed=False, n_converged=10), "3": dict(ok=True, bic=5.0, collapsed=True, n_converged=10),
          "4": dict(ok=True, bic=4.0, collapsed=False, n_converged=0), "5": dict(ok=False)}
    assert PO.selected_k(pk) == 2


def test_kl_and_the_information_measure():
    assert PO.kl_diag(np.zeros(2), np.ones(2), np.zeros(2), np.ones(2)) == 0.0
    assert PO.kl_diag(np.zeros(1), np.ones(1), np.ones(1) * 2, np.ones(1)) == pytest.approx(2.0)
    assert PO.kl_diag(np.zeros(1), np.ones(1), np.zeros(1), np.ones(1) * 4.0) == pytest.approx(0.5 * (np.log(4.0) + 0.25 - 1.0))
    labels = np.array([0] * 5 + [1] * 5 + [2] * 5)
    per_k = {"3": dict(ok=True, states=(labels[::-1] * 0 + np.array([2] * 5 + [0] * 5 + [1] * 5)).tolist(),
                       mu=[[1.0], [3.0], [0.0]], var=[[1.0], [1.0], [1.0]])}
    r = PO.info_measure(per_k, labels, np.ones(15, dtype=bool))
    assert r["kl_min"] == pytest.approx(0.5) and r["delay"] == pytest.approx(np.log(20) / 0.5)    # closest pair: means 0 and 1


def test_own_settings_share_or_differ_in_regime_shapes():
    from data.synthetic_identity import draw_user
    s1 = PO.own_stream("SHARED", 12001, "hard").spec
    u1, u2 = draw_user(12001, s1), draw_user(12002, s1)
    assert np.allclose(u1["means"] - u1["base"], u2["means"] - u2["base"]) and np.allclose(u1["noise"], u2["noise"])
    h = PO.own_stream("HETERO", 12001, "hard").spec
    v1, v2 = draw_user(12001, h), draw_user(12002, h)
    assert not np.allclose(v1["means"] - v1["base"], v2["means"] - v2["base"])
    d = PO.prefix_data("SHARED", 12001, "hard", 21)
    assert d["X"].shape[0] == 21 and len(d["labels"]) == 21 and d["ts"] is None
