"""WP11 F5 Part 3d: hard-tier model-quality candidates on the DW1 input with the B1 fixed dwell (study prototypes; label-free).
C1 TF: tied full covariance, shrunk toward its diagonal (nu = F + 2).   C2 RS: regime-specific full covariance shrunk toward the tied one (nu = F + 2).
C3 PI: one extra deterministic restart initialised from k-means of a moving average over half the B1 dwell."""
from __future__ import annotations

import warnings

import numpy as np

from backbone.hssm.config import BASELINE_VARIANCE_FLOOR
from backbone.hssm.variants import fixed_dwell_class

EIG_REL = 1e-6
IDENT = {"TF": "baseline+dw1+b1+tf", "RS": "baseline+dw1+b1+rs", "PI": "baseline+dw1+b1+pi"}


def _floor(S: np.ndarray) -> np.ndarray:
    lam, V = np.linalg.eigh((S + S.T) / 2)
    lam = np.maximum(lam, max(EIG_REL * lam.max(), BASELINE_VARIANCE_FLOOR))
    return (V * lam) @ V.T


def full_cov_class(mean_dwell: float, mode: str):
    """mode "TF" (one tied covariance) or "RS" (one per state); both shrunk toward a FIXED target T = diag of the covariance of the fitting rows
    (Part 3d amendment: a fixed target makes the penalised objective monotone under EM); the dwell is fixed as in B1."""
    assert mode in ("TF", "RS")
    Base = fixed_dwell_class(mean_dwell)

    class FullCovHSMM(Base):
        cov_mode = mode

        def _init_params(self, X, mean_dwell_guess: float = 20.0):
            super()._init_params(X, mean_dwell_guess)
            full = ~np.isnan(X).any(axis=1)
            self.target = np.diag(np.diag(np.cov(X[full].T))) if full.sum() > 1 else np.eye(self.F)
            self.nu = self.F + 2.0
            self.cov = np.stack([np.diag(self.var[k]) for k in range(self.K)])
            self._cov_by_mu = [(self.mu.copy(), self.cov.copy())]

        def _sync_cov(self):
            for m, c in reversed(self._cov_by_mu):
                if np.array_equal(m, self.mu):
                    self.cov = c.copy()
                    break
            self.var = np.stack([np.diag(c).copy() for c in self.cov])

        def _penalty(self) -> float:
            covs = self.cov[:1] if self.cov_mode == "TF" else self.cov
            Ti = self.target
            return float(sum(-0.5 * self.nu * (np.linalg.slogdet(C)[1] + np.trace(np.linalg.solve(C, Ti))) for C in covs))

        def _emission_loglik(self, X):
            self._sync_cov()
            T = X.shape[0]
            ll = np.zeros((T, self.K))
            is_nan = np.isnan(X)
            full = ~is_nan.any(axis=1)
            partial = is_nan.any(axis=1) & ~is_nan.all(axis=1)
            for k in range(self.K):
                C = self.cov[k]
                _, logdet = np.linalg.slogdet(C)
                D = X[full] - self.mu[k]
                sol = np.linalg.solve(C, D.T).T
                ll[full, k] = -0.5 * ((D * sol).sum(axis=1) + logdet + self.F * np.log(2 * np.pi))
                for t in np.where(partial)[0]:                                 # (does not occur on the DW1 input: a row is all present or all missing)
                    o = ~is_nan[t]
                    Co = C[np.ix_(o, o)]
                    d = X[t, o] - self.mu[k, o]
                    ll[t, k] = -0.5 * (d @ np.linalg.solve(Co, d) + np.linalg.slogdet(Co)[1] + o.sum() * np.log(2 * np.pi))
            return ll

        def _forward_backward(self, X):
            out = super()._forward_backward(X)
            self.log_likelihood_ = float(self.log_likelihood_) + self._penalty()     # EM monitors the penalised objective
            return out

        def _m_step(self, X, regime_post, entry_post, xi_counts):
            super()._m_step(X, regime_post, entry_post, xi_counts)            # means (exact for any covariance), transitions; the dwell is reset by the base class
            full = ~np.isnan(X).any(axis=1)
            Xf, W = X[full], regime_post[full]
            S_k, n_k = [], []
            for k in range(self.K):
                w = W[:, k]
                D = Xf - self.mu[k]
                S_k.append((D * w[:, None]).T @ D)                               # scatter (not divided)
                n_k.append(float(w.sum()))
            if self.cov_mode == "TF":
                C = _floor((sum(S_k) + self.nu * self.target) / (sum(n_k) + self.nu))
                self.cov = np.stack([C] * self.K)
            else:
                self.cov = np.stack([_floor((s + self.nu * self.target) / (n + self.nu)) for n, s in zip(n_k, S_k)])
            self.var = np.stack([np.diag(c).copy() for c in self.cov])
            self._cov_by_mu = (self._cov_by_mu + [(self.mu.copy(), self.cov.copy())])[-3:]

        def fit(self, X, *args, **kwargs):
            super().fit(X, *args, **kwargs)
            self._sync_cov()
            if self.log_likelihood_ is not None:
                self.log_likelihood_ = float(self.log_likelihood_) - self._penalty()   # the plain log-likelihood at the final parameters (for BIC)
            return self

        def n_params(self) -> int:
            K, F = self.K, self.F
            cov = F * (F + 1) // 2 * (1 if self.cov_mode == "TF" else K)
            return super().n_params() - K * F + cov

        @property
        def model_identity(self) -> str:
            return IDENT[self.cov_mode]

    return FullCovHSMM


def moving_average(Y: np.ndarray, w: int) -> np.ndarray:
    """Centred moving average over w days, NaN rows ignored (NaN where no present row is in the window)."""
    T = len(Y)
    out = np.full_like(Y, np.nan)
    h = w // 2
    for t in range(T):
        seg = Y[max(0, t - h): min(T, t - h + w)]
        ok = ~np.isnan(seg).any(axis=1)
        if ok.any():
            out[t] = seg[ok].mean(axis=0)
    return out


def persistence_init(Y: np.ndarray, K: int, mean_dwell: float) -> dict:
    """Initial means and variances from k-means of the smoothed input (labels per day; moments of the unsmoothed rows)."""
    from sklearn.cluster import KMeans
    w = max(1, int(round(mean_dwell / 2)))
    Z = moving_average(Y, w)
    ok = ~np.isnan(Y).any(axis=1) & ~np.isnan(Z).any(axis=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lab = KMeans(n_clusters=K, n_init=10, random_state=0).fit_predict(Z[ok])
    Yo = Y[ok]
    mu = np.vstack([Yo[lab == k].mean(axis=0) if (lab == k).any() else Yo.mean(axis=0) for k in range(K)])
    var = np.vstack([Yo[lab == k].var(axis=0) + 1e-3 if (lab == k).sum() > 1 else Yo.var(axis=0) + 1e-3 for k in range(K)])
    return dict(mu=mu, var=var, window=w)


def pi_class(mean_dwell: float, Y_fit: np.ndarray, special_seed: int):
    """The B1 class; the run whose seed equals `special_seed` starts from the persistence-aware initialisation instead of a random one."""
    Base = fixed_dwell_class(mean_dwell)

    class PersistenceInitHSMM(Base):
        def __init__(self, *args, seed=None, **kwargs):
            super().__init__(*args, seed=seed, **kwargs)
            self.run_seed = seed

        def _init_params(self, X, mean_dwell_guess: float = 20.0):
            super()._init_params(X, mean_dwell_guess)
            if self.run_seed == special_seed:
                st = persistence_init(Y_fit, self.K, mean_dwell)
                self.mu, self.var = st["mu"], st["var"]
                self.pi = np.full(self.K, 1.0 / self.K)
                self.A = (np.ones((self.K, self.K)) - np.eye(self.K)) / max(self.K - 1, 1)

        @property
        def model_identity(self) -> str:
            return IDENT["PI"]

    return PersistenceInitHSMM
