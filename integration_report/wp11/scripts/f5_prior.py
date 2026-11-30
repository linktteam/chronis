"""WP11 F5 (b): a label-free population prior for B1, pooled leave-one-user-out (criteria Part 3e). Study prototype.

The population is the other users' own B1 fits at their full window (their selected K), label-free. Three parts, each with a fixed pseudo-count:
- noise covariance (z units): the user's DW1 estimate from m pairs of consecutive days, blended with the population mean covariance:
  C = (m C_user + M0 C_pop) / (m + M0); when the user has too few pairs for DW1 (m <= F + 1), C = C_pop;
- persistence time scale: log tau = (m log tau_user + M0 log tau_pop) / (m + M0), tau_pop = median of the population; tau_pop alone when the user has none;
- regime means: in every M-step each state's mean is shrunk toward the nearest population regime mean (in the user's DW1 units) with N0 pseudo-days.
The prior uses no planted label and no label of any user; it encodes only what the other users' fits found."""
from __future__ import annotations

import numpy as np

from backbone.hssm.variants import (b1_mean_dwell, calendar_rows, consecutive_differences, fixed_dwell_class, noise_covariance, persistence_tau,
                                    whitening_matrix)

M0 = 30.0          # pseudo-pairs for the noise covariance and the time scale
N0 = 5.0           # pseudo-days for each regime mean
IDENT = "baseline+dw1+b1+prior"


def user_noise(X: np.ndarray, timestamps=None):
    """(the user's own DW1 covariance or None, number of consecutive-day pairs)."""
    D = consecutive_differences(calendar_rows(X, timestamps))
    if len(D) <= X.shape[1] + 1:
        return None, len(D)
    return noise_covariance(D), len(D)


def population_summary(fits: list) -> dict:
    """fits: per other user, dict(C=noise covariance in z units, tau=time scale or None, means_z=(K, F) regime means in z units). Label-free."""
    Cs = [f["C"] for f in fits if f.get("C") is not None]
    taus = [f["tau"] for f in fits if f.get("tau") is not None]
    means = np.vstack([np.asarray(f["means_z"]) for f in fits if f.get("means_z") is not None])
    return dict(C_pop=np.mean(Cs, axis=0), tau_pop=float(np.median(taus)) if taus else None, means_z=means, n_users=len(fits))


def blend(X: np.ndarray, pop: dict, timestamps=None) -> dict:
    """The user's DW1 input under the prior: (Y, W, tau, m pairs, used parts)."""
    C_u, m = user_noise(X, timestamps)
    C = pop["C_pop"] if C_u is None else (m * C_u + M0 * pop["C_pop"]) / (m + M0)
    W = whitening_matrix(C)
    Y = np.asarray(X, float) @ W
    Y[np.isnan(X).any(axis=1)] = np.nan
    tau_u = persistence_tau(calendar_rows(Y, timestamps))
    if tau_u is None:
        tau = pop["tau_pop"]
    elif pop["tau_pop"] is None:
        tau = tau_u
    else:
        tau = float(np.exp((m * np.log(tau_u) + M0 * np.log(pop["tau_pop"])) / (m + M0)))
    return dict(Y=Y, W=W, tau=tau, m=m, own_cov=C_u is not None, own_tau=tau_u is not None)


def prior_class(mean_dwell: float, prior_means: np.ndarray, n0: float = N0):
    """B1 (fixed dwell) with a MAP update of each state's mean and variance under a Gaussian prior centred on the nearest population regime mean
    (prior_means in the user's DW1 units; prior variance var / n0 per feature). EM monitors the penalised objective
    log-likelihood + sum_k max_j log N(mu_k; P_j, var_k / n0), which the coordinate-exact M-step increases monotonically; the stored log-likelihood used for BIC
    is the plain one at the final parameters."""
    Base = fixed_dwell_class(mean_dwell)
    P = np.asarray(prior_means, float)

    class PriorHSMM(Base):
        def _log_prior_k(self, k: int) -> np.ndarray:
            v = self.var[k]
            return (-0.5 * np.log(2 * np.pi * v / n0) - n0 * (self.mu[k] - P) ** 2 / (2 * v)).sum(axis=1)       # one value per population mean

        def _penalty(self) -> float:
            return float(sum(self._log_prior_k(k).max() for k in range(self.K)))

        def _forward_backward(self, X):
            out = super()._forward_backward(X)
            self.log_likelihood_ = float(self.log_likelihood_) + self._penalty()
            return out

        def _m_step(self, X, regime_post, entry_post, xi_counts):
            js = [int(np.argmax(self._log_prior_k(k))) for k in range(self.K)]     # the prior component chosen at the CURRENT parameters (monotonicity)
            super()._m_step(X, regime_post, entry_post, xi_counts)
            for k in range(self.K):
                j = js[k]
                for f in range(self.F):
                    obs = ~np.isnan(X[:, f])
                    w = regime_post[obs, k]
                    x = X[obs, f]
                    n = float(w.sum())
                    mu = (float((w * x).sum()) + n0 * P[j, f]) / (n + n0)
                    var = (float((w * (x - mu) ** 2).sum()) + n0 * (mu - P[j, f]) ** 2) / (n + 1.0)
                    self.mu[k, f] = mu
                    self.var[k, f] = max(var, 1e-3)

        def fit(self, X, *args, **kwargs):
            super().fit(X, *args, **kwargs)
            if self.log_likelihood_ is not None:
                self.log_likelihood_ = float(self.log_likelihood_) - self._penalty()
            return self

        @property
        def model_identity(self) -> str:
            return IDENT

    return PriorHSMM
