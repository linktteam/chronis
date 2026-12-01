"""WP11 F5 H2 (criteria Part 3f): segment-aware explicit duration with two output layers, on the DW1 input with C1's tied full covariance. Study prototype.
Identity `baseline+dw1+b1+tf+h2` (`+h2s` with the Dirichlet sparsity prior on transitions).
- Durations: per state a lognormal law on d = D_MIN..DMAX_H2, exactly zero (log -inf) outside; the log-mean shrunk toward the person's label-free persistence dwell.
- First segment left-censored (residual-life law, lengths 1..DMAX_H2); last segment right-censored.
- Phase layer: semi-Markov Viterbi. Daily layer: filtered (past-only) posterior."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from scipy.stats import norm

from backbone.hssm.config import BASELINE_VARIANCE_FLOOR
from backbone.hssm.model import GaussianHSMM

D_MIN = 7
DMAX_H2 = 90
PRIOR_SD = 0.5
SIG_LO, SIG_HI = 0.1, 1.0
SIG_INIT = 0.5
D_DEFAULT = 2.0 * D_MIN
ALPHA_SPARSE = 0.5
A_FLOOR = 1e-6
EIG_REL = 1e-6
NINF = -np.inf


def _floor(S: np.ndarray) -> np.ndarray:
    lam, V = np.linalg.eigh((S + S.T) / 2)
    lam = np.maximum(lam, max(EIG_REL * lam.max(), BASELINE_VARIANCE_FLOOR))
    return (V * lam) @ V.T


def duration_logpmf(mu: np.ndarray, sigma: np.ndarray, dmin: int = D_MIN, dmax: int = DMAX_H2) -> np.ndarray:
    """(K, dmax) log pmf over d = 1..dmax: a lognormal discretised on dmin..dmax and renormalised; exactly -inf for d < dmin."""
    d = np.arange(1, dmax + 1, dtype=float)
    out = np.full((len(mu), dmax), NINF)
    ok = d >= dmin
    for k in range(len(mu)):
        lp = norm.logpdf(np.log(d[ok]), loc=mu[k], scale=sigma[k]) - np.log(d[ok])      # lognormal log density at the integers
        out[k, ok] = lp - logsumexp(lp)
    return out


def residual_logpmf(logpmf: np.ndarray) -> np.ndarray:
    """(K, dmax) log of the residual-life law: P(remaining = r) proportional to P(D >= r), r = 1..dmax (no minimum)."""
    with np.errstate(divide="ignore"):
        surv = np.log(np.clip(np.cumsum(np.exp(logpmf)[:, ::-1], axis=1)[:, ::-1], 0.0, None))
    return surv - logsumexp(surv, axis=1, keepdims=True)


def log_survival(logpmf: np.ndarray) -> np.ndarray:
    """(K, dmax) log P(D >= d) for d = 1..dmax."""
    with np.errstate(divide="ignore"):
        return np.log(np.clip(np.cumsum(np.exp(logpmf)[:, ::-1], axis=1)[:, ::-1], 0.0, 1.0))


def h2_class(d_center: float, alpha: float = 1.0):
    """The H2 model for one K: dwell prior centred on the person's persistence dwell `d_center`; `alpha` < 1 adds the Dirichlet sparsity prior (H2s)."""
    ident = "baseline+dw1+b1+tf+h2" + ("s" if alpha != 1.0 else "")

    class H2HSMM(GaussianHSMM):
        dwell_center = float(d_center)
        dirichlet_alpha = float(alpha)

        def __init__(self, n_regimes=None, n_features=None, max_duration=40, seed=None, **kw):
            super().__init__(n_regimes=n_regimes, n_features=n_features, max_duration=DMAX_H2, seed=seed, **kw)

        # ---------- parameters ----------
        def _prior_mean(self, sigma: float) -> float:
            return float(np.log(self.dwell_center) - sigma ** 2 / 2)

        def _init_params(self, X, mean_dwell_guess: float = 20.0):
            super()._init_params(X, mean_dwell_guess)
            full = ~np.isnan(X).any(axis=1)
            self.target = np.diag(np.diag(np.cov(X[full].T))) if full.sum() > 1 else np.eye(self.F)
            self.nu = self.F + 2.0
            self.cov = np.stack([np.diag(self.var[k]) for k in range(self.K)])
            self.dur_sigma = np.full(self.K, SIG_INIT)
            self.dur_mu = np.full(self.K, self._prior_mean(SIG_INIT))
            self._cov_by_mu = [(self.mu.copy(), self.cov.copy())]

        def _sync_cov(self):
            for m, c in reversed(self._cov_by_mu):
                if np.array_equal(m, self.mu):
                    self.cov = c.copy()
                    break
            self.var = np.stack([np.diag(c).copy() for c in self.cov])

        def _duration_logpmf(self) -> np.ndarray:
            return duration_logpmf(np.asarray(self.dur_mu, float), np.asarray(self.dur_sigma, float), D_MIN, self.Dmax)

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
                ll[full, k] = -0.5 * ((D * np.linalg.solve(C, D.T).T).sum(axis=1) + logdet + self.F * np.log(2 * np.pi))
                for t in np.where(partial)[0]:
                    o = ~is_nan[t]
                    Co = C[np.ix_(o, o)]
                    d = X[t, o] - self.mu[k, o]
                    ll[t, k] = -0.5 * (d @ np.linalg.solve(Co, d) + np.linalg.slogdet(Co)[1] + o.sum() * np.log(2 * np.pi))
            return ll

        # ---------- penalties (EM monitors the penalised objective) ----------
        def _penalty(self) -> float:
            C = self.cov[0]
            pen = -0.5 * self.nu * (np.linalg.slogdet(C)[1] + np.trace(np.linalg.solve(C, self.target)))
            for k in range(self.K):
                pen += norm.logpdf(self.dur_mu[k], loc=self._prior_mean(self.dur_sigma[k]), scale=PRIOR_SD)
            if self.dirichlet_alpha != 1.0 and self.K > 2:
                off = ~np.eye(self.K, dtype=bool)
                pen += (self.dirichlet_alpha - 1.0) * float(np.log(np.clip(self.A[off], A_FLOOR, None)).sum())
            return float(pen)

        # ---------- forward-backward: the engine's recursion with a left-censored first segment and exact -inf ----------
        def _forward(self, X):
            T, K, D = X.shape[0], self.K, self.Dmax
            emis = self._emission_loglik(X)
            dlp = self._duration_logpmf()
            res = residual_logpmf(dlp)
            with np.errstate(divide="ignore"):
                logA = np.where(np.eye(K, dtype=bool), NINF, np.log(np.clip(self.A, 0.0, None)))
                log_pi = np.log(np.clip(self.pi, 0.0, None))
            alpha = np.full((T, K, D), NINF)
            entry = np.full((T, K, D), NINF)
            entry[0] = log_pi[:, None] + res
            alpha[0] = entry[0] + emis[0][:, None]
            for t in range(1, T):
                cont = np.full((K, D), NINF)
                cont[:, : D - 1] = alpha[t - 1, :, 1:D]
                trans_in = logsumexp(alpha[t - 1, :, 0][:, None] + logA, axis=0)
                entry[t] = trans_in[:, None] + dlp
                alpha[t] = np.logaddexp(cont, entry[t]) + emis[t][:, None]
            return emis, dlp, logA, alpha, entry

        def _forward_backward(self, X):
            with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
                emis, dlp, logA, alpha, entry = self._forward(X)
                T, K, D = alpha.shape
                ll = float(logsumexp(alpha[-1]))
                beta = np.full((T, K, D), NINF)
                beta[-1] = 0.0
                fut_all = np.full((T, K), NINF)
                for t in range(T - 2, -1, -1):
                    fut = logsumexp(beta[t + 1] + emis[t + 1][:, None] + dlp, axis=1)
                    fut_all[t + 1] = fut
                    cont = np.full((K, D), NINF)
                    cont[:, 1:D] = beta[t + 1, :, : D - 1] + emis[t + 1][:, None]
                    end = np.full((K, D), NINF)
                    end[:, 0] = logsumexp(logA + fut[None, :], axis=1)
                    beta[t] = np.logaddexp(cont, end)
                gamma = np.exp(np.clip(alpha + beta - ll, -700, 0))
                gamma = np.where(np.isfinite(alpha + beta), gamma, 0.0)
                regime_post = gamma.sum(axis=2)
                ep = entry + beta + emis[:, :, None] - ll
                entry_post = np.where(np.isfinite(ep), np.exp(np.clip(ep, -700, 0)), 0.0)
                xi = np.zeros((K, K))
                for t in range(T - 1):
                    x = alpha[t, :, 0][:, None] + logA + fut_all[t + 1][None, :] - ll
                    xi += np.where(np.isfinite(x), np.exp(np.clip(x, -700, 0)), 0.0)
            self.log_likelihood_ = ll + self._penalty()
            return regime_post, entry_post, xi

        # ---------- M-step ----------
        def _m_step(self, X, regime_post, entry_post, xi_counts):
            K, F = self.K, self.F
            self.pi = regime_post[0] / (regime_post[0].sum() + 1e-12)
            full = ~np.isnan(X).any(axis=1)
            for k in range(K):
                for f in range(F):
                    obs = ~np.isnan(X[:, f])
                    w = regime_post[obs, k]
                    self.mu[k, f] = (w * X[obs, f]).sum() / (w.sum() + 1e-12)
            Xf, W = X[full], regime_post[full]
            S = sum(((Xf - self.mu[k]) * W[:, k][:, None]).T @ (Xf - self.mu[k]) for k in range(K))
            C = _floor((S + self.nu * self.target) / (W.sum() + self.nu))
            self.cov = np.stack([C] * K)
            self.var = np.stack([np.diag(C).copy() for _ in range(K)])
            self._cov_by_mu = (self._cov_by_mu + [(self.mu.copy(), self.cov.copy())])[-3:]
            d = np.arange(1, self.Dmax + 1, dtype=float)
            ok = d >= D_MIN
            for k in range(K):
                w = entry_post[1:, k, :].sum(axis=0)[ok]                      # the first segment is censored: not used
                if w.sum() <= 1e-12:
                    continue
                logd = np.log(d[ok])

                def neg(p, w=w, logd=logd):
                    m, s = p[0], p[1]
                    lp = norm.logpdf(logd, loc=m, scale=s) - logd
                    lp = lp - logsumexp(lp)
                    return -float((w * lp).sum() + norm.logpdf(m, loc=self._prior_mean(s), scale=PRIOR_SD))
                x0 = np.array([self.dur_mu[k], np.clip(self.dur_sigma[k], SIG_LO, SIG_HI)])
                r = minimize(neg, x0=x0, method="L-BFGS-B", bounds=[(np.log(D_MIN) - 3.0, np.log(self.Dmax) + 3.0), (SIG_LO, SIG_HI)], options={"maxiter": 50})
                if r.fun <= neg(x0):
                    self.dur_mu[k], self.dur_sigma[k] = float(r.x[0]), float(r.x[1])
            c = xi_counts.copy()
            np.fill_diagonal(c, 0.0)
            if self.dirichlet_alpha != 1.0 and K > 2:
                c = np.maximum(c + self.dirichlet_alpha - 1.0, A_FLOOR)
                np.fill_diagonal(c, 0.0)
            rs = c.sum(axis=1, keepdims=True)
            A = np.where(rs > 0, c / np.where(rs > 0, rs, 1.0), (1.0 - np.eye(K)) / max(K - 1, 1))
            np.fill_diagonal(A, 0.0)
            self.A = A / A.sum(axis=1, keepdims=True)

        def fit(self, X, *args, **kwargs):
            super().fit(X, *args, **kwargs)
            self._sync_cov()
            if self.log_likelihood_ is not None:
                self.log_likelihood_ = float(self.log_likelihood_) - self._penalty()
            return self

        def n_params(self) -> int:
            K, F = self.K, self.F
            return super().n_params() - K * F + F * (F + 1) // 2

        @property
        def model_identity(self) -> str:
            return ident

        # ---------- the two output layers ----------
        def filtered_states(self, X) -> np.ndarray:
            """Daily layer: argmax of P(state on day t | days 0..t) (past-only)."""
            with np.errstate(invalid="ignore", divide="ignore"):
                alpha = self._forward(X)[3]
                return np.argmax(logsumexp(alpha, axis=2), axis=1)

        def phase_states(self, X) -> np.ndarray:
            """Phase layer: semi-Markov Viterbi; interior phases D_MIN..Dmax days, the first phase residual (1..Dmax), the last right-censored."""
            with np.errstate(invalid="ignore", divide="ignore"):
                emis = self._emission_loglik(X)
                T, K, D = emis.shape[0], self.K, self.Dmax
                dlp = self._duration_logpmf()
                res = residual_logpmf(dlp)
                lsurv = log_survival(dlp)
                logA = np.where(np.eye(K, dtype=bool), NINF, np.log(np.clip(self.A, 0.0, None)))
                log_pi = np.log(np.clip(self.pi, 0.0, None))
                cs = np.vstack([np.zeros(K), np.cumsum(emis, axis=0)])
                best = np.full((T + 1, K), NINF)                                 # best[t, k]: segmentation of [0, t) whose last phase (state k) ends at t
                back = np.zeros((T + 1, K, 2), dtype=int)                        # (previous state or -1, length)
                final = np.full(K, NINF)
                final_back = np.zeros((K, 2), dtype=int)
                for t in range(1, T + 1):
                    for k in range(K):
                        for dd in range(1, min(D, t) + 1):
                            s = t - dd
                            seg = cs[t, k] - cs[s, k]
                            if s == 0:
                                cand_int = log_pi[k] + res[k, dd - 1] + seg
                                prev = -1
                                cand_last = cand_int                              # one phase that is both first and last: residual law (survival not applied twice)
                            else:
                                j = int(np.argmax(best[s] + logA[:, k]))
                                base = best[s, j] + logA[j, k]
                                cand_int = base + dlp[k, dd - 1] + seg
                                cand_last = base + lsurv[k, dd - 1] + seg
                                prev = j
                            if t < T and cand_int > best[t, k]:
                                best[t, k] = cand_int
                                back[t, k] = (prev, dd)
                            if t == T and cand_last > final[k]:
                                final[k] = cand_last
                                final_back[k] = (prev, dd)
                k = int(np.argmax(final))
                out = np.empty(T, dtype=int)
                t = T
                prev, dd = final_back[k]
                while True:
                    out[t - dd: t] = k
                    t -= dd
                    if prev < 0 or t == 0:
                        break
                    k = prev
                    prev, dd = back[t, k]
                return out

    return H2HSMM
