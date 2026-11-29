"""WP11 F5 prototype B1 "dwell from persistence" (criteria Part 3b), on the DW1 input. Model identity string `baseline+dw1+b1`.
The dwell law is fixed before EM from a label-free time-scale estimate (autocorrelation of the leading axis of the decorrelated input); EM updates emissions and
transitions only. Study prototype: the production restart loop is reused by substituting the model class inside `backbone.hssm.fitting` for one call."""
from __future__ import annotations

import contextlib

import numpy as np

IDENTITY = "baseline+dw1+b1"
LAGS = tuple(range(1, 11))
R_MIN = 0.05
MIN_LAGS = 3
LOG_SD = 0.5
D_MIN = 2.0


def leading_projection(Y: np.ndarray) -> np.ndarray:
    """Projection of the centred present rows on their first principal axis (NaN on absent rows)."""
    ok = ~np.isnan(Y).any(axis=1)
    Z = Y[ok] - Y[ok].mean(axis=0)
    _, _, Vt = np.linalg.svd(Z, full_matrices=False)
    out = np.full(len(Y), np.nan)
    out[ok] = Z @ Vt[0]
    return out


def autocorr(z: np.ndarray, h: int) -> float:
    a, b = z[:-h], z[h:]
    ok = ~np.isnan(a) & ~np.isnan(b)
    if ok.sum() < 3:
        return float("nan")
    zc = z[~np.isnan(z)]
    m, v = zc.mean(), zc.var()
    return float(np.mean((a[ok] - m) * (b[ok] - m)) / v) if v > 0 else float("nan")


def persistence_tau(Y: np.ndarray) -> float | None:
    """Time scale tau from log r(h) = c - h / tau over lags with r(h) > 0.05; None when fewer than 3 such lags or a non-negative slope."""
    z = leading_projection(Y)
    hs, lr = [], []
    for h in LAGS:
        r = autocorr(z, h)
        if r == r and r > R_MIN:
            hs.append(h)
            lr.append(np.log(r))
    if len(hs) < MIN_LAGS:
        return None
    b = np.polyfit(np.asarray(hs, float), np.asarray(lr), 1)[0]
    return float(-1.0 / b) if b < 0 else None


def mean_dwell(tau: float, K: int, dmax: int) -> float:
    lam = np.exp(-1.0 / tau)
    return float(np.clip(K / ((K - 1) * (1.0 - lam)), D_MIN, dmax))


def fixed_dwell_class(D: float, log_sd: float = LOG_SD):
    """A GaussianHSMM whose lognormal dwell law has mean D and log-sd `log_sd` for every state and is never updated; BIC counts 2K fewer parameters."""
    from backbone.hssm.model import GaussianHSMM
    mu_ln = float(np.log(D) - log_sd ** 2 / 2)

    class FixedDwellHSMM(GaussianHSMM):
        def _set(self):
            self.dur_mu = np.full(self.K, mu_ln)
            self.dur_sigma = np.full(self.K, float(log_sd))

        def _init_params(self, X, mean_dwell_guess: float = 20.0):
            super()._init_params(X, mean_dwell_guess)
            self._set()

        def _m_step(self, X, regime_post, entry_post, xi_counts):
            super()._m_step(X, regime_post, entry_post, xi_counts)
            self._set()

        def n_params(self) -> int:
            return super().n_params() - 2 * self.K

        @property
        def model_identity(self) -> str:
            return IDENTITY
    FixedDwellHSMM.fixed_dwell_mean = D
    return FixedDwellHSMM


@contextlib.contextmanager
def model_class(cls):
    """Substitute the model class the production restart loop constructs, for one call (study prototype only)."""
    import backbone.hssm.fitting as fitting
    old = fitting.GaussianHSMM
    fitting.GaussianHSMM = cls
    try:
        yield
    finally:
        fitting.GaussianHSMM = old
