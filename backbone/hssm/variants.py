"""WP11 F5: opt-in engine variants of the baseline HSSM (owner rulings 2026-11-30). OFF by default: `fit_hssm(model_type="baseline")` is unchanged.

- `baseline+dw1`: label-free decorrelation of the input. The day-to-day difference of two consecutive calendar days removes the regime mean, so the covariance of
  the differences is the within-regime noise covariance up to a scale; it is estimated robustly (MinCovDet, random_state 0) and shrunk (OAS on the MCD support rows,
  the regularisation for about 150 days against 12 features); every row is multiplied by the symmetric inverse square root (eigenvalues floored at 1e-6 of the
  largest). The engine (GaussianHSMM, diagonal emissions) is unchanged and fits the transformed input; regime means and variances are in DW1 units and the
  whitening matrix is recorded in `convergence_metadata["engine_variant"]`.
- `baseline+dw1+b1`: DW1, and the dwell law is fixed before EM from a label-free persistence time scale (autocorrelation of the leading decorrelated axis over
  lags 1..10 calendar days, log-linear fit over lags with r > 0.05, at least 3 of them); for a candidate K the mean dwell is K / ((K - 1)(1 - exp(-1 / tau))),
  clipped to [2, Dmax], lognormal with log-sd 0.5; EM updates emissions and transitions only and BIC counts 2K fewer parameters. Without a time scale (fewer
  than 3 lags with r > 0.05, or a non-negative slope) the DW1 fit is used and the metadata says so.
Constants were fixed before any fit (criteria `tests/PREDECLARED_CRITERIA_WP11.md`, Part 3a and 3b) and were not tuned on golden users.
A service that runs a variant checks it at startup with `require_known_model_type` and refuses to start on an unknown name."""
from __future__ import annotations

import warnings

import numpy as np

from .model import GaussianHSMM

DW1 = "baseline+dw1"
DW1_B1 = "baseline+dw1+b1"
BASELINE_VARIANTS = (DW1, DW1_B1)
DUAL_MODEL_TYPES = ("dual_timescale", "dual", "full_hssm")
KNOWN_MODEL_TYPES = ("baseline",) + BASELINE_VARIANTS + DUAL_MODEL_TYPES

MCD_RANDOM_STATE = 0
EIG_FLOOR = 1e-6
B1_LAGS = tuple(range(1, 11))
B1_R_MIN = 0.05
B1_MIN_LAGS = 3
B1_LOG_SD = 0.5
B1_D_MIN = 2.0


def require_known_model_type(model_type: str) -> str:
    """Startup and call check: the name of a known engine; anything else raises ValueError (the service must refuse to start)."""
    if not isinstance(model_type, str) or model_type not in KNOWN_MODEL_TYPES:
        raise ValueError(f"unknown HSSM model_type {model_type!r}; known: {', '.join(KNOWN_MODEL_TYPES)}")
    return model_type


# ---------------------------------------------------------------- DW1
def calendar_rows(X: np.ndarray, timestamps: np.ndarray | None) -> np.ndarray:
    """The rows on the daily calendar lattice (gaps as NaN rows), as the baseline model places them; the rows themselves without timestamps."""
    X = np.asarray(X, dtype=float)
    return X if timestamps is None else GaussianHSMM._build_calendar_grid(X, timestamps)


def consecutive_differences(G: np.ndarray) -> np.ndarray:
    ok = ~np.isnan(G).any(axis=1)
    idx = np.where(ok[1:] & ok[:-1])[0] + 1
    return G[idx] - G[idx - 1]


def noise_covariance(D: np.ndarray) -> np.ndarray:
    from sklearn.covariance import OAS, MinCovDet
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mcd = MinCovDet(random_state=MCD_RANDOM_STATE).fit(D)
        return OAS(assume_centered=False).fit(D[mcd.support_]).covariance_


def whitening_matrix(C: np.ndarray) -> np.ndarray:
    lam, V = np.linalg.eigh((C + C.T) / 2)
    lam = np.maximum(lam, EIG_FLOOR * lam.max())
    return (V / np.sqrt(lam)) @ V.T


def dw1_transform(X: np.ndarray, timestamps: np.ndarray | None = None) -> tuple:
    """(the transformed rows, the whitening matrix). A row with any missing feature stays missing (NaN)."""
    X = np.asarray(X, dtype=float)
    D = consecutive_differences(calendar_rows(X, timestamps))
    if len(D) <= X.shape[1] + 1:
        raise ValueError(f"{DW1} needs more than {X.shape[1] + 1} pairs of consecutive present days, got {len(D)}")
    W = whitening_matrix(noise_covariance(D))
    Y = X @ W
    Y[np.isnan(X).any(axis=1)] = np.nan
    return Y, W


# ---------------------------------------------------------------- B1
def _autocorr(z: np.ndarray, h: int) -> float:
    a, b = z[:-h], z[h:]
    ok = ~np.isnan(a) & ~np.isnan(b)
    if ok.sum() < 3:
        return float("nan")
    zc = z[~np.isnan(z)]
    m, v = zc.mean(), zc.var()
    return float(np.mean((a[ok] - m) * (b[ok] - m)) / v) if v > 0 else float("nan")


def persistence_tau(G: np.ndarray) -> float | None:
    """The time scale (calendar days) of the leading axis of the decorrelated rows on the calendar lattice; None when there is no usable time scale."""
    ok = ~np.isnan(G).any(axis=1)
    if ok.sum() < 3:
        return None
    Z = G[ok] - G[ok].mean(axis=0)
    _, _, Vt = np.linalg.svd(Z, full_matrices=False)
    z = np.full(len(G), np.nan)
    z[ok] = Z @ Vt[0]
    hs, lr = [], []
    for h in B1_LAGS:
        if h >= len(z):
            break
        r = _autocorr(z, h)
        if r == r and r > B1_R_MIN:
            hs.append(h)
            lr.append(np.log(r))
    if len(hs) < B1_MIN_LAGS:
        return None
    b = np.polyfit(np.asarray(hs, float), np.asarray(lr), 1)[0]
    return float(-1.0 / b) if b < 0 else None


def b1_mean_dwell(tau: float, K: int, dmax: int) -> float:
    return float(np.clip(K / ((K - 1) * (1.0 - np.exp(-1.0 / tau))), B1_D_MIN, dmax))


def fixed_dwell_class(mean_dwell: float, log_sd: float = B1_LOG_SD):
    """A GaussianHSMM whose lognormal dwell law has the given mean and log-sd in every state and is never updated by EM; BIC counts 2K fewer parameters."""
    mu_ln = float(np.log(mean_dwell) - log_sd ** 2 / 2)

    class FixedDwellHSMM(GaussianHSMM):
        fixed_dwell_mean = float(mean_dwell)

        def _set_dwell(self):
            self.dur_mu = np.full(self.K, mu_ln)
            self.dur_sigma = np.full(self.K, float(log_sd))

        def _init_params(self, X, mean_dwell_guess: float = 20.0):
            super()._init_params(X, mean_dwell_guess)
            self._set_dwell()

        def _m_step(self, X, regime_post, entry_post, xi_counts):
            super()._m_step(X, regime_post, entry_post, xi_counts)
            self._set_dwell()

        def n_params(self) -> int:
            return super().n_params() - 2 * self.K

        @property
        def model_identity(self) -> str:
            return DW1_B1

    return FixedDwellHSMM


def prepare_variant(model_type: str, X: np.ndarray, timestamps: np.ndarray | None, max_duration: int) -> tuple:
    """(the input to fit, a function K -> model class or None, the metadata record). Only for the baseline variants."""
    Y, W = dw1_transform(X, timestamps)
    meta = {"name": model_type, "whitening_matrix": W.tolist(), "units": "DW1 (decorrelated) units"}
    if model_type == DW1:
        return Y, None, meta
    tau = persistence_tau(calendar_rows(Y, timestamps))
    meta["b1_tau_days"] = tau
    if tau is None:
        meta["b1_applied"] = False
        return Y, None, meta
    meta["b1_applied"] = True
    meta["b1_mean_dwell_by_k"] = {}

    def cls_for_k(k: int):
        d = b1_mean_dwell(tau, k, max_duration)
        meta["b1_mean_dwell_by_k"][int(k)] = d
        return fixed_dwell_class(d)
    return Y, cls_for_k, meta
