"""WP11 F5 prototype DW1 (criteria Part 3a): label-free decorrelation of the HSSM input from day-to-day differences. Model identity string `baseline+dw1`.
Inside a regime the difference of two consecutive present days removes the regime mean, so the covariance of the differences is the within-regime noise covariance up to
a scale; a robust estimate (MinCovDet) discards the few differences that cross a regime change; OAS shrinkage regularises it (about 150 days against 12 features).
No planted label and no parameter fitted to any golden user is used."""
from __future__ import annotations

import warnings

import numpy as np

IDENTITY = "baseline+dw1"
MCD_RANDOM_STATE = 0
EIG_FLOOR = 1e-6


def consecutive_differences(X: np.ndarray, fit_rows: np.ndarray | None = None) -> np.ndarray:
    """Differences x_t - x_{t-1} for consecutive rows t-1, t that are both fully present and both among the fitting rows."""
    X = np.asarray(X, dtype=float)
    ok = ~np.isnan(X).any(axis=1)
    if fit_rows is not None:
        ok = ok & np.asarray(fit_rows, dtype=bool)
    idx = np.where(ok[1:] & ok[:-1])[0] + 1
    return X[idx] - X[idx - 1]


def noise_covariance(D: np.ndarray) -> np.ndarray:
    """Robust (MinCovDet) then shrunk (OAS on the MCD support rows) covariance of the differences."""
    from sklearn.covariance import OAS, MinCovDet
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mcd = MinCovDet(random_state=MCD_RANDOM_STATE).fit(D)
        support = D[mcd.support_]
        return OAS(assume_centered=False).fit(support).covariance_


def whitening_matrix(C: np.ndarray) -> np.ndarray:
    lam, V = np.linalg.eigh((C + C.T) / 2)
    lam = np.maximum(lam, EIG_FLOOR * lam.max())
    return (V / np.sqrt(lam)) @ V.T


def diff_whiten(X: np.ndarray, fit_rows: np.ndarray | None = None) -> tuple:
    """(the transformed matrix, the whitening matrix). Absent cells stay NaN. fit_rows: rows used to estimate (default all)."""
    X = np.asarray(X, dtype=float)
    D = consecutive_differences(X, fit_rows)
    if len(D) <= X.shape[1] + 1:
        raise ValueError(f"DW1 needs more than {X.shape[1] + 1} consecutive present pairs, got {len(D)}")
    W = whitening_matrix(noise_covariance(D))
    Y = X @ W
    Y[np.isnan(X).any(axis=1)] = np.nan
    return Y, W
