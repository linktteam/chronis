"""WP11 step 3b: "something changed around this date", on one person's daily record. Separate and opt-in; it does not touch any fitting engine.

Method (criteria: tests/PREDECLARED_CRITERIA_WP11.md Part 3h):
1. Each feature: its usual weekday value removed (medians), divided by its robust spread, clipped at +/- CLIP so that a short spell cannot carry a claim.
2. No-change model: weekday means plus a smooth trend (degree 0, 1 or 2, by BIC), with day-to-day carry-over (one AR(1) coefficient per feature).
3. Change model: weekday means plus ONE level shift of at least MIN_DAYS days, either lasting to the end (one date) or ending again (two dates), with the same
   carry-over. The statistic is the best gain in log-likelihood (full covariance) over the no-change model, over every possible shift.
4. The threshold is the person's own: the same statistic on N_COPIES copies made from their no-change residuals (block resampling, so that spikes and heavy
   tails stay in), around a fitted smooth no-change record. p = (1 + copies at least as high) / (1 + copies).
5. A second shift is searched once, with the first one held in both models, at the same level.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.signal import lfilter

MIN_DAYS = 7          # the owner's shortest phase
MIN_SEEN = 4          # present days needed inside and outside a shift
MIN_PRESENT = 45
CLIP = 2.5
N_COPIES = 199
ALPHA = 0.05
BLOCK = 5
MAX_ROUNDS = 2
PHI_MAX = 0.95


@dataclass(frozen=True)
class ChangeResult:
    changed: bool
    dates: list                      # day indices (rows of the input): the first day of each new level
    p_value: float | None            # of the first search; None when withheld
    n_present: int
    withheld: str | None = None      # reason, when no answer is given
    rounds: list = field(default_factory=list)


def _standardise(X: np.ndarray, present: np.ndarray, dow: np.ndarray) -> np.ndarray:
    Z = np.zeros_like(X)
    for f in range(X.shape[1]):
        x = X[present, f]
        d = dow[present]
        med = np.median(x)
        week = np.array([np.median(x[d == k]) - med if np.any(d == k) else 0.0 for k in range(7)])
        r = x - week[d]
        r = r - np.median(r)
        s = 1.4826 * np.median(np.abs(r))
        if not s > 0:
            s = r.std()
        Z[present, f] = np.clip(r / s, -CLIP, CLIP) if s > 0 else 0.0
    return Z


def _candidates(present: np.ndarray) -> np.ndarray:
    """(start, end) of every shift: days start..end-1 are at the other level; end == T means it lasts."""
    T = len(present)
    c = np.concatenate([[0], np.cumsum(present)])
    s, e = np.triu_indices(T + 1, MIN_DAYS)
    keep = (s >= MIN_DAYS) & ((e == T) | (e <= T - MIN_DAYS))
    s, e = s[keep], e[keep]
    inside = c[e] - c[s]
    keep = (inside >= MIN_SEEN) & (c[T] - inside >= MIN_SEEN)
    return np.stack([s[keep], e[keep]], axis=1)


def _design(present: np.ndarray, dow: np.ndarray, degree: int, shifts) -> np.ndarray:
    t = np.linspace(-1.0, 1.0, len(present))
    cols = [(dow == k).astype(float) for k in range(7)]
    cols += [t ** p for p in range(1, degree + 1)]
    for s, e in shifts:
        h = np.zeros(len(present))
        h[s:e] = 1.0
        cols.append(h)
    return np.stack(cols, axis=1)


def _quasi_difference(M: np.ndarray, present: np.ndarray, phi: float) -> np.ndarray:
    """GLS transform for AR(1): over the present rows, m_t - phi m_{t-1} after a present day, sqrt(1 - phi^2) m_t otherwise."""
    after = np.concatenate([[False], present[1:] & present[:-1]])
    out = M * np.sqrt(1.0 - phi ** 2)
    out[after] = M[after] - phi * M[np.flatnonzero(after) - 1]
    return out[present]


def _fit_base(Z, present, dow, degree, held, phi):
    """(residual matrix after GLS, orthonormal basis of the transformed design) per distinct carry-over value."""
    D = _design(present, dow, degree, held)
    R = np.empty((int(present.sum()), Z.shape[1]))
    bases = []
    for f in range(Z.shape[1]):
        Df = _quasi_difference(D, present, phi[f])
        y = _quasi_difference(Z[:, f:f + 1], present, phi[f])[:, 0]
        U, sv, _ = np.linalg.svd(Df, full_matrices=False)
        U = U[:, sv > 1e-9 * sv[0]]
        R[:, f] = y - U @ (U.T @ y)
        bases.append(U)
    return R, bases


def _logdet(S: np.ndarray) -> float:
    return float(np.linalg.slogdet(S + 1e-9 * np.eye(len(S)))[1])


def _carry_over(Z, present, dow, degree, held) -> np.ndarray:
    D = _design(present, dow, degree, held)
    res = Z - D @ np.linalg.lstsq(D[present], Z[present], rcond=None)[0]
    pair = present[1:] & present[:-1]
    n = int(present.sum())
    num = (res[1:][pair] * res[:-1][pair]).mean(0) if pair.any() else np.zeros(Z.shape[1])
    den = (res[present] ** 2).mean(0)
    phi = np.where(den > 0, num / np.maximum(den, 1e-12), 0.0)
    return np.clip(phi + (1 + 3 * phi) / n, 0.0, PHI_MAX)          # small-sample correction of the lag-one estimate


def _scores(r, U, present, phi, cand) -> np.ndarray:
    """r'h / ||h|| for every candidate shift h (GLS-transformed, design projected out), by running sums instead of building each column.
    With Q the quasi-difference operator: r'Qh = (Q'r)'h, U'Qh = (Q'U)'h, and Q'Q is tridiagonal."""
    T = len(present)
    after = np.concatenate([[False], present[1:] & present[:-1]])
    c = np.sqrt(1.0 - phi ** 2)
    a, o = np.flatnonzero(after), np.flatnonzero(present & ~after)
    V = np.column_stack([r, U])
    row = np.cumsum(present) - 1
    W = np.zeros((T, V.shape[1]))
    W[o] += c * V[row[o]]
    W[a] += V[row[a]]
    W[a - 1] -= phi * V[row[a]]
    diag = np.zeros(T)
    diag[o] = c ** 2
    diag[a] = 1.0
    diag[a - 1] += phi ** 2
    off = np.zeros(T)                                                # off[t]: the entry of Q'Q between day t-1 and day t
    off[a] = -phi
    s, e = cand[:, 0], cand[:, 1]
    cw = np.vstack([np.zeros(V.shape[1]), np.cumsum(W, axis=0)])
    cd = np.concatenate([[0.0], np.cumsum(diag)])
    co = np.concatenate([[0.0], np.cumsum(off)])
    inner = cw[e] - cw[s]
    norm2 = cd[e] - cd[s] + 2.0 * (co[e] - co[s + 1]) - (inner[:, 1:] ** 2).sum(1)
    return np.where(norm2 > 1e-8, inner[:, 0] / np.sqrt(np.maximum(norm2, 1e-8)), 0.0)


def _search(Z, present, dow, held, cand):
    """The statistic and its ingredients for one record: (gain, best shift, degree, phi)."""
    n, F = int(present.sum()), Z.shape[1]
    nulls = []
    for degree in (0, 1, 2):
        phi = _carry_over(Z, present, dow, degree, held)
        R, _ = _fit_base(Z, present, dow, degree, held, phi)
        jac = 0.0                                                    # rows without a present day before are scaled
        first = present & ~np.concatenate([[False], present[:-1]])
        jac = 0.5 * first.sum() * np.sum(np.log(1 - phi ** 2))
        ll = -0.5 * n * _logdet(R.T @ R / n) + jac
        nulls.append((2 * ll - degree * F * np.log(n), ll, degree, phi))
    _, ll0, degree, phi = max(nulls, key=lambda v: v[0])
    R, bases = _fit_base(Z, present, dow, 0, held, phi)             # change model: flat base, one more shift
    G = np.stack([_scores(R[:, f], bases[f], present, float(phi[f]), cand) for f in range(F)])
    S = R.T @ R
    lam, V = np.linalg.eigh(S + 1e-9 * np.eye(F))
    q = ((V.T @ G) ** 2 / lam[:, None]).sum(0)                       # g' S^-1 g
    j = int(np.argmax(q))
    first = present & ~np.concatenate([[False], present[:-1]])
    ll1 = -0.5 * n * (_logdet(S / n) + np.log(max(1.0 - q[j], 1e-9))) + 0.5 * first.sum() * np.sum(np.log(1 - phi ** 2))
    return ll1 - ll0, (int(cand[j, 0]), int(cand[j, 1])), degree, phi


def _copies(Z, present, dow, degree, held, phi, rng, n_copies):
    """No-change records: the fitted smooth model (and the shifts already held) plus block-resampled innovations with the same carry-over."""
    D = _design(present, dow, degree, held)
    mean = D @ np.linalg.lstsq(D[present], Z[present], rcond=None)[0]
    res = Z - mean
    T = len(present)
    after = present & np.concatenate([[False], present[:-1]])
    idx = np.flatnonzero(after)
    innov = res[idx] - phi * res[idx - 1]
    innov = (innov - innov.mean(0)) * np.sqrt(len(idx) / max(len(idx) - D.shape[1], 1))       # undo the shrinkage of fitting
    m = len(innov)
    for _ in range(n_copies):
        starts = rng.integers(0, m, size=T // BLOCK + 2)
        e = innov[((starts[:, None] + np.arange(BLOCK)) % m).ravel()[:T]]
        e[0] = e[0] / np.sqrt(1 - phi ** 2)
        r = np.column_stack([lfilter([1.0], [1.0, -phi[f]], e[:, f]) for f in range(Z.shape[1])])
        yield np.where(present[:, None], np.clip(mean + r, -CLIP, CLIP), 0.0)


def change_check(X, *, seed: int = 0, alpha: float = ALPHA, n_copies: int = N_COPIES) -> ChangeResult:
    """X: days x features in calendar order (one row per day), NaN for a missing value. A day counts only if every feature is present."""
    X = np.asarray(X, float)
    if X.ndim != 2 or not X.shape[1]:
        raise ValueError("X must be days x features")
    if np.isinf(X).any():
        raise ValueError("X contains infinite values")
    present = ~np.isnan(X).any(axis=1)
    n = int(present.sum())
    if n < max(MIN_PRESENT, 8 * X.shape[1]):
        return ChangeResult(False, [], None, n, withheld="too few present days")
    if int((present[1:] & present[:-1]).sum()) < n // 3:
        return ChangeResult(False, [], None, n, withheld="too few consecutive days to measure carry-over")
    dow = np.arange(len(X)) % 7
    Z = _standardise(np.where(present[:, None], X, 0.0), present, dow)
    Z = Z[:, Z[present].std(axis=0) > 0]
    if not Z.shape[1]:
        return ChangeResult(False, [], None, n, withheld="no feature varies")
    cand = _candidates(present)
    rng = np.random.default_rng([seed, 11])
    held, rounds, p_first = [], [], None
    for _ in range(MAX_ROUNDS):
        gain, shift, degree, phi = _search(Z, present, dow, held, cand)
        high = sum(_search(Zc, present, dow, held, cand)[0] >= gain for Zc in _copies(Z, present, dow, degree, held, phi, rng, n_copies))
        p = (1 + high) / (1 + n_copies)
        p_first = p if p_first is None else p_first
        rounds.append({"gain": float(gain), "p": p, "shift": shift, "trend_degree": degree})
        if p > alpha:
            break
        held.append(shift)
        cand = cand[[not (abs(s - shift[0]) < MIN_DAYS and abs(e - shift[1]) < MIN_DAYS) for s, e in cand]]
    dates = sorted({d for s, e in held for d in (s, e) if d < len(X)})
    return ChangeResult(bool(held), dates, p_first, n, rounds=rounds)
