"""Per-series arrays of everything the marks need, for every cutoff from day 14 with a target."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import paths  # noqa: F401
import studies
from chronis_signals.series import H, cuts, target

FIRST = 13      # cutoff index of day 14


def one_series(s):
    x, p = s.x, s.p
    present = [v for v, q in zip(x, p) if q]
    sd = float(np.std(present))
    if sd == 0:
        return None
    rows = [c for c in cuts(x, p, s.dow)]
    if not rows:
        return None
    y = [target(x, p, c.t) for c in rows]
    col = lambda f: np.array([getattr(c, f) for c in rows], float)
    out = {f: col(f) for f in ("t", "own", "last7", "carry", "slow", "usual", "last14", "last28", "share14", "sd", "recent")}
    out["y"] = np.array([np.nan if v is None else v for v in y])
    out["sd_series"] = sd
    out["activity"] = s.name in studies.ACTIVITY
    out["four"] = (out["own"] + out["last7"] + out["carry"] + out["slow"]) / 4
    return out


def _person(series):
    return [r for r in (one_series(s) for s in series) if r is not None]


def collect(name):
    people = studies.load(name)
    with ProcessPoolExecutor(2) as pool:
        out = list(pool.map(_person, people.values()))
    return [v for v in out if v]


def past_errors(r, value):
    """For every cutoff: number and sum of squares of the team's errors whose 7 days have all passed."""
    t = r["t"].astype(int)
    e2 = (r["y"] - value) ** 2
    ok = np.isfinite(e2)
    n = np.concatenate([[0], np.cumsum(ok)])
    q = np.concatenate([[0.0], np.cumsum(np.where(ok, e2, 0.0))])
    k = np.searchsorted(t + H, t, side="right")
    return n[k], q[k]


def scale(r, value, c, n0):
    n, q = past_errors(r, value)
    return np.sqrt((n0 * (c * r["sd"]) ** 2 + q) / (n0 + n))


def cases(r):
    return np.isfinite(r["y"]) & (r["t"] >= FIRST) & (r["sd"] > 1e-9)     # no variation yet: the module withholds
