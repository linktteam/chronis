"""Part A: the module's four members against the reviewer's five errors, with the reference's future mask and without it."""
import math, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import paths  # noqa: F401
import studies
from chronis_signals.series import H, cuts, target, team_value

WANT = {"nh_dev": 0.311, "nh_conf": 0.305, "norway_all": 0.210, "lifesnaps": 0.342, "california": 0.287}


def series_errors(s, first_cut, min_present, min_cuts, masked):
    x, p, T = s.x, s.p, len(s.x)
    sd = float(np.std([v for v, q in zip(x, p) if q]))
    if sd == 0:
        return None
    ahead = (lambda t: [h for h in range(1, H + 1) if t + h < T and p[t + h]]) if masked else None
    total = np.cumsum(p)
    out = []
    for c in cuts(x, p, s.dow, ahead):
        y = target(x, p, c.t)
        if y is None or c.t < first_cut or total[c.t] < min_present:
            continue
        out.append([(v - y) ** 2 / sd ** 2 for v in (c.own, c.last7, c.carry, c.slow, team_value(c))])
    return np.mean(out, 0) if len(out) >= min_cuts else None


def person(args):
    series, rule, masked = args
    e = [series_errors(s, *rule, masked) for s in series]
    e = [v for v in e if v is not None]
    return np.mean(e, 0) if e else None


if __name__ == "__main__":
    ok = True
    for name, want in WANT.items():
        people = studies.load(name)
        rule = (59, 0, 1) if name.startswith("nh") else (29, 20, 10)
        res = {}
        for masked in (True, False):
            with ProcessPoolExecutor(2) as pool:
                rows = [r for r in pool.map(person, [(v, rule, masked) for v in people.values()]) if r is not None]
            res[masked] = np.mean(rows, 0)
        m = res[True]
        good = abs(m[4] - want) <= 0.002
        ok &= bool(good)
        print(f"{name:12s} people {len(rows):3d} | as reference {m[4]:.4f} (want {want:.3f}) {'OK' if good else 'FAIL'}"
              f" | product form {res[False][4]:.4f} | members " + " ".join(f"{v:.4f}" for v in m[:4]))
    sys.exit(0 if ok else 1)
