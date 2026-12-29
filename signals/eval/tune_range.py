"""Part B: choose C, N0, Z on tuning people (CRITERIA_JOB1.md section 4)."""
import json
import numpy as np
import paths  # noqa: F401
import lib, studies


GRID_C, GRID_N0 = (0.4, 0.5, 0.6, 0.7, 0.8), (7, 14, 28, 56, 112)


def weighted_quantile(v, w, q):
    order = np.argsort(v, kind="stable")
    cum = np.cumsum(w[order])
    return float(v[order][np.searchsorted(cum, q * cum[-1])])


def table(people, c, n0, key="four"):
    ratio, width = [], []
    for person in people:
        for r in person:
            m = lib.cases(r)
            s = lib.scale(r, r[key], c, n0)[m]
            ratio.append(np.abs(r["y"][m] - r[key][m]) / s)
            width.append(s / r["sd_series"])
    return np.concatenate(ratio), np.concatenate(width)


def choose(data, key="four"):
    res = []
    for c in GRID_C:
        for n0 in GRID_N0:
            tabs = {name: table(data[name], c, n0, key) for name in data}
            v = np.concatenate([tabs[n][0] for n in data])
            w = np.concatenate([np.full(len(tabs[n][0]), 1.0 / len(tabs[n][0])) for n in data])
            z = weighted_quantile(v, w, 0.80)
            cover = {n: float(np.mean(tabs[n][0] <= z)) for n in data}
            width = float(np.mean([z * tabs[n][1].mean() for n in data]))
            res.append(dict(c=c, n0=n0, z=round(z, 4), cover={n: round(a, 4) for n, a in cover.items()}, width=round(width, 4)))
    inside = [r for r in res if all(0.78 <= a <= 0.82 for a in r["cover"].values())]
    if inside:
        best = min(inside, key=lambda r: r["width"])
    else:
        best = min(res, key=lambda r: max(abs(a - 0.8) for a in r["cover"].values()))
    return best, res, len(inside)


if __name__ == "__main__":
    data = {n: lib.collect(n) for n in studies.TUNING}
    best, res, k = choose(data)
    for r in res:
        print(r)
    print("pairs inside 78-82% on both:", k)
    print("CHOSEN", json.dumps(best))
