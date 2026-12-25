"""WP11 step 3b, stage 1 (criteria Part 3h): change_check on made-up people. Resumable: one line per person.
usage: PYTHONPATH=. python change_check_study.py OUT.jsonl FIRST_SEED PEOPLE_PER_KIND [workers]"""
import json
import sys
import time
from multiprocessing import Pool

import numpy as np

from backbone.hssm.change_check import change_check

KINDS = {"A": "plain days", "B": "carry-over 0.7", "C": "weekends and season", "D": "slow drift", "E": "3-day illnesses", "F": "lasting step", "G": "3-week break"}
T = 150


def person(kind: str, i: int, seed: int):
    g = np.random.default_rng([seed, i, "ABCDEFG".index(kind), 3])
    F = 3 if i % 2 == 0 else 8
    phi = 0.7 if kind == "B" else 0.3 if kind in "FG" else float(g.uniform(0.0, 0.5))
    C = 0.7 * np.eye(F) + 0.3                                             # correlated features, unit variance
    e = g.multivariate_normal(np.zeros(F), C, size=T)
    X = np.empty((T, F))
    X[0] = e[0]
    for t in range(1, T):
        X[t] = phi * X[t - 1] + np.sqrt(1 - phi ** 2) * e[t]
    t = np.arange(T)
    truth = []
    sign = g.choice([-1.0, 1.0], size=F)
    if kind == "C":
        X += np.isin((t + int(g.integers(7))) % 7, (5, 6))[:, None] * sign * 1.5
        X += np.sin(2 * np.pi * (t / 365 + g.uniform()))[:, None] * sign * 1.0
    if kind == "D":
        X += (t / (T - 1))[:, None] * sign * 2.0
    if kind == "E":
        while True:
            starts = np.sort(g.integers(5, T - 8, size=3))
            if np.diff(starts).min() >= 14:
                break
        for s in starts:
            X[s:s + 3] += 3.0 * sign
    if kind == "F":
        s = int(g.integers(30, T - 30))
        X[s:] += sign
        truth = [s]
    if kind == "G":
        s = int(g.integers(30, T - 51))
        X[s:s + 21] += sign
        truth = [s, s + 21]
    X[g.random(T) < 0.07] = np.nan
    return X, truth


def run(job):
    kind, i, seed = job
    X, truth = person(kind, i, seed)
    t0 = time.time()
    r = change_check(X, seed=seed + i)
    found = bool(truth) and all(any(abs(d - w) <= 7 for d in r.dates) for w in truth)
    return {"kind": kind, "i": i, "seed": seed, "changed": r.changed, "dates": [int(d) for d in r.dates], "truth": truth, "found": found, "p": r.p_value, "withheld": r.withheld,
            "seconds": round(time.time() - t0, 2)}


def table(rows):
    out = ["kind                      n   changed   found   dates per person who is told 'changed'"]
    for k, name in KINDS.items():
        r = [x for x in rows if x["kind"] == k]
        if not r:
            continue
        said = [x for x in r if x["changed"]]
        found = f"{100 * np.mean([x['found'] for x in r]):5.1f}%" if k in "FG" else "    - "
        out.append(f"{k} {name:22s} {len(r):4d}  {100 * len(said) / len(r):6.1f}%  {found}   {np.mean([len(x['dates']) for x in said]) if said else 0:.2f}")
    return "\n".join(out)


if __name__ == "__main__":
    out, first, per_kind = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    workers = int(sys.argv[4]) if len(sys.argv) > 4 else 2
    try:
        rows = [json.loads(line) for line in open(out)]
    except FileNotFoundError:
        rows = []
    done = {(r["kind"], r["i"], r["seed"]) for r in rows}
    jobs = [(k, i, first) for i in range(per_kind) for k in KINDS if (k, i, first) not in done]
    budget, start = 560, time.time()
    with Pool(workers) as pool, open(out, "a") as f:
        for row in pool.imap_unordered(run, jobs):
            f.write(json.dumps(row) + "\n")
            f.flush()
            rows.append(row)
            if time.time() - start > budget:
                break
    print(f"done {len(rows)} of {per_kind * len(KINDS)}")
    print(table(rows))
