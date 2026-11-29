"""WP11 F5 dwell diagnosis D1 (criteria Part 3a; planted labels used: DIAGNOSIS ONLY, never ships).
For each pack user at K = 3, on the baseline input (N) and on the DW1 input (DW): the converged log-likelihood of the production restart best (stored FULL records) against
one EM run of the same model, iterations and tolerance started from the planted solution. usage: python f5_dwell.py PACK_ROOT FITS.jsonl OUT.json OUT.txt"""
from __future__ import annotations

import contextlib
import io
import json
import logging
import os
import sys
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import f5_forced_k as F  # noqa: E402
import f5_pack as P  # noqa: E402

K = 3
SIGMA_FLOOR = 0.3
SHARE = 2.0 / 3.0


def planted_runs(reg) -> list:
    reg = np.asarray(reg)
    runs, n = [], 1
    for t in range(1, len(reg)):
        if reg[t] == reg[t - 1]:
            n += 1
        else:
            runs.append(n)
            n = 1
    runs.append(n)
    return runs


def planted_start(X, reg, present) -> dict:
    """Parameters of the planted solution: emission moments from the planted labels (present rows), transitions from planted switches, a lognormal dwell from the planted runs."""
    Xp, rp = X[present], np.asarray(reg)[present]
    mu = np.vstack([np.nanmean(Xp[rp == k], axis=0) for k in range(K)])
    var = np.vstack([np.nanvar(Xp[rp == k], axis=0) for k in range(K)]) + 1e-3
    A = np.ones((K, K))
    np.fill_diagonal(A, 0.0)
    r = np.asarray(reg)
    for t in range(1, len(r)):
        if r[t] != r[t - 1]:
            A[r[t - 1], r[t]] += 1.0
    A = A / A.sum(axis=1, keepdims=True)
    lr = np.log(np.asarray(planted_runs(reg), dtype=float))
    dmu = np.full(K, lr.mean())
    dsg = np.full(K, max(float(lr.std()), SIGMA_FLOOR))
    return dict(pi=np.full(K, 1.0 / K), A=A, mu=mu, var=var, dur_mu=dmu, dur_sigma=dsg)


def fit_from(X, ts, start: dict, n_iter: int, max_duration: int):
    """One EM run of the production model class started at `start` (the random initialisation is replaced; nothing else changes)."""
    from backbone.hssm.model import GaussianHSMM
    m = GaussianHSMM(n_regimes=K, n_features=X.shape[1], max_duration=max_duration, seed=0)

    def init(_X, mean_dwell_guess: float = 20.0):
        for k_, v in start.items():
            setattr(m, k_, np.array(v, dtype=float))
        m.duration_optimizer_success_ = {k: True for k in range(K)}
        m.duration_fallback_used_ = False
        m.duration_optimizer_messages_ = {k: "planted start" for k in range(K)}
    m._init_params = init
    m.fit(X, n_iter=n_iter, verbose=False, timestamps=ts)
    ll = float(m.log_likelihood_)                                      # EM value, read before any further forward pass (Part 2d)
    post, _, _ = m._forward_backward(m._build_calendar_grid(X, ts) if ts is not None else X)
    dwell = np.exp(np.asarray(m.dur_mu) + np.asarray(m.dur_sigma) ** 2 / 2)
    return ll, np.argmax(post, axis=1), dwell, bool(m.converged_)


def stored(recs, uid, arm):
    r = next(r for r in recs if r.get("ok") and r["job"]["user"] == uid and r["job"]["mode"] == "FULL" and r["job"].get("arm", "N") == arm)
    return r["per_k"][str(K)]


def reading(n_higher: int, n_lower: int, n: int) -> str:
    if n_higher >= SHARE * n:
        return "OPTIMISATION PROBLEM"
    if n_lower >= SHARE * n:
        return "MODEL PREFERS SWITCHING"
    return "MIXED"


def main(argv):
    root, fits, out_json, out_txt = argv[1:5]
    logging.disable(logging.CRITICAL)
    recs = [json.loads(line) for line in open(fits)]
    res = {}
    for uid in P.USERS:
        u = P.load_user(root, uid)
        present = ~np.asarray(u["day_missing"], dtype=bool)
        reg = np.asarray(u["regimes"]).astype(int)
        X0 = np.asarray(u["X"], dtype=float)
        row = {}
        for arm in ("N", "DW"):
            X = P.apply_arm(arm, X0, reg)[0]
            st = stored(recs, uid, arm)
            with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                warnings.simplefilter("ignore")
                ll, states, dwell, conv = fit_from(X, u["ts"], planted_start(X, reg, present), P.N_ITER, P.MAX_DURATION)
            prod_states = np.asarray(st["states"]).astype(int)
            pdw = np.exp(np.asarray(st["duration_mu"]) + np.asarray(st["duration_sigma"]) ** 2 / 2)
            row[arm] = dict(ll_restart=float(st["ll"]), ll_planted_start=ll, planted_start_converged=conv,
                            f1_restart=F.macro_f1(F.map_labels(prod_states[present], reg[present], "STRICT"), reg[present]),
                            f1_planted_start=F.macro_f1(F.map_labels(states[present], reg[present], "STRICT"), reg[present]),
                            dwell_restart=float(np.median(pdw)), dwell_planted_start=float(np.median(dwell)), planted_mean_run=float(np.mean(planted_runs(reg))))
        res[uid] = row
    json.dump(res, open(out_json, "w"), indent=1)
    L = ["WP11 F5 dwell diagnosis D1 (Part 3a). Planted labels used: DIAGNOSIS ONLY. K = 3. ll: converged EM log-likelihood (higher is better).", ""]
    for tier in ("easy", "hard"):
        uids = [x for x in P.USERS if x.startswith(tier)]
        for arm in ("N", "DW"):
            d = [res[x][arm]["ll_planted_start"] - res[x][arm]["ll_restart"] for x in uids]
            hi, lo = sum(1 for v in d if v > 1e-6), sum(1 for v in d if v < -1e-6)
            g = lambda k: float(np.median([res[x][arm][k] for x in uids]))  # noqa: E731
            L.append(f"{tier} {arm:2s}: planted start higher in {hi}, lower in {lo} of {len(uids)} (median ll difference {np.median(d):+.1f}) -> {reading(hi, lo, len(uids))}")
            L.append(f"   median F1 restart {g('f1_restart'):.3f} / planted start {g('f1_planted_start'):.3f}; median fitted dwell restart {g('dwell_restart'):.1f} / planted start {g('dwell_planted_start'):.1f} days (planted mean run {g('planted_mean_run'):.1f})")
        L.append("")
    open(out_txt, "w").write("\n".join(L) + "\n")
    print(open(out_txt).read())


if __name__ == "__main__":
    main(sys.argv)
