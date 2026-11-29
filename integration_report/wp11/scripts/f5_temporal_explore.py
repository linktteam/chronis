"""WP11 F5, criteria Part 2f (EXPLORATORY, after reading Part 2e): truth-access LDA day probabilities smoothed by a sticky 3-state Markov chain with the planted
mean run length; and the fitted mean dwell of the stored HSSM K = 3 fits. usage: python f5_temporal_explore.py PACK_ROOT FITS.jsonl OUT.txt"""
from __future__ import annotations

import json
import os
import sys
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import f5_forced_k as F  # noqa: E402
import f5_pack as P  # noqa: E402


def planted_mean_run(reg) -> float:
    reg = np.asarray(reg)
    runs, n = [], 1
    for t in range(1, len(reg)):
        if reg[t] == reg[t - 1]:
            n += 1
        else:
            runs.append(n)
            n = 1
    runs.append(n)
    return float(np.mean(runs))


def sticky_smooth(prob, present, stay: float):
    """Forward-backward over rows with a sticky transition matrix; absent rows carry no evidence (likelihood 1). prob: per-row class probabilities."""
    T, K = prob.shape
    A = np.full((K, K), (1 - stay) / (K - 1))
    np.fill_diagonal(A, stay)
    lik = np.where(present[:, None], np.clip(prob, 1e-12, None), 1.0)
    alpha = np.zeros((T, K))
    a = np.full(K, 1.0 / K) * lik[0]
    alpha[0] = a / a.sum()
    for t in range(1, T):
        a = (alpha[t - 1] @ A) * lik[t]
        alpha[t] = a / a.sum()
    beta = np.ones((T, K))
    for t in range(T - 2, -1, -1):
        b = A @ (lik[t + 1] * beta[t + 1])
        beta[t] = b / b.sum()
    post = alpha * beta
    return post.argmax(axis=1)


def lda_probs(X, present, reg):
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    out = np.full((len(X), 3), 1.0 / 3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out[present] = cross_val_predict(LinearDiscriminantAnalysis(), X[present], np.asarray(reg)[present].astype(int),
                                         cv=StratifiedKFold(n_splits=F.N_FOLDS, shuffle=True, random_state=F.RS), method="predict_proba")
    return out


def main(argv):
    root, fits, out_txt = argv[1:4]
    recs = [json.loads(line) for line in open(fits)]
    L = ["WP11 F5 Part 2f, EXPLORATORY (written after reading Part 2e; truth used twice; a ceiling indication, not a method; no bar comparison).", ""]
    for tier in ("easy", "hard"):
        f1s, fls, dw3, dwq, runs = [], [], [], [], []
        for uid in [u for u in P.USERS if u.startswith(tier)]:
            u = P.load_user(root, uid)
            present = ~np.asarray(u["day_missing"], dtype=bool)
            reg = np.asarray(u["regimes"]).astype(int)
            mr = planted_mean_run(reg)
            pred = sticky_smooth(lda_probs(np.asarray(u["X"], float), present, reg), present, 1 - 1 / mr)
            s = F.score_oracle(pred, reg, present)
            f1s.append(s["f1_strict"])
            fls.append(s["tf_main"])
            runs.append(mr)
            for arm, acc in (("N", dw3), ("Q", dwq)):
                pk = next(r for r in recs if r.get("ok") and r["job"]["user"] == uid and r["job"]["mode"] == "FULL" and r["job"].get("arm", "N") == arm)["per_k"]["3"]
                acc.append(float(np.median(np.exp(np.asarray(pk["duration_mu"]) + np.asarray(pk["duration_sigma"]) ** 2 / 2))))
        L.append(f"tier {tier}: sticky-smoothed truth-access LDA macro-F1 strict median {np.median(f1s):.3f} mean {np.mean(f1s):.3f} (min {min(f1s):.3f}); false transitions/100d median {np.median(fls):.1f}")
        L.append(f"   planted mean run median {np.median(runs):.1f} days; fitted mean dwell (median over states, then users): H3 {np.median(dw3):.1f} days, H3Q {np.median(dwq):.1f} days")
        L.append("   per user F1: " + " ".join(f"{x:.2f}" for x in f1s))
    open(out_txt, "w").write("\n".join(L) + "\n")
    print(open(out_txt).read())


if __name__ == "__main__":
    main(sys.argv)
