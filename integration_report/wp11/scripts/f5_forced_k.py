"""WP11 F5 checkpoint (criteria Part 2e): forced K = 3, naive baselines and a truth-access reference on the 20 development users of the pack.
No new HSSM fit: the K = 3 and K = 4 fits are the stored FULL records of `f5_pack_fits.jsonl` (baseline arm N, and the K = 3 fits of arms Q and R).
usage:  python f5_forced_k.py PACK_ROOT FITS.jsonl OUT.json OUT.txt
Every definition, threshold and reading is declared in tests/PREDECLARED_CRITERIA_WP11.md Part 2e (dated before any number was computed). Not an acceptance result."""
from __future__ import annotations

import json
import os
import sys
import warnings

import numpy as np
from scipy.optimize import linear_sum_assignment

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import f5_pack as P  # noqa: E402

REGIMES = (0, 1, 2)
TOL_MAIN, TOL_EXACT = 2, 0
N_BOOT, BOOT_SEED = 10000, 12001
ROUND = 12                                       # decimals: threshold comparisons ignore float noise below 1e-12
RS = 0                                           # random_state of k-means, GMM and the cross-validation
N_FOLDS = 5
QDA_REG = 1e-3
K_COST_MEAN, K_COST_ABS = 0.05, 0.02             # R-K and R-D
M_VALUE = 0.02                                   # R-M
C_GAP, C_AT = 0.10, 0.05                         # R-C
OPA_EASY, OPA_HARD, OPA_WITHIN = 0.914, 0.477, 0.10   # R-O (REPORTED by opa on 26 users, a different set)
BARS = {"easy": 0.95, "hard": 0.788}
NAIVE = ("KM3", "GD3", "GF3", "KM4", "GD4", "GF4")
ORACLES = ("QDA", "LDA")
HSSM = ("H4", "H3", "H3Q", "H3R")
METHODS = HSSM + NAIVE + ORACLES


# ---------------------------------------------------------------- scoring
def map_labels(pred, reg, mode: str):
    """Turn fitted labels into planted-regime labels (-1 = no regime). STRICT: one-to-one optimal assignment maximising matched days; LENIENT: each fitted
    label takes the planted regime holding most of its days (many-to-one, ties to the lower regime); IDENTITY: the labels already are regimes."""
    pred = np.asarray(pred).astype(int)
    reg = np.asarray(reg).astype(int)
    if mode == "IDENTITY":
        return pred.copy()
    labels = sorted(set(pred.tolist()))
    C = np.zeros((len(labels), len(REGIMES)))
    for i, lab in enumerate(labels):
        for j, r in enumerate(REGIMES):
            C[i, j] = np.sum((pred == lab) & (reg == r))
    out = np.full(pred.shape, -1, dtype=int)
    if mode == "STRICT":
        rows, cols = linear_sum_assignment(-C)
        mp = {labels[i]: REGIMES[j] for i, j in zip(rows, cols)}
    elif mode == "LENIENT":
        mp = {labels[i]: REGIMES[int(np.argmax(C[i]))] for i in range(len(labels))}
    else:
        raise ValueError(mode)
    for lab, r in mp.items():
        out[pred == lab] = r
    return out


def macro_f1(mapped, reg) -> float:
    mapped = np.asarray(mapped).astype(int)
    reg = np.asarray(reg).astype(int)
    f1s = []
    for r in REGIMES:
        tt = int(np.sum(reg == r))
        if tt == 0:
            continue
        tp = int(np.sum((mapped == r) & (reg == r)))
        pp = int(np.sum(mapped == r))
        prec = tp / pp if pp else 0.0
        rec = tp / tt
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec > 0 else 0.0)
    return float(np.mean(f1s))


def transition_stats(pred, reg, present, tol: int) -> dict:
    """Transitions between consecutive present rows. predicted = the raw fitted label changes; planted = the regime changes. A predicted transition is true when
    a planted one lies within +-tol rows. precision is NaN when nothing is predicted."""
    pred = np.asarray(pred)
    reg = np.asarray(reg)
    present = np.asarray(present, dtype=bool)
    T = len(reg)
    pl, pr = [], []
    for t in range(1, T):
        if not (present[t] and present[t - 1]):
            continue
        if reg[t] != reg[t - 1]:
            pl.append(t)
        if pred[t] != pred[t - 1]:
            pr.append(t)
    true_pred = sum(1 for t in pr if any(abs(t - s) <= tol for s in pl))
    hit_planted = sum(1 for s in pl if any(abs(t - s) <= tol for t in pr))
    n_present = int(present.sum())
    return dict(n_planted=len(pl), n_pred=len(pr), precision=(true_pred / len(pr) if pr else float("nan")),
                recall=(hit_planted / len(pl) if pl else float("nan")), false_per_100=(len(pr) - true_pred) / n_present * 100.0)


# ---------------------------------------------------------------- opa's transition definition (Part 3a; since 2026-11-30 17:30 IST written to behave exactly as
# opa's `eval/metrics.py` `predicted_transitions` / `transition_scores` (sha256 b905419...), checked on every pack record by `f5_opa_check.py`; that file itself is
# private and is not in this repository)
OPA_HOLD, OPA_TOL = 3, 3


def opa_transitions(labels, present, hold: int = OPA_HOLD) -> list:
    """Row indices of counted transitions on the sequence of observed days: a change of label from the previous observed day counts when the new label is a real
    label (>= 0) and holds for `hold` consecutive observed days (that day included)."""
    lab = np.asarray(labels)
    days = np.where(np.asarray(present, dtype=bool))[0]
    seq = lab[days]
    out = []
    for i in range(1, len(seq)):
        if seq[i] != seq[i - 1] and seq[i] >= 0:
            run = seq[i:i + hold]
            if len(run) == hold and np.all(run == seq[i]):
                out.append(int(days[i]))
    return out


def opa_transition_scores(pred, reg, present, tol: int = OPA_TOL, hold: int = OPA_HOLD) -> dict:
    """Planted transitions = the same rule on the planted labels. One-to-one matching within `tol` days minimising the total timing error (Hungarian).
    precision is 0 when nothing is predicted (as opa's code); false transitions per 100 observed days."""
    tp, tr = opa_transitions(pred, present, hold), opa_transitions(reg, present, hold)
    matched = 0
    if tp and tr:
        big = 10 ** 6
        cost = np.array([[abs(a - b) if abs(a - b) <= tol else big for b in tp] for a in tr], dtype=np.int64)
        rows, cols = linear_sum_assignment(cost)
        matched = int(sum(1 for r, c in zip(rows, cols) if cost[r, c] < big))
    n_obs = int(np.asarray(present, dtype=bool).sum())
    return dict(n_pred=len(tp), n_planted=len(tr), matched=matched, precision=(matched / len(tp) if tp else 0.0),
                recall=(matched / len(tr) if tr else 0.0), false_per_100=100.0 * (len(tp) - matched) / n_obs)


# ---------------------------------------------------------------- the methods
def naive_labels(X, present, method: str):
    """k-means or GMM (diag or full) on the present rows, no temporal model. method like KM3, GD4, GF3. Absent rows get -1."""
    from sklearn.cluster import KMeans
    from sklearn.mixture import GaussianMixture
    kind, K = method[:2], int(method[2:])
    Xp = X[present]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if kind == "KM":
            lab = KMeans(n_clusters=K, n_init=10, random_state=RS).fit_predict(Xp)
        else:
            lab = GaussianMixture(n_components=K, covariance_type="diag" if kind == "GD" else "full", n_init=10, max_iter=200, random_state=RS).fit(Xp).predict(Xp)
    out = np.full(len(X), -1, dtype=int)
    out[present] = lab
    return out


def oracle_labels(X, present, reg, method: str):
    """5-fold cross-validated QDA or LDA with the planted labels (truth access: an information ceiling, not a method)."""
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    Xp, yp = X[present], np.asarray(reg)[present].astype(int)
    est = QuadraticDiscriminantAnalysis(solver="eigen", shrinkage="auto", reg_param=QDA_REG) if method == "QDA" else LinearDiscriminantAnalysis()   # Part 2e amendment
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lab = cross_val_predict(est, Xp, yp, cv=StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RS))
    out = np.full(len(X), -1, dtype=int)
    out[present] = lab
    return out


def score_method(pred_full, reg, present) -> dict:
    """All declared metrics for one method on one user (pred_full: one label per row; absent rows are dropped here)."""
    present = np.asarray(present, dtype=bool)
    p, r = np.asarray(pred_full)[present], np.asarray(reg)[present]
    out = dict(n_labels=int(len(set(p.tolist()))))
    for mode in ("STRICT", "LENIENT"):
        out["f1_" + mode.lower()] = macro_f1(map_labels(p, r, mode), r)
    for tag, tol in (("main", TOL_MAIN), ("exact", TOL_EXACT)):
        ts = transition_stats(np.asarray(pred_full), np.asarray(reg), present, tol)
        out["tp_" + tag], out["tr_" + tag], out["tf_" + tag] = ts["precision"], ts["recall"], ts["false_per_100"]
        out["n_pred_trans"], out["n_planted_trans"] = ts["n_pred"], ts["n_planted"]
    out.update(_opa_fields(pred_full, reg, present))
    return out


def _opa_fields(pred_full, reg, present) -> dict:
    o = opa_transition_scores(np.asarray(pred_full), np.asarray(reg), present)
    return dict(op_p=o["precision"], op_r=o["recall"], op_f=o["false_per_100"], op_n_pred=o["n_pred"], op_n_planted=o["n_planted"])


def score_oracle(pred_full, reg, present) -> dict:
    """The oracle's labels already are regimes: IDENTITY mapping for both variants."""
    present = np.asarray(present, dtype=bool)
    p, r = np.asarray(pred_full)[present], np.asarray(reg)[present]
    out = dict(n_labels=int(len(set(p.tolist()))), f1_strict=macro_f1(p, r), f1_lenient=macro_f1(p, r))
    for tag, tol in (("main", TOL_MAIN), ("exact", TOL_EXACT)):
        ts = transition_stats(np.asarray(pred_full), np.asarray(reg), present, tol)
        out["tp_" + tag], out["tr_" + tag], out["tf_" + tag] = ts["precision"], ts["recall"], ts["false_per_100"]
        out["n_pred_trans"], out["n_planted_trans"] = ts["n_pred"], ts["n_planted"]
    out.update(_opa_fields(pred_full, reg, present))
    return out


# ---------------------------------------------------------------- aggregation and readings
def boot_mean_ci(diffs, n_boot: int = N_BOOT, seed: int = BOOT_SEED):
    d = np.asarray(diffs, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    means = d[idx].mean(axis=1)
    return float(d.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def reading_diff(mean: float, lo: float, hi: float, costs: str, none: str) -> str:
    """R-K and R-D: `costs` word if mean >= 0.05 and the lower bound > 0; `none` word if |mean| < 0.02; else INCONCLUSIVE."""
    mean, lo = round(mean, ROUND), round(lo, ROUND)                              # the declared thresholds are exact: a difference of 0.05 up to float noise is 0.05
    if mean >= K_COST_MEAN and lo > 0:
        return costs
    if abs(mean) < K_COST_ABS:
        return none
    return "INCONCLUSIVE"


def reading_model(h_median: float, best_naive_median: float) -> str:
    """R-M by medians: ADDS VALUE if >= 0.02 above the best naive, BEHIND if >= 0.02 below, otherwise NO ADVANTAGE."""
    d = round(h_median - best_naive_median, ROUND)
    if d >= M_VALUE:
        return "HSSM ADDS VALUE"
    if d <= -M_VALUE:
        return "BEHIND NAIVE"
    return "NO ADVANTAGE"


def reading_ceiling(ceiling: float, h3_median: float) -> str:
    gap = round(ceiling - h3_median, ROUND)
    if gap >= C_GAP:
        return "MODEL-QUALITY GAP"
    if gap < C_AT:
        return "AT THE CEILING"
    return "PARTIAL GAP"


def reading_opa(easy_mean: float, hard_mean: float) -> str:
    near = round(abs(easy_mean - OPA_EASY), ROUND) <= OPA_WITHIN and round(abs(hard_mean - OPA_HARD), ROUND) <= OPA_WITHIN
    return "COMPARABLE" if near else "NOT COMPARABLE (definitions differ)"


def _med(x):
    x = np.asarray([v for v in x if v == v], dtype=float)
    return float(np.median(x)) if len(x) else float("nan")


def _mean(x):
    x = np.asarray([v for v in x if v == v], dtype=float)
    return float(np.mean(x)) if len(x) else float("nan")


# ---------------------------------------------------------------- the run
def stored_states(recs: list, uid: str, arm: str, k: int):
    for r in recs:
        j = r["job"]
        if r.get("ok") and j["user"] == uid and j["mode"] == "FULL" and j.get("arm", "N") == arm:
            return np.asarray(r["per_k"][str(k)]["states"]).astype(int)
    raise KeyError((uid, arm, k))


def run(root: str, fits: str) -> dict:
    recs = [json.loads(line) for line in open(fits)]
    users = {}
    for uid in P.USERS:
        u = P.load_user(root, uid)
        present = ~np.asarray(u["day_missing"], dtype=bool)
        reg = np.asarray(u["regimes"]).astype(int)
        X = np.asarray(u["X"], dtype=float)
        row = {}
        for name, (arm, k) in dict(H4=("N", 4), H3=("N", 3), H3Q=("Q", 3), H3R=("R", 3)).items():
            row[name] = score_method(stored_states(recs, uid, arm, k), reg, present)
        for name in NAIVE:
            row[name] = score_method(naive_labels(X, present, name), reg, present)
        for name in ORACLES:
            row[name] = score_oracle(oracle_labels(X, present, reg, name), reg, present)
        users[uid] = row
    return dict(users=users, tiers={t: [uid for uid in P.USERS if uid.startswith(t)] for t in ("easy", "hard")})


def report(res: dict) -> str:
    U, T = res["users"], res["tiers"]
    L = ["WP11 F5 checkpoint (Part 2e): forced K = 3, naive baselines, truth-access reference. 20 development users; DIAGNOSIS ONLY, no acceptance result.",
         "Definitions are mine (the judge's are not available); STRICT = one-to-one mapping of fitted states to planted regimes, LENIENT = many-to-one. Absent days dropped.", ""]
    summary = {}
    for tier in ("easy", "hard"):
        uids = T[tier]
        L.append(f"=== tier {tier} ({len(uids)} users; frozen bar {BARS[tier]} for context only) ===")
        L.append("method | n_labels(med) | F1 strict med/mean | F1 lenient med/mean | trans precision(+-2) med | trans recall(+-2) med | false/100d (+-2) med | false/100d exact med")
        for m in METHODS:
            f1s = [U[u][m]["f1_strict"] for u in uids]
            f1l = [U[u][m]["f1_lenient"] for u in uids]
            L.append(f"{m:4s} | {_med([U[u][m]['n_labels'] for u in uids]):.0f} | {_med(f1s):.3f} / {_mean(f1s):.3f} | {_med(f1l):.3f} / {_mean(f1l):.3f} | "
                     f"{_med([U[u][m]['tp_main'] for u in uids]):.2f} | {_med([U[u][m]['tr_main'] for u in uids]):.2f} | {_med([U[u][m]['tf_main'] for u in uids]):.1f} | {_med([U[u][m]['tf_exact'] for u in uids]):.1f}")
        s = {}
        for mode in ("strict", "lenient"):
            d = [U[u]["H3"]["f1_" + mode] - U[u]["H4"]["f1_" + mode] for u in uids]
            mean, lo, hi = boot_mean_ci(d)
            s["RK_" + mode] = (mean, lo, hi, reading_diff(mean, lo, hi, "K CHOICE COSTS F1", "NO MEASURABLE COST"), sum(1 for x in d if x > 0), sum(1 for x in d if x < 0))
        d = [U[u]["H3Q"]["f1_strict"] - U[u]["H3"]["f1_strict"] for u in uids]
        mean, lo, hi = boot_mean_ci(d)
        s["RD"] = (mean, lo, hi, reading_diff(mean, lo, hi, "REDUNDANCY EXPLAINS THE GAP", "NO"), sum(1 for x in d if x > 0), sum(1 for x in d if x < 0))
        med = lambda m: _med([U[u][m]["f1_strict"] for u in uids])  # noqa: E731
        best3 = max(NAIVE[:3], key=med)
        best4 = max(NAIVE[3:], key=med)
        s["RM3"] = (best3, med("H3"), med(best3), reading_model(med("H3"), med(best3)))
        s["RM4"] = (best4, med("H4"), med(best4), reading_model(med("H4"), med(best4)))
        ceil_m = max(ORACLES, key=med)
        s["RC"] = (ceil_m, med(ceil_m), med("H3"), reading_ceiling(med(ceil_m), med("H3")))
        summary[tier] = s
        L.append("")
        L.append(f"R-K strict : H3 minus H4 mean {s['RK_strict'][0]:+.3f} (95% bootstrap {s['RK_strict'][1]:+.3f} to {s['RK_strict'][2]:+.3f}; H3 better in {s['RK_strict'][4]}, worse in {s['RK_strict'][5]}) -> {s['RK_strict'][3]}")
        L.append(f"R-K lenient: H3 minus H4 mean {s['RK_lenient'][0]:+.3f} (95% bootstrap {s['RK_lenient'][1]:+.3f} to {s['RK_lenient'][2]:+.3f}; H3 better in {s['RK_lenient'][4]}, worse in {s['RK_lenient'][5]}) -> {s['RK_lenient'][3]}")
        L.append(f"R-M at K=3 : H3 median {s['RM3'][1]:.3f} against best naive {s['RM3'][0]} {s['RM3'][2]:.3f} -> {s['RM3'][3]}")
        L.append(f"R-M at K=4 : H4 median {s['RM4'][1]:.3f} against best naive {s['RM4'][0]} {s['RM4'][2]:.3f} -> {s['RM4'][3]}")
        L.append(f"R-C        : ceiling {s['RC'][0]} median {s['RC'][1]:.3f}, H3 median {s['RC'][2]:.3f}, gap {s['RC'][1] - s['RC'][2]:+.3f} -> {s['RC'][3]}")
        L.append(f"R-D        : H3Q minus H3 mean {s['RD'][0]:+.3f} (95% bootstrap {s['RD'][1]:+.3f} to {s['RD'][2]:+.3f}; better in {s['RD'][4]}, worse in {s['RD'][5]}) -> {s['RD'][3]}")
        L.append("")
    L.append("=== transitions as opa's eval/metrics.py (hold >= 3 observed days, one-to-one within 3 days; identical on every pack record, f5_opa_check.txt) ===")
    L.append("tier | method | precision med | recall med | false per 100 observed days med | predicted med | planted med")
    for tier in ("easy", "hard"):
        for m in METHODS:
            if "op_p" not in U[T[tier][0]][m]:
                continue
            g = lambda k: _med([U[u][m][k] for u in T[tier]])  # noqa: E731
            L.append(f"{tier} | {m:4s} | {g('op_p'):.2f} | {g('op_r'):.2f} | {g('op_f'):.1f} | {g('op_n_pred'):.0f} | {g('op_n_planted'):.0f}")
    L.append("")
    easy_h4 = {mode: _mean([U[u]["H4"]["f1_" + mode] for u in T["easy"]]) for mode in ("strict", "lenient")}
    hard_h4 = {mode: _mean([U[u]["H4"]["f1_" + mode] for u in T["hard"]]) for mode in ("strict", "lenient")}
    ro = {mode: reading_opa(easy_h4[mode], hard_h4[mode]) for mode in ("strict", "lenient")}
    verdict = "COMPARABLE" if any(v == "COMPARABLE" for v in ro.values()) else "NOT COMPARABLE (definitions differ)"
    L.append("=== R-O: is my metric comparable with opa's? (REPORTED by opa on 26 users, a different set: macro-F1 easy 0.914, hard 0.477) ===")
    L.append(f"my mean H4 macro-F1: strict easy {easy_h4['strict']:.3f} hard {hard_h4['strict']:.3f} -> {ro['strict']}; lenient easy {easy_h4['lenient']:.3f} hard {hard_h4['lenient']:.3f} -> {ro['lenient']}; reading: {verdict}")
    L.append("opa's transition precision 0.23 to 0.56 and false transitions 3.4 to 5.4 per 100 days (REPORTED) are for orientation only; mine are in the table above.")
    return "\n".join(L) + "\n"


def main(argv):
    if len(argv) != 5:
        print(__doc__)
        return 2
    root, fits, out_json, out_txt = argv[1:5]
    res = run(root, fits)
    json.dump(res, open(out_json, "w"), indent=1)
    open(out_txt, "w").write(report(res))
    print(open(out_txt).read())
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
