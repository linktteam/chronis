"""WP11 F5: check my scorer against opa's acceptance metrics (`eval/metrics.py`, private repo; NOT in this public repo). The file is passed by path at run time.
usage: python f5_opa_check.py OPA_METRICS.py PACK_ROOT PACK_FITS.jsonl OUT.txt
For each pack user and method: macro-F1 (opa `match_labels` + `class_scores` on observed days) against mine; transitions with opa `predicted_transitions` (m = 3) and
`transition_scores` (tau = 3, n_days = observed days) against mine (Part 3a). Planted transitions are scored two ways because the judge's caller is not in the file:
(a) opa's `predicted_transitions` applied to the planted labels, (b) every change of the planted label between consecutive observed days."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import f5_forced_k as F  # noqa: E402
import f5_krule as KR  # noqa: E402
import f5_p3a as A  # noqa: E402
import f5_pack as P  # noqa: E402

M, TAU = 3, 3
SHA = "b905419195332e48e42924a0bf88dd40bcb5792500b87d618a8764e8f6990e8b"


def load_opa(path):
    h = hashlib.sha256(open(path, "rb").read()).hexdigest()
    if h != SHA:
        raise SystemExit(f"opa metrics file sha256 {h} is not the one the owner named ({SHA})")
    spec = importlib.util.spec_from_file_location("opa_metrics", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["opa_metrics"] = mod                                   # dataclasses need the module registered
    spec.loader.exec_module(mod)
    return mod


def methods(recs, uid):
    out = {}
    for arm, tag in (("N", "H"), ("B1", "B1")):
        pk = A.full_rec(recs, uid, arm)["per_k"]
        out[f"{tag} K=3"] = np.asarray(pk["3"]["states"]).astype(int)
        out[f"{tag} BIC 2..4" if arm == "N" else f"{tag} BIC 2..6"] = np.asarray(pk[str(KR.k_bic({k: v for k, v in pk.items() if int(k) <= (4 if arm == "N" else 6)}))]["states"]).astype(int)
    pk = A.full_rec(recs, uid, "B1")["per_k"]
    out["B1 S1.25"] = np.asarray(pk[str(KR.k_separation(pk, 1.25))]["states"]).astype(int)
    return out


def main(argv):
    opa = load_opa(argv[1])
    root, fits, out = argv[2:5]
    recs = [json.loads(line) for line in open(fits)]
    rows = {}
    for uid in P.USERS:
        u = P.load_user(root, uid)
        present = ~np.asarray(u["day_missing"], dtype=bool)
        reg = np.asarray(u["regimes"]).astype(np.int64)
        days = np.where(present)[0] + 1
        for name, st in methods(recs, uid).items():
            st = st.astype(np.int64)
            mt = opa.match_labels(reg, st, present)
            of1 = opa.class_scores(reg, mt.mapped, present).macro_f1
            mine = F.score_method(st, reg, present)
            pr = opa.predicted_transitions(days, st[present], M)
            pl_a = opa.predicted_transitions(days, reg[present], M)
            obs = reg[present]
            pl_b = [int(days[i]) for i in range(1, len(obs)) if obs[i] != obs[i - 1]]
            ta = opa.transition_scores(pl_a, pr, TAU, int(present.sum()))
            tb = opa.transition_scores(pl_b, pr, TAU, int(present.sum()))
            rows.setdefault(name, []).append(dict(uid=uid, f1_opa=of1, f1_mine=mine["f1_strict"], p_a=ta.precision, r_a=ta.recall, fp_a=ta.false_positives_per_100_days,
                                                  p_b=tb.precision, r_b=tb.recall, fp_b=tb.false_positives_per_100_days, p_mine=mine["op_p"], r_mine=mine["op_r"], fp_mine=mine["op_f"],
                                                  n_pr=len(pr), n_pl_a=len(pl_a), n_pl_b=len(pl_b)))
    L = ["WP11 F5: my scorer against opa's eval/metrics.py (sha256 b905419...; private, not committed). 20 development users. Medians per tier unless said.", ""]
    for name, rs in rows.items():
        d = max(abs(r["f1_opa"] - r["f1_mine"]) for r in rs)
        dt = max(max(abs(r["p_a"] - r["p_mine"]), abs(r["r_a"] - r["r_mine"]), abs(r["fp_a"] - r["fp_mine"])) for r in rs)
        L.append(f"{name}: largest |opa - mine| over 20 users: macro-F1 {d:.2e}; transitions (planted by opa's rule) {dt:.2e}")
        for tier in ("easy", "hard"):
            t = [r for r in rs if r["uid"].startswith(tier)]
            g = lambda k: float(np.nanmedian([r[k] for r in t]))  # noqa: E731
            mf = float(np.mean([r["f1_opa"] for r in t]))
            L.append(f"   {tier}: macro-F1 opa mean {mf:.3f} | transitions opa (planted by opa rule) P {g('p_a'):.2f} R {g('r_a'):.2f} FP/100d {g('fp_a'):.1f}"
                     f" | opa (planted raw) P {g('p_b'):.2f} R {g('r_b'):.2f} FP/100d {g('fp_b'):.1f} | mine P {g('p_mine'):.2f} R {g('r_mine'):.2f} FP/100d {g('fp_mine'):.1f}")
    open(out, "w").write("\n".join(L) + "\n")
    print(open(out).read())


if __name__ == "__main__":
    main(sys.argv)
