"""WP11 F5 Part 3c: non-BIC K rules for the B1 fits. usage:
   python f5_krule.py own P3A_FITS.jsonl OUT.txt          (choose the rule on my own generator)
   python f5_krule.py pack PACK_ROOT PACK_FITS.jsonl RULE OUT.txt   (the one pack check of the chosen rule: H1 or S<s0>)"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

RANGE = (2, 3, 4, 5, 6)
S_GRID = (1.0, 1.25, 1.5, 2.0, 2.5, 3.0)
NOT_HURT = 1


def usable(rec) -> bool:
    return bool(rec.get("ok")) and not rec.get("collapsed", False) and int(rec.get("n_converged", 1)) > 0


def k_bic(per_k) -> int | None:
    c = {int(k): v["bic"] for k, v in per_k.items() if int(k) in RANGE and usable(v) and math.isfinite(v["bic"])}
    return min(c, key=lambda k: (c[k], k)) if c else None


def k_heldout(per_k) -> int | None:
    """H1: the highest mean held-out one-step log density; ties to the smaller K."""
    c = {int(k): v["heldout"] for k, v in per_k.items() if int(k) in RANGE and usable(v) and v.get("heldout_finite")}
    return max(c, key=lambda k: (c[k], -k)) if c else None


def k_separation(per_k, s0: float) -> int:
    """S(s0): the largest K whose fit has a smallest pairwise separation of at least s0; 2 if none."""
    ok = [int(k) for k, v in per_k.items() if int(k) in RANGE and usable(v) and v.get("min_sep", 0.0) >= s0]
    return max(ok) if ok else 2


def rules():
    out = {"BIC": k_bic, "H1": k_heldout}
    for s in S_GRID:
        out[f"S{s}"] = (lambda pk, s=s: k_separation(pk, s))
    return out


def choose(counts: dict, cells: list) -> tuple:
    """counts[rule][cell] = number correct. Admissible: every cell >= BIC - 1. Winner: most correct; ties to H1, then the larger s0; BIC kept if no admissible rule beats it."""
    base = counts["BIC"]
    total = {r: sum(counts[r][c] for c in cells) for r in counts}
    adm = [r for r in counts if r != "BIC" and all(counts[r][c] >= base[c] - NOT_HURT for c in cells)]
    if not adm:
        return "BIC", total, adm
    best = max(total[r] for r in adm)
    top = [r for r in adm if total[r] == best]
    if best <= total["BIC"]:
        return "BIC", total, adm
    if "H1" in top:
        return "H1", total, adm
    return max(top, key=lambda r: float(r[1:])), total, adm


def own(fits, out):
    recs = [json.loads(line) for line in open(fits)]
    cells = {}
    for r in recs:
        j = r["job"]
        if r.get("ok") and j.get("tf") == "B1":
            cells.setdefault(f"{j['planted_k']}{j['arm']}", []).append(r)
    names = sorted(cells)
    R = rules()
    counts = {n: {c: sum(1 for r in cells[c] if R[n](r["per_k"]) == r["job"]["planted_k"]) for c in names} for n in R}
    win, total, adm = choose(counts, names)
    L = ["WP11 F5 Part 3c: K rules on the B1 fits of my own generator (development users 12001..12018; 18 per cell). Correct = selected K equals the planted K.", "",
         "rule | " + " | ".join(names) + " | total | admissible"]
    for n in R:
        L.append(f"{n} | " + " | ".join(str(counts[n][c]) for c in names) + f" | {total[n]} | {'yes' if n in adm else ('(reference)' if n == 'BIC' else 'no')}")
    L += ["", f"WINNER (declared procedure): {win}"]
    open(out, "w").write("\n".join(L) + "\n")
    print(open(out).read())
    return win


if __name__ == "__main__":
    if sys.argv[1] == "own":
        own(sys.argv[2], sys.argv[3])


def wilson(k: int, n: int, z: float = 1.96) -> tuple:
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def pack(root, fits, rule, out, arm="B1"):
    import f5_forced_k as F
    import f5_pack as P
    recs = [json.loads(line) for line in open(fits)]
    R = rules()
    assert rule in R and (rule != "BIC" or arm != "B1"), rule
    L = [f"WP11 F5: the one pack check of K rule {rule} on the {arm} fits (FULL). 20 development users; not an acceptance result.",
         "Metric: macro-F1 one-to-one; macro-F1 and transitions computed as opa's eval/metrics.py (identical on every pack record, f5_opa_check.txt).", ""]
    for tier in ("easy", "hard"):
        uids = [u for u in P.USERS if u.startswith(tier)]
        ks, f1, tp, tr, tf = [], [], [], [], []
        for uid in uids:
            u = P.load_user(root, uid)
            present = ~np.asarray(u["day_missing"], dtype=bool)
            reg = np.asarray(u["regimes"]).astype(int)
            pk = next(r for r in recs if r.get("ok") and r["job"]["user"] == uid and r["job"]["mode"] == "FULL" and r["job"].get("arm", "N") == arm)["per_k"]
            k = R[rule](pk)
            sc = F.score_method(np.asarray(pk[str(k)]["states"]), reg, present)
            ks.append(k)
            f1.append(sc["f1_strict"])
            tp.append(sc["op_p"])
            tr.append(sc["op_r"])
            tf.append(sc["op_f"])
        n3 = ks.count(3)
        lo, hi = wilson(n3, len(ks))
        L.append(f"{tier}: selected K " + ", ".join(f"{k}: {ks.count(k)}" for k in RANGE if ks.count(k)) + f"; planted K = 3 in {n3} of {len(ks)} (Wilson 95% {max(lo, 0.0):.2f} to {min(hi, 1.0):.2f})")
        m, blo, bhi = F.boot_mean_ci(f1)
        L.append(f"   macro-F1 at the selected K: mean {m:.3f} (95% bootstrap {blo:.3f} to {bhi:.3f}), median {np.median(f1):.3f}, min {min(f1):.3f}; transitions precision {F._med(tp):.2f} recall {F._med(tr):.2f} false/100d {F._med(tf):.1f}")
        L.append("   per user K / F1: " + "; ".join(f"{u[-3:]} {k}/{f:.2f}" for u, k, f in zip(uids, ks, f1)))
        f3 = []
        for uid in uids:
            u = P.load_user(root, uid)
            present = ~np.asarray(u["day_missing"], dtype=bool)
            reg = np.asarray(u["regimes"]).astype(int)
            pk = next(r for r in recs if r.get("ok") and r["job"]["user"] == uid and r["job"]["mode"] == "FULL" and r["job"].get("arm", "N") == arm)["per_k"]
            f3.append(F.score_method(np.asarray(pk["3"]["states"]), reg, present)["f1_strict"])
        m3, l3, h3 = F.boot_mean_ci(f3)
        L.append(f"   macro-F1 with K = 3 (planted): mean {m3:.3f} (95% bootstrap {l3:.3f} to {h3:.3f}), median {np.median(f3):.3f}")
    open(out, "w").write("\n".join(L) + "\n")
    print(open(out).read())


if __name__ == "__main__" and sys.argv[1] == "pack":
    pack(*sys.argv[2:7])
