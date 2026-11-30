"""WP11 F5 Part 3d: evaluate a hard-quality candidate against B1 on my own generator (declared measures, stop rule). usage:
   python f5_hq_eval.py B1_FITS.jsonl CAND_FITS.jsonl TF OUT.txt        TF in B1TF, B1RS, B1PI"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import f5_forced_k as F  # noqa: E402
import f5_krule as KR  # noqa: E402

RAISE, NOT_HURT_K, NOT_HURT_F1 = 0.02, 1, 0.02
STRATUM = {u: s for s, us in {"hard": range(12001, 12007), "medium": range(12007, 12013), "easy": range(12013, 12019)}.items() for u in us}


def f1_at(rec, k):
    lab = np.asarray(rec["labels_train"])
    r = rec["per_k"].get(str(k))
    if not r or "states" not in r:
        return None
    F.REGIMES = tuple(range(rec["job"]["planted_k"]))
    v = F.macro_f1(F.map_labels(np.asarray(r["states"]), lab, "STRICT"), lab)
    F.REGIMES = (0, 1, 2)
    return v


def load(path, tf):
    out = {}
    for line in open(path):
        r = json.loads(line)
        j = r["job"]
        if r.get("ok") and j.get("tf") == tf:
            out[(j["planted_k"], j["arm"], j["user"])] = r
    return out


def evaluate(b1, cand):
    keys = sorted(set(b1) & set(cand))
    rows = []
    for k in keys:
        kb, kc = KR.k_bic(b1[k]["per_k"]), KR.k_bic(cand[k]["per_k"])
        rows.append(dict(cell=f"{k[0]}{k[1]}", user=k[2], stratum=STRATUM[k[2]], planted=k[0], kb=kb, kc=kc, fb=f1_at(b1[k], kb), fc=f1_at(cand[k], kc)))
    return rows


def readings(rows):
    hard = [r for r in rows if r["stratum"] == "hard"]
    d = [r["fc"] - r["fb"] for r in hard]
    mean, lo, hi = F.boot_mean_ci(d)
    raises = round(mean, 12) >= RAISE and lo > 0
    cells = sorted({r["cell"] for r in rows})
    kacc = {c: (sum(r["kb"] == r["planted"] for r in rows if r["cell"] == c), sum(r["kc"] == r["planted"] for r in rows if r["cell"] == c)) for c in cells}
    k_ok = all(cc >= bb - NOT_HURT_K for bb, cc in kacc.values())
    strata = {s: (float(np.mean([r["fb"] for r in rows if r["stratum"] == s])), float(np.mean([r["fc"] for r in rows if r["stratum"] == s]))) for s in ("hard", "medium", "easy")}
    f1_ok = all(round(strata[s][1] - strata[s][0], 12) >= -NOT_HURT_F1 for s in ("medium", "easy"))
    return dict(n_hard=len(hard), mean=mean, lo=lo, hi=hi, better=sum(x > 0 for x in d), worse=sum(x < 0 for x in d), raises=raises, kacc=kacc, k_ok=k_ok, strata=strata,
                f1_ok=f1_ok, qualifies=raises and k_ok and f1_ok)


def main(argv):
    b1p, cp, tf, out = argv[1:5]
    rows = evaluate(load(b1p, "B1"), load(cp, tf))
    R = readings(rows)
    L = [f"WP11 F5 Part 3d: candidate {tf} against B1 on my own generator (development users 12001..12018; macro-F1 at the selected K on the training rows).", "",
         f"users compared: {len(rows)} (hard {R['n_hard']})",
         f"hard macro-F1 at the selected K, mean paired difference {tf} - B1: {R['mean']:+.3f} (95% bootstrap {R['lo']:+.3f} to {R['hi']:+.3f}); better {R['better']}, worse {R['worse']}"
         f" -> {'RAISES' if R['raises'] else 'does NOT raise'} hard quality (declared: >= +0.02 with lower bound > 0)",
         "mean macro-F1 at the selected K by stratum (B1 / candidate): " + "; ".join(f"{s} {b:.3f} / {c:.3f}" for s, (b, c) in R["strata"].items()),
         "K correct per cell (B1 / candidate): " + "; ".join(f"{c} {b}/{k}" for c, (b, k) in R["kacc"].items()),
         f"does not hurt: K accuracy {'yes' if R['k_ok'] else 'NO'}; medium and easy F1 {'yes' if R['f1_ok'] else 'NO'}",
         f"QUALIFIES (raises and does not hurt): {'YES' if R['qualifies'] else 'NO'}"]
    open(out, "w").write("\n".join(L) + "\n")
    print(open(out).read())


if __name__ == "__main__":
    main(sys.argv)
