"""WP11 F5 Part 3a prototype readings P1 (pack) and P2/P3 (own generator). usage:
   python f5_p3a.py pack PACK_ROOT PACK_FITS.jsonl OUT.txt
   python f5_p3a.py own OWN_FITS.jsonl P3A_FITS.jsonl OUT.txt
Development data only; not an acceptance result."""
from __future__ import annotations

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import f5_forced_k as F  # noqa: E402
import f5_k_range as S  # noqa: E402
import f5_pack as P  # noqa: E402

RANGE = (2, 3, 4, 5, 6)
ARMS_PACK = ("N", "DW", "B1")
NOT_HURT = 1                                        # P2/P3: DW1 correct for at least the baseline count minus 1


def hurt_reading(n_base: int, n_new: int) -> str:
    """Part 3a P2/P3: HELPS if more users are correct, NOT HURT if at least the baseline count minus 1, otherwise HURTS."""
    if n_new > n_base:
        return "HELPS"
    return "NOT HURT" if n_new >= n_base - NOT_HURT else "HURTS"


def full_rec(recs, uid, arm):
    return next(r for r in recs if r.get("ok") and r["job"]["user"] == uid and r["job"]["mode"] == "FULL" and r["job"].get("arm", "N") == arm)


def pack(root, fits, out):
    recs = [json.loads(line) for line in open(fits)]
    L = ["WP11 F5 Part 3a/3b P1: the pack, baseline (N) against the label-free prototypes DW1 (DW) and B1 (DW1 input, dwell fixed from persistence). Development users; metric = as opa's eval/metrics.py (identical on every pack record, f5_opa_check.txt).", ""]
    rows = {}
    for uid in P.USERS:
        u = P.load_user(root, uid)
        present = ~np.asarray(u["day_missing"], dtype=bool)
        reg = np.asarray(u["regimes"]).astype(int)
        row = {}
        for arm in ARMS_PACK:
            pk = full_rec(recs, uid, arm)["per_k"]
            ksel = S.select_offline(pk, RANGE)
            k4 = S.select_offline(pk, (2, 3, 4))
            for tag, k in (("sel", ksel), ("sel234", k4), ("k3", 3)):
                sc = F.score_method(np.asarray(pk[str(k)]["states"]), reg, present)
                row[f"{arm}_{tag}"] = dict(k=k, f1=sc["f1_strict"], op_p=sc["op_p"], op_r=sc["op_r"], op_f=sc["op_f"],
                                           dwell=float(np.median(np.exp(np.asarray(pk[str(k)]["duration_mu"]) + np.asarray(pk[str(k)]["duration_sigma"]) ** 2 / 2))))
            row[f"{arm}_bic"] = {k: pk[k]["bic"] for k in pk if pk[k].get("ok")}
        rows[uid] = row
    for tier in ("easy", "hard"):
        uids = [x for x in P.USERS if x.startswith(tier)]
        L.append(f"=== {tier} ===")
        for arm in ARMS_PACK:
            ks = [rows[x][f"{arm}_sel"]["k"] for x in uids]
            k4 = [rows[x][f"{arm}_sel234"]["k"] for x in uids]
            L.append(f"{arm:2s}: selected K on 2..6: " + ", ".join(f"{k}: {ks.count(k)}" for k in RANGE if ks.count(k)) + "; on 2..4: " + ", ".join(f"{k}: {k4.count(k)}" for k in (2, 3, 4) if k4.count(k))
                     + f"; planted K = 3 selected (2..6) in {ks.count(3)} of {len(uids)} {F.boot_mean_ci([1.0 * (k == 3) for k in ks])[0]:.2f}")
            for tag, name in (("sel", "selected K (2..6)"), ("sel234", "selected K (2..4)"), ("k3", "K = 3 forced")):
                g = lambda key: F._med([rows[x][f"{arm}_{tag}"][key] for x in uids])  # noqa: E731
                m = F._mean([rows[x][f"{arm}_{tag}"]["f1"] for x in uids])
                L.append(f"    {name:18s}: macro-F1 median {g('f1'):.3f} mean {m:.3f} | transitions precision {g('op_p'):.2f} recall {g('op_r'):.2f} false/100d {g('op_f'):.1f} | fitted dwell median {g('dwell'):.1f} d")
        for arm in ARMS_PACK[1:]:
            L.append(f"per user ({arm}: K sel / F1 at its K / F1 at K=3 / fitted dwell at K=3): " + "; ".join(f"{x.split('/')[-1]} {rows[x][arm + '_sel']['k']}/{rows[x][arm + '_sel']['f1']:.2f}/{rows[x][arm + '_k3']['f1']:.2f}/{rows[x][arm + '_k3']['dwell']:.0f}" for x in uids))
        L.append("")
    open(out, "w").write("\n".join(L) + "\n")
    json.dump(rows, open(out.replace(".txt", ".json"), "w"), indent=1)
    print(open(out).read())


def own(old_fits, new_fits, out):
    recs = S.load_records(old_fits) + S.load_records(new_fits)
    cells = {}
    for r in recs:
        if not r.get("ok"):
            continue
        j = r["job"]
        if j["t_train"] != 120 or j["arm"] not in ("A", "B", "G", "S"):
            continue
        key = (j["planted_k"], j["arm"], j.get("tf") or "N")
        cells.setdefault(key, {})[j["user"]] = r
    L = ["WP11 F5 Part 3a P2/P3: own WP10A-style generator, development users 12001..12018, 120 training days. Selected K on 2..6 = planted K, baseline (N) against DW1.", ""]
    L.append("planted K | arm | prototype | N correct | prototype correct | N selected-K counts | prototype selected-K counts | reading (not hurt: prototype >= N - 1)")
    verdict = []
    for pk_, arm, tf in sorted({(k, a, t) for k, a, t in cells if t != "N"}):
        n, d = cells.get((pk_, arm, "N"), {}), cells.get((pk_, arm, tf), {})
        if not n or not d:
            L.append(f"{pk_} | {arm} | {tf} | missing (N {len(n)}, {tf} {len(d)})")
            continue
        common = sorted(set(n) & set(d))                                   # the same users on both sides (a cell still running is compared on its finished users)
        sn = [S.select_offline(n[u]["per_k"], RANGE) for u in common]
        sd = [S.select_offline(d[u]["per_k"], RANGE) for u in common]
        cn, cd = sum(1 for k in sn if k == pk_), sum(1 for k in sd if k == pk_)
        rd = hurt_reading(cn, cd)
        verdict.append((tf, rd))
        cnt = lambda s: ", ".join(f"{k}: {s.count(k)}" for k in RANGE if s.count(k))  # noqa: E731
        L.append(f"{pk_} | {arm} | {tf} | {cn} of {len(sn)} | {cd} of {len(sd)} | {cnt(sn)} | {cnt(sd)} | {rd}")
    L.append("")
    for tf in sorted({t for t, _ in verdict}):
        bad = sum(1 for t, r in verdict if t == tf and r == "HURTS")
        L.append(f"P2/P3 overall {tf}: " + ("does not hurt in any cell" if bad == 0 else f"HURTS in {bad} cell(s)"))
    open(out, "w").write("\n".join(L) + "\n")
    print(open(out).read())


if __name__ == "__main__":
    if sys.argv[1] == "pack":
        pack(*sys.argv[2:5])
    elif sys.argv[1] == "own":
        own(*sys.argv[2:5])
