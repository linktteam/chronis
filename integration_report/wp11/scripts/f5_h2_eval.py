"""WP11 F5 H2 evaluation on my own generator (criteria Part 3f): K-rule candidates, the success rule, the short-stretch rates, information measures (a) and (b).
Pure functions over the records of `f5_h2_study.py`; the planted labels only score."""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import linear_sum_assignment

CELLS = ("i", "ii2", "ii3", "ii4", "iii", "iv")
PLANTED_K = {"i": 3, "ii2": 2, "ii3": 3, "ii4": 4, "iii": 3, "iv": 3}
NONINF_CELLS = ("ii2", "ii3", "ii4", "iii")
STRATA = ("hard", "medium", "easy")
RULES = ("K1", "K2", "K3")                       # BIC, ICL, held-out; ties to the simpler (this order)
T_TRAIN = 120
MIN_GAIN = 0.02
EASY_F1_TOL, EASY_K_TOL, NONINF_K_TOL = 0.02, 1, 1
FALSE_PHASE_MAX, DAILY_DET_MIN = 0.20, 0.50
LOG20 = math.log(20.0)


# ---------------------------------------------------------------- scoring
def map_strict(pred, reg, regimes, mask=None) -> tuple:
    """One-to-one assignment of fitted labels to planted regimes maximising matched days (on `mask` days); (mapped labels for all days, -1 = none; the mapping)."""
    pred, reg = np.asarray(pred, int), np.asarray(reg, int)
    m = np.ones(len(pred), bool) if mask is None else np.asarray(mask, bool)
    labs = sorted(set(pred[m].tolist()))
    C = np.array([[np.sum((pred[m] == a) & (reg[m] == r)) for r in regimes] for a in labs], float).reshape(len(labs), len(regimes))
    rows, cols = linear_sum_assignment(-C)
    mp = {labs[i]: regimes[j] for i, j in zip(rows, cols)}
    out = np.full(len(pred), -1, int)
    for a, r in mp.items():
        out[pred == a] = r
    return out, mp


def apply_map(pred, mp) -> np.ndarray:
    pred = np.asarray(pred, int)
    out = np.full(len(pred), -1, int)
    for a, r in mp.items():
        out[pred == a] = r
    return out


def macro_f1(mapped, reg, regimes, mask=None) -> float:
    mapped, reg = np.asarray(mapped, int), np.asarray(reg, int)
    m = np.ones(len(reg), bool) if mask is None else np.asarray(mask, bool)
    f1s = []
    for r in regimes:
        tt = int(np.sum((reg == r) & m))
        if tt == 0:
            continue
        tp = int(np.sum((mapped == r) & (reg == r) & m))
        pp = int(np.sum((mapped == r) & m))
        p, rc = (tp / pp if pp else 0.0), tp / tt
        f1s.append(2 * p * rc / (p + rc) if p + rc > 0 else 0.0)
    return float(np.mean(f1s))


def runs(x) -> list:
    """[(start, end, value)] of the constant runs of x."""
    x = np.asarray(x)
    b = np.r_[0, np.flatnonzero(np.diff(x)) + 1, len(x)]
    return [(int(b[i]), int(b[i + 1]), int(x[b[i]])) for i in range(len(b) - 1)]


def stretch_rates(phase_mapped, daily_mapped, stretches, t_max: int = T_TRAIN) -> dict:
    """False phase: a decoded phase with the stretch's regime covering at least half of the stretch. Daily detection: the daily layer shows the stretch's regime on at
    least half of its days. Only stretches wholly inside the fitted rows."""
    n = fp = det = 0
    for s, L, r, _host in stretches:
        if s + L > t_max:
            continue
        n += 1
        half = L / 2.0
        if phase_mapped is not None and any(v == r and min(e, s + L) - max(a, s) >= half for a, e, v in runs(phase_mapped)):
            fp += 1
        if daily_mapped is not None and np.sum(np.asarray(daily_mapped)[s:s + L] == r) >= half:
            det += 1
    return dict(n=n, false_phase=fp, daily_detect=det)


def boot_mean_ci(diffs, n_boot: int = 10000, seed: int = 12001) -> tuple:
    d = np.asarray(diffs, float)
    if len(d) == 0:
        return float("nan"), float("nan"), float("nan")
    idx = np.random.default_rng(seed).integers(0, len(d), size=(n_boot, len(d)))
    m = d[idx].mean(axis=1)
    return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def wilson(k: int, n: int, z: float = 1.96) -> tuple:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


# ---------------------------------------------------------------- K selection
def select_k(per_k: dict, rule: str):
    """K1 = min BIC, K2 = min ICL, K3 = max held-out mean (finite only); fits that are not ok are skipped (production: BIC = inf)."""
    ok = {int(k): v for k, v in per_k.items() if v.get("ok")}
    if rule in ("BIC", "K1"):
        c = {k: v["bic"] for k, v in ok.items()}
        return min(c, key=lambda k: (c[k], k)) if c else None
    if rule == "K2":
        c = {k: v["icl"] for k, v in ok.items()}
        return min(c, key=lambda k: (c[k], k)) if c else None
    if rule == "K3":
        c = {k: v["heldout"] for k, v in ok.items() if v.get("heldout_finite")}
        return max(c, key=lambda k: (c[k], -k)) if c else None
    raise ValueError(rule)


def user_row(rec: dict, rule: str, layer: str = "phase") -> dict:
    """K selected, K correct, macro-F1 of the phase layer (C1/N/B1: posterior argmax states) at the selected K; for H2 also the daily layer under the phase mapping."""
    job = rec["job"]
    Kp = PLANTED_K[job["cell"]]
    regimes = list(range(Kp))
    lab = np.asarray(rec["labels_train"], int)
    present = np.asarray(rec["present_train"], bool)
    K = select_k(rec["per_k"], rule)
    row = dict(user=job["user"], stratum=job["stratum"], cell=job["cell"], k=K, correct=K == Kp, f1=None, f1_daily=None, rates=None)
    if K is None:
        row["f1"] = 0.0
        return row
    fit = rec["per_k"][str(K)]
    ph = fit.get("phase", fit.get("states"))
    mapped, mp = map_strict(ph, lab, regimes, present)
    row["f1"] = macro_f1(mapped, lab, regimes, present)
    daily_m = None
    if "daily" in fit:
        daily_m = apply_map(fit["daily"], mp)
        row["f1_daily"] = macro_f1(daily_m, lab, regimes, present)
    if rec.get("stretches"):
        row["rates"] = stretch_rates(mapped, daily_m, rec["stretches"])
    return row


# ---------------------------------------------------------------- the evaluation
def index(recs: list) -> dict:
    out = {}
    for r in recs:
        if r.get("ok"):
            j = r["job"]
            out[(j["method"], j["cell"], int(j["user"]))] = r
    return out


def cell_rows(idx: dict, method: str, rule: str) -> dict:
    return {c: [user_row(r, rule) for (m, cc, _u), r in sorted(idx.items()) if m == method and cc == c] for c in CELLS}


def n_correct(rows, stratum=None) -> int:
    return int(sum(1 for r in rows if r["correct"] and (stratum is None or r["stratum"] == stratum)))


def choose_rule(rows_by_rule: dict, ref: dict) -> tuple:
    """Part 3f: most correct K over all cells, among the candidates that lose no more than 1 correct K in any cell against C1 with BIC; ties to the simpler."""
    elig = {}
    for rule, rows in rows_by_rule.items():
        loss = max(n_correct(ref[c]) - n_correct(rows[c]) for c in CELLS if ref[c])
        elig[rule] = dict(total=sum(n_correct(rows[c]) for c in CELLS), max_loss=int(loss), eligible=loss <= NONINF_K_TOL)
    cands = [r for r in RULES if r in elig and elig[r]["eligible"]]
    if not cands:
        return None, elig
    best = max(elig[r]["total"] for r in cands)
    return next(r for r in RULES if r in cands and elig[r]["total"] == best), elig


def success(rows: dict, ref: dict) -> dict:
    """The four conditions of Part 3f for one variant with its K rule against C1 with BIC."""
    hard_h = [r for c in CELLS for r in rows[c] if r["stratum"] == "hard"]
    hard_c = {(r["cell"], r["user"]): r for c in CELLS for r in ref[c] if r["stratum"] == "hard"}
    diffs = [r["f1"] - hard_c[(r["cell"], r["user"])]["f1"] for r in hard_h if (r["cell"], r["user"]) in hard_c]
    mean, lo, hi = boot_mean_ci(diffs)
    kc_h, kc_c = sum(r["correct"] for r in hard_h), sum(r["correct"] for r in hard_c.values())
    c1 = dict(k_correct=int(kc_h), k_correct_c1=int(kc_c), mean_diff=mean, lo=lo, hi=hi, n=len(diffs),
              ok=bool(kc_h >= kc_c and mean >= MIN_GAIN and lo > 0))
    c2 = {c: dict(k=n_correct(rows[c]), k_c1=n_correct(ref[c])) for c in NONINF_CELLS}
    c2_ok = all(v["k_c1"] - v["k"] <= NONINF_K_TOL for v in c2.values())
    c3 = {}
    for c in CELLS:
        e_h = [r for r in rows[c] if r["stratum"] == "easy"]
        e_c = [r for r in ref[c] if r["stratum"] == "easy"]
        f_h, f_c = float(np.mean([r["f1"] for r in e_h])), float(np.mean([r["f1"] for r in e_c]))
        c3[c] = dict(f1=f_h, f1_c1=f_c, k=n_correct(e_h), k_c1=n_correct(e_c), ok=bool(f_h >= f_c - EASY_F1_TOL and n_correct(e_h) >= n_correct(e_c) - EASY_K_TOL))
    c3_ok = all(v["ok"] for v in c3.values())
    st = [r["rates"] for r in rows["iv"] if r["rates"]]
    n = sum(s["n"] for s in st)
    fp, det = sum(s["false_phase"] for s in st), sum(s["daily_detect"] for s in st)
    c4 = dict(n=n, false_phase=fp, daily_detect=det, fp_rate=fp / n if n else float("nan"), det_rate=det / n if n else float("nan"),
              fp_wilson=wilson(fp, n), det_wilson=wilson(det, n))
    c4["ok"] = bool(n > 0 and c4["fp_rate"] <= FALSE_PHASE_MAX and c4["det_rate"] >= DAILY_DET_MIN)
    return dict(c1=c1, c2=dict(cells=c2, ok=c2_ok), c3=dict(cells=c3, ok=c3_ok), c4=c4, all_ok=bool(c1["ok"] and c2_ok and c3_ok and c4["ok"]))


def true_kl(cell: str, user: int, stratum: str) -> dict:
    """Information measure (a): the smallest KL (nats per day) between two planted regimes from the generator's true per-day marginal parameters (regime means and the
    within-regime sd per feature, independent noise; method-free), and the implied delay log(20) / KL in days."""
    import f5_h2_study as S
    d = S.make_data(cell, user, stratum)
    lab = d["labels"]
    sd = np.asarray(d["within_sd"], float)
    K = PLANTED_K[cell]
    mus = [d["means_t"][lab == k].mean(axis=0) for k in range(K) if np.any(lab == k)]
    kls = [0.5 * float((((a - b) / sd) ** 2).sum()) for i, a in enumerate(mus) for b in mus[i + 1:]]
    kl = min(kls)
    return dict(kl_min=kl, delay=LOG20 / kl if kl > 0 else float("inf"))


def info_b(idx: dict) -> dict:
    """Information measure (b): held-out one-step predictive log density per day of the last 30 days, z units (DW1 models + log|det W|), at the method's own selected K
    and at the planted K."""
    out = {}
    for c in ("ii3", "iii"):
        for meth, rule in (("N", "BIC"), ("B1", "BIC"), ("C1", "BIC"), ("H2", "K1"), ("H2S", "K1")):
            vals = []
            for (m, cc, u), r in sorted(idx.items()):
                if m != meth or cc != c:
                    continue
                add = float(r.get("logdet_W", 0.0))
                ks = select_k(r["per_k"], rule)
                sel = r["per_k"].get(str(ks), {})
                pk = r["per_k"].get(str(PLANTED_K[c]), {})
                vals.append(dict(user=u, stratum=r["job"]["stratum"], sel=sel.get("heldout", float("nan")) + add if sel.get("heldout_finite") else float("nan"),
                                 planted=pk.get("heldout", float("nan")) + add if pk.get("heldout_finite") else float("nan")))
            out[(c, meth)] = vals
    return out


def evaluate(recs: list, with_kl: bool = True) -> dict:
    idx = index(recs)
    ref = cell_rows(idx, "C1", "BIC")
    res = dict(n_records=len(recs), n_ok=len(idx), ref=ref, variants={})
    for var in ("H2", "H2S"):
        if not any(m == var for (m, _c, _u) in idx):
            continue
        rows_by_rule = {rule: cell_rows(idx, var, rule) for rule in RULES}
        rule, elig = choose_rule(rows_by_rule, ref)
        used = rule if rule is not None else max(RULES, key=lambda r: (elig[r]["total"], -RULES.index(r)))
        res["variants"][var] = dict(rule=rule, rule_used=used, eligibility=elig, rows=rows_by_rule, success=success(rows_by_rule[used], ref),
                                    success_by_rule={r: success(rows_by_rule[r], ref) for r in RULES})
    passing = [v for v in ("H2", "H2S") if v in res["variants"] and res["variants"][v]["rule"] is not None and res["variants"][v]["success"]["all_ok"]]
    if passing:
        res["chosen"] = max(passing, key=lambda v: (res["variants"][v]["success"]["c1"]["mean_diff"], v == "H2"))
    else:
        res["chosen"] = None
    res["c1_rates"] = stretch_summary(ref["iv"])
    res["info_b"] = info_b(idx)
    if with_kl:
        res["kl"] = {c: [dict(user=u, stratum=s, **true_kl(c, u, s)) for s, us in (("hard", range(12001, 12007)), ("medium", range(12007, 12013)), ("easy", range(12013, 12019)))
                         for u in us] for c in CELLS}
    res["dwell"] = dwell_summary(idx)
    return res


def stretch_summary(rows) -> dict:
    st = [r["rates"] for r in rows if r["rates"]]
    n = sum(s["n"] for s in st)
    return dict(n=n, false_phase=sum(s["false_phase"] for s in st))


def dwell_summary(idx: dict) -> dict:
    """At the planted K: the fitted mean phase lengths (sorted) of H2 per cell (median over users), and for cell i the share of transition mass on the planted cycle."""
    out = {}
    for c in CELLS:
        Kp = PLANTED_K[c]
        dw, cyc = [], []
        for (m, cc, u), r in sorted(idx.items()):
            if m != "H2" or cc != c or not r["per_k"].get(str(Kp), {}).get("ok"):
                continue
            f = r["per_k"][str(Kp)]
            dw.append(sorted(f["dwell_mean"], reverse=True))
            if c == "i":
                lab = np.asarray(r["labels_train"], int)
                _, mp = map_strict(f["phase"], lab, list(range(Kp)), np.asarray(r["present_train"], bool))
                A = np.asarray(f["A"])
                inv = {v: k for k, v in mp.items()}
                if len(inv) == Kp:
                    cyc.append(float(np.mean([A[inv[k], inv[(k + 1) % Kp]] for k in range(Kp)])))
        out[c] = dict(dwell_median=np.median(np.asarray(dw), axis=0).tolist() if dw else None, cycle_mass_median=float(np.median(cyc)) if cyc else None, n_cycle=len(cyc))
    return out


# ---------------------------------------------------------------- report
def _f(x, nd=3):
    return "nan" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{nd}f}"


def report(res: dict) -> str:
    L = ["WP11 F5 H2 validation on my own generator (criteria Part 3f). Development users 12001..12018 per cell (hard 12001-6, medium 12007-12, easy 12013-18); "
         "150 days, the first 120 fitted, the last 30 held out. Phase layer of C1 = its posterior argmax states.", f"records {res['n_records']}, ok {res['n_ok']}", ""]
    ref = res["ref"]
    L.append("K correct per cell (all 18 / hard / easy) and mean macro-F1 of the phase layer at the selected K by stratum (hard / medium / easy)")
    def line(name, rows):
        parts = []
        for c in CELLS:
            rr = rows[c]
            if not rr:
                parts.append(f"{c}: -")
                continue
            f = [np.mean([r["f1"] for r in rr if r["stratum"] == s]) for s in STRATA]
            parts.append(f"{c}: K {n_correct(rr)}/{len(rr)} ({n_correct(rr, 'hard')}/{n_correct(rr, 'easy')}) F1 {_f(f[0])}/{_f(f[1])}/{_f(f[2])}")
        return f"  {name:<10} " + " | ".join(parts)
    L.append(line("C1 BIC", ref))
    for var, v in res["variants"].items():
        for rule in RULES:
            L.append(line(f"{var} {rule}", v["rows"][rule]))
    L.append("")
    for var, v in res["variants"].items():
        L.append(f"{var}: K-rule eligibility (total correct K over the 6 cells; largest loss in a cell against C1 BIC): " +
                 "; ".join(f"{r} total {e['total']} max loss {e['max_loss']} {'eligible' if e['eligible'] else 'NOT eligible'}" for r, e in v["eligibility"].items()) +
                 f"  -> winner {v['rule'] or 'NONE (no eligible candidate; the rule with the most correct K is reported, and the variant cannot pass)'}"
                 + (f" (reported with {v['rule_used']})" if v["rule"] is None else ""))
        s = v["success"]
        c1 = s["c1"]
        L.append(f"  (1) hard, all six cells: K correct {c1['k_correct']} vs C1 {c1['k_correct_c1']}; macro-F1 H2 minus C1 mean {c1['mean_diff']:+.3f} (95% {c1['lo']:+.3f} to {c1['hi']:+.3f}), "
                 f"n {c1['n']} -> {'PASS' if c1['ok'] else 'FAIL'}")
        L.append("  (2) non-inferiority K correct (variant vs C1): " + ", ".join(f"{c} {x['k']} vs {x['k_c1']}" for c, x in s["c2"]["cells"].items()) + f" -> {'PASS' if s['c2']['ok'] else 'FAIL'}")
        L.append("  (3) easy stratum (F1 variant vs C1; K correct): " + ", ".join(f"{c} {_f(x['f1'])} vs {_f(x['f1_c1'])}, {x['k']} vs {x['k_c1']}{'' if x['ok'] else ' FAIL'}" for c, x in s["c3"]["cells"].items())
                 + f" -> {'PASS' if s['c3']['ok'] else 'FAIL'}")
        c4 = s["c4"]
        L.append(f"  (4) cell iv: {c4['n']} inserted stretches in the fitted days; false-phase {c4['false_phase']} ({_f(c4['fp_rate'], 2)}, Wilson {_f(c4['fp_wilson'][0], 2)} to {_f(c4['fp_wilson'][1], 2)}; "
                 f"max {FALSE_PHASE_MAX}); daily detection {c4['daily_detect']} ({_f(c4['det_rate'], 2)}, Wilson {_f(c4['det_wilson'][0], 2)} to {_f(c4['det_wilson'][1], 2)}; min {DAILY_DET_MIN}) "
                 f"-> {'PASS' if c4['ok'] else 'FAIL'}")
        L.append(f"  ALL FOUR: {'PASS' if s['all_ok'] and v['rule'] else 'FAIL'}")
        for rule in RULES:
            sr = v["success_by_rule"][rule]
            L.append(f"    (for the record, with {rule}: (1) {sr['c1']['mean_diff']:+.3f} [{sr['c1']['lo']:+.3f}, {sr['c1']['hi']:+.3f}] K {sr['c1']['k_correct']} vs {sr['c1']['k_correct_c1']} "
                     f"{'ok' if sr['c1']['ok'] else 'no'}; (2) {'ok' if sr['c2']['ok'] else 'no'}; (3) {'ok' if sr['c3']['ok'] else 'no'}; (4) {'ok' if sr['c4']['ok'] else 'no'})")
        L.append("")
    cr = res["c1_rates"]
    L.append(f"C1 for reference in cell iv: phase made of a stretch in {cr['false_phase']} of {cr['n']} (C1 has no daily layer of its own).")
    L.append(f"DECISION: chosen variant {res['chosen'] or 'NONE -> no improvement: keep C1, hard closed as risk H1'}")
    L.append("")
    L.append("Fitted phase lengths at the planted K (H2, median over users of the sorted mean lengths of the fitted laws on 7..90 days):")
    for c, d in res["dwell"].items():
        L.append(f"  {c}: {[round(x, 1) for x in d['dwell_median']] if d['dwell_median'] else '-'}" + (f"; planted cycle: median share of transition mass on the cycle successor {_f(d['cycle_mass_median'], 2)} (n {d['n_cycle']})" if c == "i" else ""))
    if "kl" in res:
        L.append("")
        L.append("Information measure (a): smallest KL between planted regimes from the true parameters (nats per day; method-free) and delay log(20)/KL in days, median per stratum (hard / medium / easy):")
        for c, rows in res["kl"].items():
            parts = [f"{_f(float(np.median([r['kl_min'] for r in rows if r['stratum'] == s])), 2)} ({_f(float(np.median([r['delay'] for r in rows if r['stratum'] == s])), 2)} d)" for s in STRATA]
            L.append(f"  {c}: " + " / ".join(parts))
    L.append("")
    L.append("Information measure (b): held-out one-step predictive log density per day of days 121..150 (z units), mean per stratum hard / medium / easy, at the selected K | at the planted K:")
    for (c, meth), vals in res["info_b"].items():
        if not vals:
            continue
        a = [np.nanmean([v["sel"] for v in vals if v["stratum"] == s]) for s in STRATA]
        b = [np.nanmean([v["planted"] for v in vals if v["stratum"] == s]) for s in STRATA]
        L.append(f"  {c} {meth:<4}: " + " / ".join(_f(x) for x in a) + " | " + " / ".join(_f(x) for x in b))
    for c in ("ii3", "iii"):
        for ref_m in ("C1", "B1", "N"):
            h = {v["user"]: v for v in res["info_b"].get((c, "H2"), [])}
            o = {v["user"]: v for v in res["info_b"].get((c, ref_m), [])}
            d = [h[u]["planted"] - o[u]["planted"] for u in h if u in o and np.isfinite(h[u]["planted"]) and np.isfinite(o[u]["planted"])]
            if d:
                m, lo, hi = boot_mean_ci(d)
                L.append(f"  {c}: H2 minus {ref_m} at the planted K, mean {m:+.3f} (95% {lo:+.3f} to {hi:+.3f}), n {len(d)}")
    return "\n".join(L) + "\n"
