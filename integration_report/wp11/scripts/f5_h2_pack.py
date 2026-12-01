"""WP11 F5 H2: the one pack check (criteria Part 3f) on the 20 development users of the golden pack. DIAGNOSIS ONLY: no number here is an acceptance result.
usage:
   python -I f5_h2_pack.py run PACK_ROOT OUT.jsonl --jobs FULL:H2,SPLIT:H2,SPLIT:C1,SPLIT:B1 [--workers 2]
   python -I f5_h2_pack.py report PACK_ROOT OUT.jsonl OLD_FITS.jsonl VARIANT RULE REPORT.txt
FULL = all 150 rows (opa's data); SPLIT = rows 0..119 fitted, rows 120..149 held out. Engine settings of fit.json (10 initialisations, 200 iterations, base seed 0 + 1000 K, the pack's
timestamps); DW1 on the rows as in the earlier pack arms (`f5_pack.apply_arm`), estimated on the fitted rows only for SPLIT. C1 FULL and N SPLIT are the earlier records
(`f5_pack_fits.jsonl`, arms B1TF FULL and N SPLIT), read, not refitted."""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import logging
import math
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "integration_report" / "wp10b" / "scripts"))
sys.path.insert(0, str(HERE))

K_RANGE = (2, 3, 4, 5, 6)
N_INIT, N_ITER, BASE_SEED, DMAX, N_TRAIN = 10, 200, 0, 45, 120
LOG20 = math.log(20.0)


def fit_h2_pack(Y: np.ndarray, t_fit: int, day_missing: np.ndarray, ts, K: int, d_center: float, alpha: float) -> dict:
    """As `f5_h2_study.fit_h2_k` with the pack's engine settings; held-out increments only when rows remain after `t_fit`."""
    import dual_lib as D
    import f5_h2 as H
    from scipy.special import logsumexp
    from backbone.hssm.fitting import fit_with_random_restarts
    from backbone.hssm.gating import count_present_sessions
    t0 = time.time()
    rec = dict(k=int(K), ok=False, d_center=float(d_center))
    Ytr = Y[:t_fit]
    try:
        model, log = fit_with_random_restarts(Ytr, n_regimes=K, n_features=Y.shape[1], n_init=N_INIT, n_iter=N_ITER, max_duration=H.DMAX_H2, base_seed=BASE_SEED + K * 1000,
                                              verbose=False, timestamps=None if ts is None else ts[:t_fit], model_cls=H.h2_class(d_center, alpha))
    except Exception as exc:
        rec.update(error=f"{type(exc).__name__}: {exc}"[:160], n_converged=0, seconds=round(time.time() - t0, 2))
        return rec
    n_obs = count_present_sessions(Ytr) if count_present_sessions(Ytr) > 0 else Ytr.shape[0]
    bic, ll, npar = float(model.bic(n_observations=n_obs)), float(model.log_likelihood_), int(model.n_params())
    present = ~np.isnan(Ytr).all(axis=1)
    post, _, _ = model._forward_backward(Ytr)
    g = np.clip(post[present], 1e-300, 1.0)
    ent = float(-(post[present] * np.log(g)).sum())
    held, n_days, finite = float("nan"), 0, False
    if t_fit < len(Y):
        with np.errstate(invalid="ignore", divide="ignore"):
            a = model._forward(Y)[3]
            lse = logsumexp(a.reshape(len(Y), -1), axis=1)
        held, n_days, finite = D.test_mean(np.diff(np.concatenate([[0.0], lse])), t_fit, day_missing)
    dwell = (np.exp(model._duration_logpmf()) * np.arange(1, model.Dmax + 1)).sum(axis=1)
    rec.update(ok=True, bic=bic, ll=ll, n_params=npar, n_obs=int(n_obs), icl=bic + 2.0 * ent, entropy=ent, n_converged=int(sum(1 for r in log if r["converged"])),
               heldout=held, n_test_days=int(n_days), heldout_finite=bool(finite), states=[int(x) for x in post.argmax(axis=1)],
               phase=[int(x) for x in model.phase_states(Ytr)], daily=[int(x) for x in model.filtered_states(Ytr)], dwell_mean=[float(x) for x in dwell],
               A=np.asarray(model.A).round(6).tolist(), seconds=round(time.time() - t0, 2))
    return rec


def fit_job(job: dict) -> dict:
    logging.disable(logging.CRITICAL)
    t0 = time.time()
    rec = dict(job=job, ok=False)
    try:
        with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            warnings.simplefilter("ignore")
            import f5_b1 as B
            import f5_h2 as H
            import f5_hq as HQ
            import f5_pack as P
            from f5_dw import diff_whiten
            u = P.load_user(job["root"], job["user"])
            X, ts, dm = u["X"], u["ts"], u["day_missing"]
            full = job["mode"] == "FULL"
            t_fit = len(X) if full else N_TRAIN
            Y, W = diff_whiten(X, fit_rows=None if full else np.arange(len(X)) < N_TRAIN)
            tau = B.persistence_tau(Y[:t_fit])
            per_k = {}
            for K in K_RANGE:
                dwell = B.mean_dwell(tau, K, DMAX) if tau is not None else None
                if job["method"] in ("H2", "H2S"):
                    per_k[str(K)] = fit_h2_pack(Y, t_fit, dm, ts, K, dwell if dwell is not None else H.D_DEFAULT, H.ALPHA_SPARSE if job["method"] == "H2S" else 1.0)
                elif dwell is None:
                    per_k[str(K)] = P.fit_pack_k(Y[:t_fit], Y, t_fit, dm, ts[:t_fit], K, heldout=not full)
                    per_k[str(K)].update(b1_applied=False)
                else:
                    cls = HQ.full_cov_class(dwell, "TF") if job["method"] == "C1" else B.fixed_dwell_class(dwell)
                    with B.model_class(cls):
                        per_k[str(K)] = P.fit_pack_k(Y[:t_fit], Y, t_fit, dm, ts[:t_fit], K, heldout=not full)
                    per_k[str(K)].update(b1_applied=True, b1_dwell=dwell)
        rec.update(ok=True, per_k=per_k, tau=tau, logdet_W=float(np.linalg.slogdet(W)[1]))
    except Exception as exc:
        rec.update(error=f"{type(exc).__name__}: {exc}"[:200])
    rec["seconds"] = round(time.time() - t0, 2)
    return rec


def job_key(job: dict) -> str:
    return json.dumps({k: v for k, v in job.items() if k != "root"}, sort_keys=True)


def load(path) -> list:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()] if os.path.exists(path) else []


def run_jobs(jobs: list, out: str, workers: int) -> None:
    import multiprocessing as mp
    done = {job_key(r["job"]) for r in load(out)}
    todo = [j for j in jobs if job_key(j) not in done]
    print(f"{len(jobs)} jobs, {len(jobs) - len(todo)} done, {len(todo)} to run", flush=True)
    t0 = time.time()
    with open(out, "a") as fh, mp.Pool(min(workers, max(1, len(todo)))) as pool:
        for i, rec in enumerate(pool.imap_unordered(fit_job, todo), 1):
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
            j = rec["job"]
            print(i, "/", len(todo), j["mode"], j["method"], j["user"], "ok" if rec["ok"] else rec.get("error"), rec["seconds"], "s", f"{time.time() - t0:.0f}s", flush=True)


# ---------------------------------------------------------------- scoring
def delays(mapped, reg, present) -> list:
    """For each planted change (between present rows): days from the change until the layer first shows the new regime inside the planted segment; None = never shown."""
    idx = np.flatnonzero(np.asarray(present, bool))
    r, m = np.asarray(reg)[idx], np.asarray(mapped)[idx]
    out = []
    starts = np.flatnonzero(np.diff(r)) + 1
    ends = np.r_[starts[1:], len(r)]
    for s, e in zip(starts, ends):
        hit = np.flatnonzero(m[s:e] == r[s])
        out.append(int(idx[s + hit[0]] - idx[s]) if len(hit) else None)
    return out


def score_layers(fit: dict, reg, present) -> dict:
    """Phase layer: opa's macro-F1 and transitions (`f5_forced_k.score_method`); daily layer under the phase layer's one-to-one mapping: per-day accuracy and macro-F1;
    detection delays of both layers."""
    import f5_forced_k as F
    present = np.asarray(present, bool)
    reg = np.asarray(reg, int)
    ph = np.asarray(fit.get("phase", fit["states"]), int)
    sc = F.score_method(ph, reg, present)
    p, r = ph[present], reg[present]
    labs = sorted(set(p.tolist()))
    from scipy.optimize import linear_sum_assignment
    C = np.array([[np.sum((p == a) & (r == g)) for g in F.REGIMES] for a in labs], float)
    rows, cols = linear_sum_assignment(-C)
    mp = {labs[i]: F.REGIMES[j] for i, j in zip(rows, cols)}
    def mapped(x):
        out = np.full(len(x), -1, int)
        for a, g in mp.items():
            out[np.asarray(x) == a] = g
        return out
    out = dict(f1=sc["f1_strict"], op_p=sc["op_p"], op_r=sc["op_r"], op_f=sc["op_f"], delay_phase=delays(mapped(ph), reg, present))
    if "daily" in fit:
        dm = mapped(fit["daily"])
        out.update(daily_acc=float(np.mean(dm[present] == reg[present])), daily_f1=F.macro_f1(dm[present], reg[present]), delay_daily=delays(dm, reg, present))
    return out


def planted_kl(X, reg, present) -> float:
    """Information measure (a) on the pack (diagnosis only): smallest KL between planted regimes from planted-label means and the pooled within-regime covariance (z units)."""
    Xp, rp = np.asarray(X)[present], np.asarray(reg)[present]
    ok = ~np.isnan(Xp).any(axis=1)
    Xp, rp = Xp[ok], rp[ok]
    mus = {g: Xp[rp == g].mean(axis=0) for g in sorted(set(rp.tolist()))}
    R = np.vstack([Xp[rp == g] - mus[g] for g in mus])
    S = R.T @ R / (len(R) - len(mus))
    Si = np.linalg.inv(S)
    ks = list(mus)
    return min(0.5 * float((mus[a] - mus[b]) @ Si @ (mus[a] - mus[b])) for i, a in enumerate(ks) for b in ks[i + 1:])


def _dsum(ds):
    shown = [d for d in ds if d is not None]
    return (float(np.median(shown)) if shown else float("nan")), (1 - len(shown) / len(ds)) if ds else float("nan"), len(ds)


def report(root: str, recs: list, old: list, variant: str, rule: str) -> str:
    import f5_forced_k as F
    import f5_h2_eval as E
    import f5_pack as P
    def find(rs, mode, method):
        return {r["job"]["user"]: r for r in rs if r.get("ok") and r["job"]["mode"] == mode and r["job"].get("method", r["job"].get("arm", "N")) == method}
    c1_full = find(old, "FULL", "B1TF")
    n_split = find(old, "SPLIT", "N")
    full = find(recs, "FULL", variant)
    split = {m: find(recs, "SPLIT", m) for m in ("H2", "H2S", "C1", "B1")}
    split["N"] = n_split
    L = [f"WP11 F5 H2: the one pack check (criteria Part 3f), variant {variant}, K rule {rule}; C1 (FULL, BIC) from the earlier records for reference. 20 development users; DIAGNOSIS ONLY, not an acceptance result.",
         "Phase layer: macro-F1 one-to-one and transitions as opa's eval/metrics.py; daily layer: the filtered (past-only) states under the phase layer's mapping.", ""]
    for tier in ("easy", "hard"):
        uids = [u for u in P.USERS if u.startswith(tier)]
        for name, src, rl in ((f"{variant} {rule}", full, rule), ("C1 BIC", c1_full, "BIC")):
            ks, sc, sc3 = [], [], []
            for uid in uids:
                u = P.load_user(root, uid)
                present, reg = ~np.asarray(u["day_missing"], bool), np.asarray(u["regimes"], int)
                if uid not in src:
                    continue
                pk = src[uid]["per_k"]
                k = rule_k(pk, rl)
                ks.append(k)
                if k is None:                                     # no K fitted (production: no candidate); counted as not K = 3, not scored
                    continue
                sc.append(score_layers(pk[str(k)], reg, present))
                sc3.append(score_layers(pk["3"], reg, present))
            if not ks:
                L.append(f"{tier} {name}: no records")
                continue
            n3 = ks.count(3)
            lo, hi = E.wilson(n3, len(ks))
            for tag, s in (("selected K", sc), ("K = 3", sc3)):
                f1 = [x["f1"] for x in s]
                m, blo, bhi = F.boot_mean_ci(f1)
                dp = _dsum([d for x in s for d in x["delay_phase"]])
                line = (f"{tier} {name} at the {tag}: macro-F1 mean {m:.3f} (95% {blo:.3f} to {bhi:.3f}), median {np.median(f1):.3f}; transitions P {F._med([x['op_p'] for x in s]):.2f} "
                        f"R {F._med([x['op_r'] for x in s]):.2f} false/100d {F._med([x['op_f'] for x in s]):.1f}; phase-layer delay median {dp[0]:.1f} d, never shown {dp[1]:.2f} of {dp[2]} changes")
                if "daily_acc" in s[0]:
                    dd = _dsum([d for x in s for d in x["delay_daily"]])
                    line += (f"; DAILY layer per-day accuracy mean {np.mean([x['daily_acc'] for x in s]):.3f}, macro-F1 mean {np.mean([x['daily_f1'] for x in s]):.3f}, "
                             f"delay median {dd[0]:.1f} d, never shown {dd[1]:.2f}")
                L.append(line)
            L.append(f"{tier} {name}: selected K " + ", ".join(f"{k}: {ks.count(k)}" for k in K_RANGE if ks.count(k)) + f"; K = 3 in {n3} of {len(ks)} (Wilson {lo:.2f} to {hi:.2f})")
        L.append("")
    L.append("Information measure (a), pack (diagnosis only; planted-label means and pooled within-regime covariance, z units): smallest KL nats/day and delay log(20)/KL, median (min..max):")
    for tier in ("easy", "hard"):
        kl = []
        for uid in [u for u in P.USERS if u.startswith(tier)]:
            u = P.load_user(root, uid)
            kl.append(planted_kl(u["X"], u["regimes"], ~np.asarray(u["day_missing"], bool)))
        if not kl:
            continue
        L.append(f"  {tier}: KL {np.median(kl):.2f} ({min(kl):.2f}..{max(kl):.2f}), delay {LOG20 / np.median(kl):.2f} d (worst user {LOG20 / min(kl):.2f} d)")
    L.append("")
    L.append("Information measure (b), pack SPLIT (rows 1..120 fitted, 121..150 held out): mean one-step predictive log density per held-out day, z units (DW1 models + log|det W|), "
             "mean per tier at the method's selected K | at K = 3:")
    vals = {}
    for m, rl in (("N", "BIC"), ("B1", "BIC"), ("C1", "BIC"), ("H2", "K1"), ("H2S", "K1")):
        for tier in ("easy", "hard"):
            a, b = [], []
            for uid, r in split[m].items():
                if not uid.startswith(tier):
                    continue
                add = float(r.get("logdet_W", 0.0))
                ks = rule_k(r["per_k"], rl)
                fs, f3 = r["per_k"].get(str(ks), {}), r["per_k"].get("3", {})
                a.append(fs["heldout"] + add if fs.get("heldout_finite") else float("nan"))
                b.append(f3["heldout"] + add if f3.get("heldout_finite") else float("nan"))
                vals[(m, uid)] = b[-1]
            if a:
                L.append(f"  {m:<4} {tier}: {np.nanmean(a):.3f} | {np.nanmean(b):.3f}  (n {len(a)})")
    for ref in ("C1", "B1", "N"):
        d = [vals[("H2", u)] - vals[(ref, u)] for u in P.USERS if ("H2", u) in vals and (ref, u) in vals and np.isfinite(vals[("H2", u)]) and np.isfinite(vals[(ref, u)])]
        if d:
            m, lo, hi = F.boot_mean_ci(d)
            L.append(f"  H2 minus {ref} at K = 3, all 20: mean {m:+.3f} (95% {lo:+.3f} to {hi:+.3f}), n {len(d)}")
    if rule == "K3":
        L.append("(K3 on FULL: the K is chosen by the SPLIT held-out density of the same variant, then the FULL fit at that K is scored.)")
    return "\n".join(L) + "\n"


def rule_k(per_k: dict, rule: str):
    import f5_h2_eval as E
    if rule == "BIC":
        return E.select_k(per_k, "K1")
    if rule == "K3" and "_split" in per_k:
        return E.select_k(per_k["_split"], "K3")
    return E.select_k(per_k, rule)


def main(argv) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "report"))
    ap.add_argument("root")
    ap.add_argument("out")
    ap.add_argument("rest", nargs="*")
    ap.add_argument("--jobs", default="FULL:H2,SPLIT:H2,SPLIT:C1,SPLIT:B1")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args(argv)
    import f5_pack as P
    if a.cmd == "run":
        jobs = [dict(user=u, mode=mj.split(":")[0], method=mj.split(":")[1], root=a.root) for mj in a.jobs.split(",") for u in P.USERS]
        run_jobs(jobs, a.out, a.workers)
        return 0
    old_path, variant, rule, rep = a.rest
    recs, old = load(a.out), load(old_path)
    if rule == "K3":                                          # FULL fits take the K chosen on the SPLIT fits of the same variant
        sp = {r["job"]["user"]: r for r in recs if r.get("ok") and r["job"]["mode"] == "SPLIT" and r["job"]["method"] == variant}
        for r in recs:
            if r.get("ok") and r["job"]["mode"] == "FULL" and r["job"]["method"] == variant and r["job"]["user"] in sp:
                r["per_k"]["_split"] = sp[r["job"]["user"]]["per_k"]
    txt = report(a.root, recs, old, variant, rule)
    Path(rep).write_text(txt)
    print(txt)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
