"""WP11 F5 (b) population-prior study and the per-day information measure (criteria Part 3e). usage:
   python f5_pop.py run SETTING OUT.jsonl [--pack PACK_ROOT] [--workers 2]      SETTING in SHARED, HETERO (my generator) or PACK
   python f5_pop.py report OUT.jsonl REPORT.txt
Two phases per setting: (1) baseline (N) and B1 on every prefix (14, 21, 30, 60, 150 days) of every user; (2) B1 + prior (B1P) on every prefix, the prior pooled
leave-one-user-out from the other users' phase-1 B1 fits at 150 days. Label-free (planted labels only score). Resumable."""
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

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

PREFIXES = (14, 21, 30, 60, 150)
K_RANGE = (2, 3, 4, 5, 6)
N_INIT, N_ITER, DMAX, BASE_SEED = 10, 200, 45, 0
STRATUM_SEP = {"hard": (0.5, 0.8), "medium": (0.8, 1.3), "easy": (1.3, 2.0)}
OWN_USERS = {"hard": range(12001, 12007), "medium": range(12007, 12013), "easy": range(12013, 12019)}
LOG20 = math.log(20.0)


# ---------------------------------------------------------------- data
def own_stream(setting: str, user: int, stratum: str):
    from data.synthetic_identity import IdentitySpec, generate_identity_stream
    lo, hi = STRATUM_SEP[stratum]
    if setting == "SHARED":                     # every user of a stratum has the same regime shapes (one separation, no per-user loading, noise or offset)
        mid = float(np.sqrt(lo * hi))
        spec = IdentitySpec(n_regimes=3, sep_lo=mid, sep_hi=mid, sd_log_loading=0.0, sd_log_noise=0.0, offset_sd=0.0, ar=0.0)
    elif setting == "HETERO":                   # regime shapes differ between users (large per-user loadings, noise and off-axis offsets)
        spec = IdentitySpec(n_regimes=3, sep_lo=lo, sep_hi=hi, sd_log_loading=0.8, sd_log_noise=0.5, offset_sd=1.0, ar=0.0)
    else:
        raise ValueError(setting)
    return generate_identity_stream(int(user), n_days=150, spec=spec)


def users(setting: str, pack_root: str | None = None) -> list:
    if setting == "PACK":
        import f5_pack as P
        return [dict(user=u, stratum=u.split("/")[0]) for u in P.USERS]
    return [dict(user=u, stratum=s) for s, us in OWN_USERS.items() for u in us]


def prefix_data(setting: str, user, stratum: str, d: int, pack_root: str | None = None) -> dict:
    """The model input for days [0, d): per-feature z-scoring over the prefix's observed days (as the integration pipeline builds a window), labels, timestamps."""
    if setting == "PACK":
        import f5_pack as P
        u = P.load_user(pack_root, user)
        raw = np.asarray(u["X"], float)[:d]
        labels = np.asarray(u["regimes"]).astype(int)[:d]
        ts = np.asarray(u["ts"], float)[:d] if u.get("ts") is not None else None
        m, s = np.nanmean(raw, axis=0), np.nanstd(raw, axis=0)
        s = np.where(s > 0, s, 1.0)
        X = (raw - m) / s
    else:
        w = own_stream(setting, int(user), stratum).window(0, d)
        X, labels, ts = w["matrix"], np.asarray(w["labels"]).astype(int), None
    return dict(X=X, labels=labels, ts=ts)


# ---------------------------------------------------------------- fits
def fit_all_k(X, ts, cls_for_k=None) -> dict:
    """Production restart loop for every K (production order: BIC and log-likelihood read right after the fit); per K the parameters and the day states."""
    from backbone.hssm.fitting import fit_with_random_restarts
    from backbone.hssm.gating import count_present_sessions
    out = {}
    n_present = count_present_sessions(X)
    n_obs = n_present if n_present > 0 else X.shape[0]
    for K in K_RANGE:
        rec = dict(ok=False)
        try:
            model, log = fit_with_random_restarts(X, n_regimes=K, n_features=X.shape[1], n_init=N_INIT, n_iter=N_ITER, max_duration=DMAX, base_seed=BASE_SEED + K * 1000,
                                                  verbose=False, timestamps=ts, model_cls=cls_for_k(K) if cls_for_k else None)
        except Exception as exc:
            out[str(K)] = dict(ok=False, error=f"{type(exc).__name__}: {exc}"[:160])
            continue
        bic, ll = float(model.bic(n_observations=n_obs)), float(model.log_likelihood_)
        cr = model.collapse_report_
        grid = model._build_calendar_grid(X, ts) if ts is not None else X
        post, _, _ = model._forward_backward(grid)
        rec.update(ok=True, bic=bic, ll=ll, collapsed=bool(cr["collapsed"]), n_converged=int(sum(1 for r in log if r["converged"])),
                   states=[int(x) for x in np.argmax(post, axis=1)], mu=np.asarray(model.mu).tolist(), var=np.asarray(model.var).tolist())
        out[str(K)] = rec
    return out


def fit_job(job: dict) -> dict:
    logging.disable(logging.CRITICAL)
    t0 = time.time()
    rec = dict(job=job, ok=False)
    try:
        with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            warnings.simplefilter("ignore")
            dat = prefix_data(job["setting"], job["user"], job["stratum"], job["d"], job.get("pack_root"))
            X, ts = dat["X"], dat["ts"]
            extra = {}
            if job["method"] == "N":
                per_k = fit_all_k(X, ts)
            elif job["method"] == "B1":
                from backbone.hssm.variants import b1_mean_dwell, calendar_rows, dw1_transform, fixed_dwell_class, persistence_tau
                try:
                    Y, W = dw1_transform(X, ts)
                except ValueError as exc:                                         # too few consecutive pairs for DW1 (for example 14 days with 12 features)
                    rec.update(ok=True, available=False, reason=str(exc)[:160], seconds=round(time.time() - t0, 1))
                    return rec
                tau = persistence_tau(calendar_rows(Y, ts))
                per_k = fit_all_k(Y, ts, (lambda K: fixed_dwell_class(b1_mean_dwell(tau, K, DMAX))) if tau is not None else None)
                C = np.linalg.inv(W @ W)                                         # the DW1 noise covariance in z units (W = C^-1/2)
                extra = dict(tau=tau, C=C.tolist(), W=W.tolist())
            elif job["method"] == "B1P":
                import f5_prior as PR
                from backbone.hssm.variants import b1_mean_dwell
                pop = dict(C_pop=np.asarray(job["pop"]["C_pop"]), tau_pop=job["pop"]["tau_pop"], means_z=np.asarray(job["pop"]["means_z"]))
                b = PR.blend(X, pop, ts)
                Pm = pop["means_z"] @ b["W"]                                    # the population regime means in this user's DW1 units
                per_k = fit_all_k(b["Y"], ts, (lambda K: PR.prior_class(b1_mean_dwell(b["tau"], K, DMAX), Pm)) if b["tau"] is not None else None)
                extra = dict(tau=b["tau"], m_pairs=b["m"], own_cov=b["own_cov"], own_tau=b["own_tau"], W=b["W"].tolist())
            else:
                raise ValueError(job["method"])
        rec.update(ok=True, available=True, per_k=per_k, labels=[int(x) for x in dat["labels"]], present=[bool(x) for x in ~np.isnan(X).all(axis=1)], **extra)
    except Exception as exc:
        rec.update(error=f"{type(exc).__name__}: {exc}"[:200])
    rec["seconds"] = round(time.time() - t0, 1)
    return rec


def key(job: dict) -> tuple:
    return (job["setting"], str(job["user"]), int(job["d"]), job["method"])


def run_jobs(jobs: list, out: str, workers: int) -> None:
    from multiprocessing import Pool
    done = set()
    if os.path.exists(out):
        for line in open(out):
            r = json.loads(line)
            if r.get("ok"):
                done.add(key(r["job"]))
    todo = [j for j in jobs if key(j) not in done]
    t0 = time.time()
    with Pool(workers) as pool, open(out, "a") as fh:
        for i, rec in enumerate(pool.imap_unordered(fit_job, todo), 1):
            j = rec["job"]
            slim = dict(rec, job={k: v for k, v in j.items() if k != "pop"})
            fh.write(json.dumps(slim) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
            print(f"{i} / {len(todo)} {j['setting']} {j['user']} d{j['d']} {j['method']} {'ok' if rec.get('ok') else 'FAILED ' + rec.get('error', '')} {rec.get('seconds')} s {time.time() - t0:.0f}s elapsed", flush=True)


# ---------------------------------------------------------------- the population (leave one user out)
def selected_k(per_k: dict) -> int | None:
    c = {int(k): v["bic"] for k, v in per_k.items() if v.get("ok") and not v.get("collapsed") and v.get("n_converged", 1) > 0 and math.isfinite(v["bic"])}
    return min(c, key=lambda k: (c[k], k)) if c else None


def population_entry(rec: dict) -> dict:
    """A label-free summary of one user's B1 fit at 150 days: noise covariance (z units), time scale, regime means at the selected K (z units)."""
    W = np.asarray(rec["W"])
    k = selected_k(rec["per_k"])
    mu_w = np.asarray(rec["per_k"][str(k)]["mu"])
    return dict(C=np.asarray(rec["C"]), tau=rec["tau"], means_z=mu_w @ np.linalg.inv(W))


def loo_population(entries: dict, leave_out) -> dict:
    import f5_prior as PR
    pop = PR.population_summary([e for u, e in entries.items() if u != str(leave_out)])
    return dict(C_pop=pop["C_pop"].tolist(), tau_pop=pop["tau_pop"], means_z=pop["means_z"].tolist(), n_users=pop["n_users"])


# ---------------------------------------------------------------- scoring
def kl_diag(m1, v1, m2, v2) -> float:
    return float(0.5 * np.sum(np.log(v2 / v1) + (v1 + (m1 - m2) ** 2) / v2 - 1.0))


def info_measure(per_k: dict, labels, present) -> dict | None:
    """Per-day information of the K = 3 fit as the model sees it: the smallest KL divergence (nats per day) between the emission distributions of two states
    matched one-to-one to planted regimes, and the implied detection delay log(20) / KL (days for the expected log-likelihood ratio to reach log 20)."""
    import f5_forced_k as F
    r = per_k.get("3")
    if not r or not r.get("ok"):
        return None
    st = np.asarray(r["states"])[present]
    lab = np.asarray(labels)[present]
    F.REGIMES = tuple(sorted(set(lab.tolist())))
    m = F.map_labels(st, lab, "STRICT")
    mapping = {}
    for s in set(st.tolist()):
        vals = m[st == s]
        if len(vals) and vals[0] >= 0:
            mapping[int(vals[0])] = int(s)
    F.REGIMES = (0, 1, 2)
    mu, var = np.asarray(r["mu"]), np.asarray(r["var"])
    regs = sorted(mapping)
    kls = [kl_diag(mu[mapping[a]], var[mapping[a]], mu[mapping[b]], var[mapping[b]]) for a in regs for b in regs if a != b]
    if not kls:
        return None
    k = min(kls)
    return dict(kl_min=k, delay=LOG20 / k if k > 0 else float("inf"))


def score(rec: dict) -> dict | None:
    import f5_forced_k as F
    if not rec.get("available", True):
        return dict(available=False)
    lab, pres = np.asarray(rec["labels"]), np.asarray(rec["present"])
    per_k = rec["per_k"]
    ks = selected_k(per_k)
    out = dict(available=True, k_sel=ks)
    for tag, k in (("sel", ks), ("k3", 3)):
        r = per_k.get(str(k)) if k else None
        if r and r.get("ok"):
            F.REGIMES = tuple(sorted(set(lab[pres].tolist())))
            sc = F.score_method(np.asarray(r["states"]), lab, pres)
            F.REGIMES = (0, 1, 2)
            out[f"f1_{tag}"] = sc["f1_strict"]
        else:
            out[f"f1_{tag}"] = None
    out["info"] = info_measure(per_k, lab, pres)
    return out


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("setting")
    ap.add_argument("out")
    ap.add_argument("--pack")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args(argv[1:])
    us = users(a.setting, a.pack)
    base = [dict(setting=a.setting, user=u["user"], stratum=u["stratum"], d=d, method=m, pack_root=a.pack) for u in us for d in PREFIXES for m in ("N", "B1")]
    run_jobs(base, a.out, a.workers)
    recs = [json.loads(line) for line in open(a.out)]
    entries = {str(r["job"]["user"]): population_entry(r) for r in recs if r.get("ok") and r.get("available") and r["job"]["setting"] == a.setting
               and r["job"]["method"] == "B1" and r["job"]["d"] == 150}
    jobs = [dict(setting=a.setting, user=u["user"], stratum=u["stratum"], d=d, method="B1P", pack_root=a.pack, pop=loo_population(entries, u["user"])) for u in us for d in PREFIXES]
    run_jobs(jobs, a.out, a.workers)


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "run":
    main(sys.argv)


# ---------------------------------------------------------------- the report (Part 3e readings)
HELP, HURT = 0.02, -0.02


def _boot(d):
    import f5_forced_k as F
    return F.boot_mean_ci(d)


def report(fits: str, out: str) -> dict:
    recs = {}
    for line in open(fits):
        r = json.loads(line)
        if r.get("ok"):
            recs[key(r["job"])] = r
    scored = {k: score(r) for k, r in recs.items()}
    settings = [s for s in ("SHARED", "HETERO", "PACK") if any(k[0] == s for k in recs)]
    L = ["WP11 F5 Part 3e: population prior (B1P) against B1 (or N where B1 is unavailable), and the per-day information measure. Development data; metric = opa's code.", ""]
    verdict = dict(helps=[], hurts=[])
    for s in settings:
        us = sorted({(k[1], recs[k]["job"]["stratum"]) for k in recs if k[0] == s})
        L.append(f"=== {s} ({len(us)} users) ===")
        L.append("prefix | B1 available | mean F1 at selected K: N / B1 / B1P | mean F1 at K=3: N / B1 / B1P | B1P - reference (95% bootstrap) | easy only | info KL min (nats/day) N / B1 / B1P | delay (days) N / B1 / B1P | own time scale B1 / B1P")
        for d in PREFIXES:
            row = {m: [scored.get((s, u, d, m)) for u, _ in us] for m in ("N", "B1", "B1P")}
            if any(x is None for x in row["B1P"]):
                L.append(f"{d} | (incomplete)")
                continue
            avail = [x is not None and x.get("available", False) for x in row["B1"]]

            def mean_of(m, f):
                v = [x[f] for x in row[m] if x is not None and x.get("available", False) and x.get(f) is not None]
                return float(np.mean(v)) if v else float("nan")
            diffs, diffs_easy = [], []
            for (u, st), xn, xb, xp in zip(us, row["N"], row["B1"], row["B1P"]):
                ref = xb if (xb is not None and xb.get("available", False)) else xn
                if ref is None or ref.get("f1_sel") is None or xp.get("f1_sel") is None:
                    continue
                diffs.append(xp["f1_sel"] - ref["f1_sel"])
                if st == "easy":
                    diffs_easy.append(xp["f1_sel"] - ref["f1_sel"])
            m, lo, hi = _boot(diffs)
            me = float(np.mean(diffs_easy)) if diffs_easy else float("nan")

            def info(mth, f):
                v = [x["info"][f] for x in row[mth] if x is not None and x.get("available", False) and x.get("info")]
                return float(np.median(v)) if v else float("nan")
            own_b1 = sum(1 for (u, _), x in zip(us, row["B1"]) if x and x.get("available", False) and recs[(s, u, d, "B1")].get("tau") is not None)
            own_p = sum(1 for (u, _) in us if recs.get((s, u, d, "B1P"), {}).get("own_tau"))
            L.append(f"{d} | {sum(avail)}/{len(us)} | {mean_of('N', 'f1_sel'):.3f} / {mean_of('B1', 'f1_sel'):.3f} / {mean_of('B1P', 'f1_sel'):.3f} | "
                     f"{mean_of('N', 'f1_k3'):.3f} / {mean_of('B1', 'f1_k3'):.3f} / {mean_of('B1P', 'f1_k3'):.3f} | {m:+.3f} ({lo:+.3f} to {hi:+.3f}) | {me:+.3f} | "
                     f"{info('N', 'kl_min'):.2f} / {info('B1', 'kl_min'):.2f} / {info('B1P', 'kl_min'):.2f} | {info('N', 'delay'):.1f} / {info('B1', 'delay'):.1f} / {info('B1P', 'delay'):.1f} | {own_b1}/{len(us)} / {own_p}/{len(us)}")
            if s in ("SHARED", "PACK") and d in (14, 21, 30) and round(m, 12) >= HELP and lo > 0:
                verdict["helps"].append(f"{s} d{d} {m:+.3f}")
            if (s == "HETERO" and round(m, 12) < HURT) or (diffs_easy and round(me, 12) < HURT) or (d == 150 and round(m, 12) < HURT):
                verdict["hurts"].append(f"{s} d{d} all {m:+.3f} easy {me:+.3f}")
            if d == 150:
                for stn in ("hard", "medium", "easy"):
                    dd = [xp["f1_sel"] - (xb if (xb and xb.get("available", False)) else xn)["f1_sel"] for (u, st), xn, xb, xp in zip(us, row["N"], row["B1"], row["B1P"]) if st == stn]
                    if dd and round(float(np.mean(dd)), 12) < HURT:
                        verdict["hurts"].append(f"{s} d150 {stn} {np.mean(dd):+.3f}")
        L.append("")
    keep = bool(verdict["helps"]) and not verdict["hurts"]
    L.append("KEEP RULE (Part 3e): helps the early days: " + ("; ".join(verdict["helps"]) or "none") + " | hurts: " + ("; ".join(verdict["hurts"]) or "none"))
    L.append(f"PRIOR {'KEPT' if keep else 'DROPPED'}. Real-user benefit: UNKNOWN until real data exist.")
    open(out, "w").write("\n".join(L) + "\n")
    print(open(out).read())
    return verdict


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "report":
    report(sys.argv[2], sys.argv[3])
