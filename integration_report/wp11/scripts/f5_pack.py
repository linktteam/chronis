"""WP11 F5 on the 20-user golden development pack (`golden_dev_seeds_1_10_for_soa.zip`: easy and hard x Kolkata x development seeds 1..10, gate-level). Criteria: tests/PREDECLARED_CRITERIA_WP11.md Part 2 (committed before any fit here).
Study use only; nothing in `backbone/` is changed. DIAGNOSIS ONLY: no number from this script is an acceptance result.

  run       PYTHONPATH=. python f5_pack.py run PACK_ROOT OUT.jsonl [--mode FULL|SPLIT|BOTH] [--arm N|Q|R] [--users easy/kolkata/seed001 ...] [--workers 2]
            arms (criteria Part 2b, FULL only): N = the pack's matrix; Q = rotated onto the principal axes of the pooled within-planted-run residual covariance and scaled to unit variance; R = the greedy subset of features
            whose within-run residual correlations with the kept ones are at most 0.5 in absolute value (the planted labels of the development users are used: diagnosis, not a method)
  identity  PYTHONPATH=. python f5_pack.py identity PACK_ROOT FITS.jsonl OUT.json     (calls `fit_hssm` exactly as fit.json `engine_call` on four users and compares with the per-K records)
  describe  PYTHONPATH=. python f5_pack.py describe PACK_ROOT OUT.txt                  (criteria D1: descriptive diagnostics on the data against the planted regimes; no fit)
  analyze   PYTHONPATH=. python f5_pack.py analyze PACK_ROOT FITS.jsonl OUT.txt        (criteria R1, R2, R3)
  pieces    PYTHONPATH=. python f5_pack.py pieces PACK_ROOT FITS.jsonl OUT.txt         (criteria Part 2c, R3b, exploratory: the geometry of the split pair of the easy users)

One job = one user and one set. FULL = all rows (opa's data); SPLIT = the first 120 rows as train and the last 30 as test (frozen parameters, forward filter over all rows). For K = 2..6 the production restart loop
`fit_with_random_restarts` with the engine settings of fit.json (10 initialisations, 200 iterations, Dmax 45, base seed 0 + 1000 K, the pack's calendar-day timestamps)."""
from __future__ import annotations

import contextlib
import io
import json
import logging
import math
import os
import statistics
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "integration_report" / "wp10b" / "scripts"))
sys.path.insert(0, str(HERE))

import f5_k_range as S                                    # noqa: E402  (the declared selection rule, pattern P, Wilson interval, held-out choice)

K_RANGE = S.K_RANGE
OLD_RANGE = S.OLD_RANGE
N_INIT, N_ITER, MAX_DURATION, BASE_SEED = 10, 200, 45, 0     # fit.json engine_call and engine_result: n_initializations 10, max_iter 200, Dmax 45, random_seed 0
N_TRAIN, N_TEST = 120, 30
USERS = [f"{tier}/kolkata/seed{n:03d}" for tier in ("easy", "hard") for n in range(1, 11)]
IDENTITY_USERS = ("easy/kolkata/seed001", "easy/kolkata/seed002", "hard/kolkata/seed001", "hard/kolkata/seed002")
MIN_RUN = 12                                              # D1: planted runs shorter than this are not used
SLOPE_T, ANOVA_P, SKEW_ABS, KURT_ABS, CORR_ABS = 3.0, 0.01, 0.5, 1.0, 0.7                      # D1 descriptive thresholds (criteria Part 2)
EXACT = 1e-9                                              # "identical" in R1: relative difference at most this
ARMS = ("N", "Q", "R", "DW", "B1", "B1TF", "B1PI")    # B1TF / B1PI: Part 3d candidates (label-free)                     # DW = the label-free prototype DW1 (Part 3a); Q and R use planted labels (diagnosis only)
INDEP_R = 0.5                                             # arm R: a feature is kept when |r| with every kept feature is at most this (criteria Part 2b)
EIG_FLOOR = 1e-10                                         # arm Q: eigenvalues are floored at this times the largest
DMAX = 45                                                 # (c): a planted run longer than this would be truncated by the duration model


# ------------------------------------------------------------------------------------------------- the pack
def load_user(root, uid: str) -> dict:
    """z matrix, timestamps, planted regimes, local dates and the opa fit summary of one user (development users only; the role is checked)."""
    d = Path(root) / uid
    truth = json.loads((d / "truth.json").read_text())
    if truth.get("role") != "development":
        raise ValueError(f"{uid}: role {truth.get('role')!r} is not 'development'; refusing to read it")
    X = pd.read_csv(d / "z_matrix.csv").to_numpy(dtype=float)
    ts = np.asarray(json.loads((d / "timestamps.json").read_text()), dtype=float)
    gi = pd.read_csv(d / "gate_input.csv")
    fit = json.loads((d / "fit.json").read_text())
    res = fit["engine_result"]
    return dict(uid=uid, X=X, ts=ts, regimes=np.asarray(truth["regime_by_day"], dtype=int), planted_k=int(truth["k"]), dates=pd.to_datetime(gi["local_date"]).to_numpy(), features=list(pd.read_csv(d / "z_matrix.csv", nrows=0).columns),
                call=fit["engine_call"], opa_k=int(res["K"]), opa_bic=dict(res["convergence_metadata"]["bic_by_k"]), opa_ll=dict(res["convergence_metadata"]["loglik_by_k"]), day_missing=np.isnan(X).all(axis=1))


# ------------------------------------------------------------------------------------------------- one fit
def fit_pack_k(X_train: np.ndarray, X_all: np.ndarray, t_train: int, day_missing: np.ndarray, ts_train: np.ndarray | None, K: int, n_init: int = N_INIT, n_iter: int = N_ITER,
               max_duration: int = MAX_DURATION, base_seed: int = BASE_SEED, bypass: bool = False, heldout: bool = True) -> dict:
    """The production restart loop for one K (base seed `base_seed` + 1000 K, as `select_k_by_bic`), then the scores. `ok` False = no restart converged (production gives BIC inf and skips it)."""
    import dual_lib as D
    from backbone.hssm.fitting import fit_with_random_restarts
    from backbone.hssm.gating import count_present_sessions
    from backbone.hssm.k_adequacy import pairwise_separation
    t0 = time.time()
    rec = dict(k=int(K), ok=False)
    try:
        model, run_log = fit_with_random_restarts(X_train, n_regimes=K, n_features=X_train.shape[1], n_init=n_init, n_iter=n_iter, max_duration=max_duration, base_seed=int(base_seed) + K * 1000,
                                                  verbose=False, bypass_init_gate=bypass, timestamps=ts_train)
    except Exception as exc:                                       # FittingConvergenceError in production; recorded, never hidden
        rec.update(error=f"{type(exc).__name__}: {exc}"[:160], n_converged=0, seconds=round(time.time() - t0, 2))
        return rec
    n_present = count_present_sessions(X_train)
    n_obs = n_present if n_present > 0 else X_train.shape[0]
    # production order (`select_k_by_bic`): BIC and log-likelihood are read from the fitted model BEFORE any forward pass, because `_forward_backward` re-evaluates and
    # overwrites `log_likelihood_` (model.py: `self.log_likelihood_ = ...`), which differs from the EM value in the last digit (WP11 Part 2d: found by the `fit_hssm` identity check)
    bic_prod = float(model.bic(n_observations=n_obs))
    ll_prod = float(model.log_likelihood_)
    cr = model.collapse_report_
    sep, _ = pairwise_separation(np.asarray(model.mu), np.asarray(model.var))
    held, n_days, finite = (float("nan"), 0, False)
    if heldout:
        held, n_days, finite = D.test_mean(D.baseline_increments(model, X_all), t_train, day_missing)
    post, _, _ = model._forward_backward(X_train)
    rec.update(ok=True, bic=bic_prod, ll=ll_prod, n_params=int(model.n_params()), n_obs=int(n_obs), n_cells=int((~np.isnan(X_train)).sum()),
               n_converged=int(sum(1 for r in run_log if r["converged"])), conv_rate=float(model.convergence_rate_), min_eff=float(cr["min_effective_days"]), collapsed=bool(cr["collapsed"]),
               n_var_floor=int(cr["n_variance_at_floor"]), min_sep=float(sep), heldout=held, n_test_days=int(n_days), heldout_finite=bool(finite), eff=[float(x) for x in cr["effective_days"]],
               states=[int(s) for s in np.argmax(post, axis=1)], mu=np.asarray(model.mu).tolist(), var=np.asarray(model.var).tolist(),
               duration_mu=[float(x) for x in np.asarray(model.duration_mu)], duration_sigma=[float(x) for x in np.asarray(model.duration_sigma)], seconds=round(time.time() - t0, 2))
    return rec


def fit_job(job: dict) -> dict:
    logging.disable(logging.CRITICAL)
    t0 = time.time()
    rec = dict(job=job, ok=False)
    try:
        with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            warnings.simplefilter("ignore")
            u = load_user(job["root"], job["user"])
            arm = job.get("arm", "N")
            if arm != "N" and job["mode"] != "FULL":
                raise ValueError("the arms Q and R are FULL fits only")
            X, kept = apply_arm(arm, u["X"], u["regimes"])
            ts, dm = u["ts"], u["day_missing"]
            n_init, n_iter, bypass = int(job.get("n_init", N_INIT)), int(job.get("n_iter", N_ITER)), bool(job.get("bypass", False))
            if job["mode"] == "FULL" and arm in ("B1", "B1TF", "B1PI"):
                per_k = b1_per_k(X, dm, ts, n_init, n_iter, bypass, candidate=None if arm == "B1" else arm)
            elif job["mode"] == "FULL":
                per_k = {str(K): fit_pack_k(X, X, len(X), dm, ts, K, n_init, n_iter, bypass=bypass, heldout=False) for K in K_RANGE}
            elif job["mode"] == "SPLIT":
                per_k = {str(K): fit_pack_k(X[:N_TRAIN], X, N_TRAIN, dm, ts[:N_TRAIN], K, n_init, n_iter, bypass=bypass) for K in K_RANGE}
            else:
                raise ValueError(job["mode"])
        rec.update(ok=True, per_k=per_k, planted_k=u["planted_k"], n_rows=int(len(X)), n_present=int((~dm).sum()), arm=arm, n_features=int(X.shape[1]), kept=kept)
    except Exception as exc:
        rec.update(error=f"{type(exc).__name__}: {exc}"[:200])
    rec["seconds"] = round(time.time() - t0, 2)
    return rec


def job_key(job: dict) -> str:
    return json.dumps({k: v for k, v in job.items() if k != "root"}, sort_keys=True)           # the pack's location is not part of the identity of a job


def load_records(path) -> list:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def run_jobs(jobs: list, out_path: str, workers: int = 2) -> None:
    """Resumable: a job already in `out_path` is skipped; each record is appended, flushed and fsynced as it arrives."""
    import multiprocessing as mp
    done = set()
    if os.path.exists(out_path):
        for rec in load_records(out_path):
            done.add(job_key(rec["job"]))
    todo = [j for j in jobs if job_key(j) not in done]
    print(f"{len(jobs)} jobs, {len(jobs) - len(todo)} done, {len(todo)} to run", flush=True)
    t0 = time.time()
    with open(out_path, "a") as fh, mp.Pool(min(workers, max(1, len(todo)))) as pool:
        for i, rec in enumerate(pool.imap_unordered(fit_job, todo), 1):
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
            j = rec["job"]
            print(i, "/", len(todo), j["user"], j["mode"], j.get("arm", "N"), "ok" if rec["ok"] else rec.get("error"), rec["seconds"], "s", f"{time.time() - t0:.0f}s elapsed", flush=True)


def make_jobs(root: str, modes: tuple, users=USERS, arm: str = "N") -> list:
    """The `arm` key is present only for an arm other than N, so the keys of the baseline jobs are the same as before the arms existed."""
    return [dict(user=u, mode=m, root=str(root), n_init=N_INIT, n_iter=N_ITER, **({} if arm == "N" else {"arm": arm})) for m in modes for u in users]


# ------------------------------------------------------------------------------------------------- the step-3 arms (criteria Part 2b)
def pooled_within_cov(X: np.ndarray, regimes: np.ndarray, min_len: int = MIN_RUN) -> tuple:
    """Pooled within-run residual covariance (runs of at least `min_len` days of one planted regime, rows with every feature present, the run mean removed, degrees of freedom = rows - runs) and the degrees of freedom."""
    F = X.shape[1]
    ss = np.zeros((F, F))
    n = n_runs = 0
    for a, b in planted_runs(regimes, min_len):
        seg = X[a:b]
        ok = np.isfinite(seg).all(axis=1)
        if ok.sum() < 2:
            continue
        r = seg[ok] - seg[ok].mean(axis=0)
        ss += r.T @ r
        n += int(ok.sum())
        n_runs += 1
    dof = n - n_runs
    if dof < F + 1:
        raise ValueError(f"only {dof} within-run degrees of freedom for {F} features")
    return ss / dof, dof


def whiten_within_runs(X: np.ndarray, regimes: np.ndarray) -> np.ndarray:
    """Arm Q: X rotated onto the principal axes of the pooled within-run covariance and each axis scaled to unit within-run variance (eigenvalues floored at EIG_FLOOR times the largest); a whole-day NaN row stays NaN."""
    partial = np.isnan(X).any(axis=1) & ~np.isnan(X).all(axis=1)
    if partial.any():
        raise ValueError("rows with some but not all features missing are not supported by arm Q")
    C, _ = pooled_within_cov(X, regimes)
    lam, V = np.linalg.eigh(C)
    lam = np.maximum(lam, EIG_FLOOR * lam.max())
    return X @ (V / np.sqrt(lam))


def independent_subset(X: np.ndarray, regimes: np.ndarray, r_max: float = INDEP_R) -> list:
    """Arm R: indices of the features kept in file order: a feature is kept only when its within-run residual correlation with every already kept feature is at most `r_max` in absolute value."""
    C, _ = pooled_within_cov(X, regimes)
    sd = np.sqrt(np.diag(C))
    corr = C / np.outer(sd, sd)
    kept: list = []
    for f in range(X.shape[1]):
        if all(abs(corr[f, g]) <= r_max for g in kept):
            kept.append(f)
    return kept


def b1_per_k(X, dm, ts, n_init, n_iter, bypass, candidate=None) -> dict:
    """Part 3b: the dwell law fixed from the persistence time scale of the (DW1) input; without a time scale the plain fit is kept and marked."""
    import f5_b1 as B
    tau = B.persistence_tau(X)
    out = {}
    for K in K_RANGE:
        if tau is None:
            rec = fit_pack_k(X, X, len(X), dm, ts, K, n_init, n_iter, bypass=bypass, heldout=False)
            rec.update(b1_applied=False, b1_tau=None)
        else:
            D = B.mean_dwell(tau, K, MAX_DURATION)
            n_init_k = n_init
            if candidate is None:
                cls = B.fixed_dwell_class(D)
            else:                                                     # Part 3d candidates
                import f5_hq as HQ
                if candidate == "B1PI":
                    n_init_k = n_init + 1
                    cls = HQ.pi_class(D, X, special_seed=BASE_SEED + K * 1000 + n_init)
                else:
                    cls = HQ.full_cov_class(D, candidate[2:])
            with B.model_class(cls):
                rec = fit_pack_k(X, X, len(X), dm, ts, K, n_init_k, n_iter, bypass=bypass, heldout=False)
            rec.update(b1_applied=True, b1_tau=tau, b1_dwell=D)
        out[str(K)] = rec
    return out


def apply_arm(arm: str, X: np.ndarray, regimes: np.ndarray) -> tuple:
    """(the matrix the arm fits, the kept feature indices or None)."""
    if arm == "N":
        return X, None
    if arm == "Q":
        return whiten_within_runs(X, regimes), None
    if arm == "R":
        kept = independent_subset(X, regimes)
        return X[:, kept], kept
    if arm in ("DW", "B1", "B1TF", "B1PI"):                           # label-free: `regimes` is not used (B1 fits the DW1 input with a fixed dwell law, Part 3b)
        from f5_dw import diff_whiten
        return diff_whiten(X)[0], None
    raise ValueError(f"unknown arm {arm!r}")


def longest_run(regimes: np.ndarray) -> int:
    """Length of the longest run of one planted regime."""
    best = run = 0
    for i in range(len(regimes)):
        run = run + 1 if i > 0 and regimes[i] == regimes[i - 1] else 1
        best = max(best, run)
    return best


# ------------------------------------------------------------------------------------------------- R1 identity with the public entry point
def identity_check(root: str, fits_path: str) -> dict:
    """`fit_hssm` called exactly as the pack's `engine_call` on IDENTITY_USERS; K, `bic_by_k` and `loglik_by_k` must equal my FULL per-K values for K = 2, 3, 4 (exactly)."""
    from backbone.hssm.fitting import fit_hssm
    recs = {r["job"]["user"]: r for r in load_records(fits_path) if r.get("ok") and r["job"]["mode"] == "FULL" and r["job"].get("arm", "N") == "N"}
    out = {}
    for uid in IDENTITY_USERS:
        u = load_user(root, uid)
        c = u["call"]
        with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            warnings.simplefilter("ignore")
            res = fit_hssm(u["X"], candidate_ks=tuple(c["candidate_ks"]), n_initializations=c["n_initializations"], max_iter=c["max_iter"], random_seed=c["random_seed"], timestamps=u["ts"],
                           user_id=c["user_id"], dataset_hash=c["dataset_hash"], model_type=c["model_type"])
        md = res.convergence_metadata
        mine = recs.get(uid)
        row = dict(K=int(res.K), bic_by_k={str(k): v for k, v in md["bic_by_k"].items()}, loglik_by_k={str(k): v for k, v in md["loglik_by_k"].items()})
        if mine is not None:
            row["equal_bic"] = all(row["bic_by_k"][str(k)] == mine["per_k"][str(k)]["bic"] for k in OLD_RANGE)
            row["equal_ll"] = all(row["loglik_by_k"][str(k)] == mine["per_k"][str(k)]["ll"] for k in OLD_RANGE)
            row["equal_K"] = row["K"] == S.select_offline(mine["per_k"], OLD_RANGE)
        out[uid] = row
    return out


# ------------------------------------------------------------------------------------------------- D1 descriptive diagnostics (no fit)
def planted_runs(regimes: np.ndarray, min_len: int = MIN_RUN) -> list:
    """Maximal runs of one planted regime of at least `min_len` days, as (start, stop) half-open index pairs."""
    out, start = [], 0
    for i in range(1, len(regimes) + 1):
        if i == len(regimes) or regimes[i] != regimes[start]:
            if i - start >= min_len:
                out.append((start, i))
            start = i
    return out


def describe_user(X: np.ndarray, regimes: np.ndarray, dates: np.ndarray) -> dict:
    """The criteria D1 numbers for one user: trend, weekly cycle, persistence, shape and redundancy of the within-run residuals (present rows only)."""
    from scipy import stats
    F = X.shape[1]
    runs = planted_runs(regimes)
    n_pairs = n_trend = 0
    resid = np.full_like(X, np.nan)
    for a, b in runs:
        seg = X[a:b]
        present = ~np.isnan(seg).all(axis=1)
        if present.sum() < 3:
            continue
        mean = np.nanmean(seg[present], axis=0)
        resid[a:b] = seg - mean
        day = np.arange(b - a, dtype=float)
        for f in range(F):
            ok = ~np.isnan(seg[:, f])
            if ok.sum() < 5 or np.nanstd(seg[ok, f]) == 0:
                continue
            lr = stats.linregress(day[ok], seg[ok, f])
            n_pairs += 1
            n_trend += int(abs(lr.slope / lr.stderr) > SLOPE_T) if lr.stderr > 0 else 0
    present = ~np.isnan(resid).all(axis=1)
    wd = pd.DatetimeIndex(dates).dayofweek.to_numpy()
    n_week = 0
    for f in range(F):
        groups = [resid[present & (wd == d), f] for d in range(7)]
        groups = [g[~np.isnan(g)] for g in groups]
        if all(len(g) >= 2 for g in groups) and stats.f_oneway(*groups).pvalue < ANOVA_P:
            n_week += 1
    ac = []
    for f in range(F):
        xs, ys = [], []
        for a, b in runs:
            r = resid[a:b, f]
            ok = ~np.isnan(r[:-1]) & ~np.isnan(r[1:])
            xs.extend(r[:-1][ok])
            ys.extend(r[1:][ok])
        ac.append(float(np.corrcoef(xs, ys)[0, 1]) if len(xs) > 5 else float("nan"))
    skew = [float(stats.skew(resid[present, f][~np.isnan(resid[present, f])])) for f in range(F)]
    kurt = [float(stats.kurtosis(resid[present, f][~np.isnan(resid[present, f])])) for f in range(F)]
    complete = present & ~np.isnan(resid).any(axis=1)
    corr = np.corrcoef(resid[complete], rowvar=False)
    iu = np.triu_indices(F, 1)
    lam = np.linalg.eigvalsh(corr)
    return dict(n_runs=len(runs), n_run_days=int(sum(b - a for a, b in runs)), trend_share=n_trend / n_pairs if n_pairs else float("nan"), weekly_share=n_week / F, lag1_median=float(np.nanmedian(ac)),
                skew_share=float(np.mean(np.abs(skew) > SKEW_ABS)), kurt_share=float(np.mean(np.abs(kurt) > KURT_ABS)), corr_pairs_share=float(np.mean(np.abs(corr[iu]) > CORR_ABS)), pc1_share=float(lam[-1] / F),
                median_abs_corr=float(np.median(np.abs(corr[iu]))))


def describe_report(root: str) -> str:
    rows = {}
    for uid in USERS:
        u = load_user(root, uid)
        rows[uid] = describe_user(u["X"], u["regimes"], u["dates"])
    lines = ["WP11 F5 pack: descriptive diagnostics D1 (criteria Part 2): within planted-run residuals, no fit. Development users only; no acceptance result.",
             f"runs = maximal runs of one planted regime of at least {MIN_RUN} days; trend = share of (run, feature) with |t of the slope| > {SLOPE_T}; weekly = share of features with ANOVA over weekdays p < {ANOVA_P}; lag1 = median over features;",
             f"skew/kurt = share of features with |skewness| > {SKEW_ABS} / |excess kurtosis| > {KURT_ABS}; corr = share of the 66 pairs with |r| > {CORR_ABS}; pc1 = first principal component's share of the residual variance (1/12 = 0.083 if independent)", ""]
    keys = ["n_runs", "n_run_days", "trend_share", "weekly_share", "lag1_median", "skew_share", "kurt_share", "corr_pairs_share", "pc1_share", "median_abs_corr"]
    lines.append("user | " + " | ".join(keys))
    for uid, r in rows.items():
        lines.append(f"{uid} | " + " | ".join(f"{r[k]:.3f}" if isinstance(r[k], float) else str(r[k]) for k in keys))
    for tier in ("easy", "hard", "all"):
        sel = [r for uid, r in rows.items() if tier == "all" or uid.startswith(tier)]
        lines.append(f"MEDIAN over {tier} ({len(sel)} users) | " + " | ".join(f"{statistics.median(r[k] for r in sel):.3f}" for k in keys))
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------------------------------------- R1, R2, R3
def contingency(planted: np.ndarray, fitted: np.ndarray, n_planted: int, K: int) -> np.ndarray:
    """Counts of days by (planted regime, fitted state); regime ids are mapped to 0..n_planted-1 by their sorted values."""
    ids = {v: i for i, v in enumerate(sorted(set(int(x) for x in planted)))}
    m = np.zeros((max(n_planted, len(ids)), K), dtype=int)
    for p, f in zip(planted, fitted):
        m[ids[int(p)], int(f)] += 1
    return m


def split_report(planted: np.ndarray, fitted: np.ndarray, K: int) -> dict:
    """Which planted regime is split by two fitted states: the planted regime that is the majority regime of at least two fitted states; the share of its days in the larger piece; and the maximal number
    of runs of the smaller piece inside one planted segment (1 = the piece is one contiguous block in every segment)."""
    m = contingency(planted, fitted, len(set(planted.tolist())), K)
    major = {j: int(np.argmax(m[:, j])) for j in range(K) if m[:, j].sum() > 0}
    purity = {j: float(m[major[j], j] / m[:, j].sum()) for j in major}
    by_planted = {}
    for j, p in major.items():
        by_planted.setdefault(p, []).append(j)
    split = [(p, js) for p, js in by_planted.items() if len(js) >= 2]
    out = dict(purity_min=min(purity.values()) if purity else float("nan"), n_split=len(split), table=m.tolist())
    if split:
        p, js = max(split, key=lambda t: sum(m[t[0], j] for j in t[1]))
        sizes = sorted(((int(m[p, j]), j) for j in js), reverse=True)
        total = int(m[p].sum())
        small = sizes[-1][1]
        ids = sorted(set(int(x) for x in planted))
        seg_runs = []
        start = 0
        for i in range(1, len(planted) + 1):
            if i == len(planted) or planted[i] != planted[start]:
                if ids.index(int(planted[start])) == p:
                    f = (fitted[start:i] == small).astype(int)
                    seg_runs.append(int(((np.diff(np.concatenate([[0], f])) == 1)).sum()))
                start = i
        out.update(split_planted=int(p), larger_piece_share=sizes[0][0] / total if total else float("nan"), smaller_piece_days=sizes[-1][0], smaller_piece_state=int(small),
                   larger_piece_state=int(sizes[0][1]), max_runs_per_segment=max(seg_runs) if seg_runs else 0)
    return out


def pair_geometry(mu_a, mu_b, var_a, var_b, C: np.ndarray, n_top: int = 4) -> dict:
    """Criteria Part 2c (R3b): the geometry of two fitted states that share a planted regime. `d_diag` = the distance between the means in the engine's metric (squared differences over the mean of the two fitted variances,
    summed, square-rooted); `d_full` = the Mahalanobis distance of the mean difference under the pooled within-run covariance C; `span_share` = the share of the squared difference in the span of the `n_top` leading
    eigenvectors of C (a random direction has n_top / F); `cos_pc1` = the absolute cosine of the difference with the leading eigenvector."""
    d = np.asarray(mu_a, dtype=float) - np.asarray(mu_b, dtype=float)
    v = (np.asarray(var_a, dtype=float) + np.asarray(var_b, dtype=float)) / 2.0
    lam, V = np.linalg.eigh(C)
    top = V[:, -n_top:]
    nrm = float(np.sum(d ** 2))
    return dict(d_diag=float(np.sqrt(np.sum(d ** 2 / v))), d_full=float(np.sqrt(d @ np.linalg.solve(C, d))), span_share=float(np.sum((top.T @ d) ** 2) / nrm), cos_pc1=float(abs(V[:, -1] @ d) / np.sqrt(nrm)))


def pieces_report(root: str, recs: list, tier: str = "easy") -> str:
    """R3b for the K = 4 FULL fits of the users of one tier whose fitted states split a planted regime."""
    full = {r["job"]["user"]: r for r in recs if r.get("ok") and r["job"]["mode"] == "FULL" and r["job"].get("arm", "N") == "N"}
    lines = [f"WP11 F5 pack R3b (criteria Part 2c, exploratory): geometry of the two fitted K = 4 states that share a planted regime, {tier} users; reference: cutting one standard-normal direction into equal halves gives 1.6 between the half-means",
             "user | split planted regime | larger/smaller piece days | D_diag (engine metric) | D_full (pooled within-run covariance) | share of the difference in the 4 leading within-run axes (random = 0.33) | |cos| with the leading axis"]
    rows = []
    for uid in USERS:
        if uid not in full or not uid.startswith(tier):
            continue
        u = load_user(root, uid)
        r4 = full[uid]["per_k"]["4"]
        rep = split_report(u["regimes"], np.asarray(r4["states"]), 4)
        if "split_planted" not in rep:
            lines.append(f"{uid} | no planted regime is split")
            continue
        a, b = rep["larger_piece_state"], rep["smaller_piece_state"]
        C, _ = pooled_within_cov(u["X"], u["regimes"])
        g = pair_geometry(r4["mu"][a], r4["mu"][b], r4["var"][a], r4["var"][b], C)
        rows.append(g)
        lines.append(f"{uid} | {rep['split_planted']} | {round(r4['eff'][a])}/{round(r4['eff'][b])} | {g['d_diag']:.2f} | {g['d_full']:.2f} | {g['span_share']:.2f} | {g['cos_pc1']:.2f}")
    if rows:
        med = {k: statistics.median(r[k] for r in rows) for k in rows[0]}
        lines.append(f"MEDIAN over {len(rows)} users | | | {med['d_diag']:.2f} | {med['d_full']:.2f} | {med['span_share']:.2f} | {med['cos_pc1']:.2f}")
    return "\n".join(lines) + "\n"


def rel_diff(a: float, b: float) -> float:
    return abs(a - b) / max(abs(b), 1e-300)


def redundancy_reading(n_removed: int, n_p: int) -> str:
    """Criteria Part 2b (b2): of the n_p users that are P in the baseline, n_removed select a K at most the planted K with the arm. CAUSE when at least two thirds, REFUTED when at most one third, otherwise INCONCLUSIVE; UNTESTED without P users."""
    if n_p <= 0:
        return "UNTESTED"
    if 3 * n_removed >= 2 * n_p:
        return "CAUSE"
    if 3 * n_removed <= n_p:
        return "REFUTED"
    return "INCONCLUSIVE"


def penalty_reading_pack(p_recs: list) -> dict:
    """Criteria Part 2b (d) on the baseline FULL fits of the P users (records with `per_k` and `planted_k`): SUPPORTED as a remedy when `bic_cells` or `bic_legacy` leaves at most one third of them selecting above the planted K
    on {2..6}; REFUTED when the median smallest penalty multiplier that makes the BIC selection equal to the planted K exceeds 4 (none = infinite); otherwise INCONCLUSIVE; UNTESTED without P users."""
    n = len(p_recs)
    if n == 0:
        return dict(reading="UNTESTED", n_p=0)
    over = {c: sum(1 for r in p_recs if (S.select_offline(r["per_k"], K_RANGE, c) or 0) > r["planted_k"]) for c in ("bic", "bic_cells", "bic_legacy", "aic")}
    needed = sorted(math.inf if m is None else m for m in (S.multiplier_needed(r["per_k"], r["planted_k"], exact=True) for r in p_recs))
    med = needed[n // 2] if n % 2 else (needed[n // 2 - 1] + needed[n // 2]) / 2.0
    if min(3 * over["bic_cells"], 3 * over["bic_legacy"]) <= n:
        reading = "SUPPORTED"
    elif med > 4.0:
        reading = "REFUTED"
    else:
        reading = "INCONCLUSIVE"
    return dict(reading=reading, n_p=n, over=over, multipliers=needed, median_multiplier=med)


def arm_section(root: str, full: dict, recs: list) -> list:
    """The step-3 readings on the pack (criteria Part 2b): absence rules from D1, arms Q and R, the Dmax fact, the offline penalty reading."""
    out = ["", "=== step 3 on the pack (criteria Part 2b) ==="]
    users = [u for u in USERS if u in full]
    p_users = [u for u in users if S.pattern_p(full[u]["per_k"])]
    out.append(f"baseline P users (BIC falls 2 > 3 > 4 and K = 4 is selected on {{2,3,4}}): {len(p_users)} of {len(users)}")
    d1 = [describe_user(load_user(root, u)["X"], load_user(root, u)["regimes"], load_user(root, u)["dates"]) for u in users]
    med = lambda k: statistics.median(r[k] for r in d1)          # noqa: E731
    out.append(f"(a) trend / weekly cycle: median trend share {med('trend_share'):.3f}, weekly share {med('weekly_share'):.3f} -> "
               + ("ABSENT, explanation (a) REFUTED on the pack by absence (no arm)" if med("trend_share") <= 0.10 and med("weekly_share") <= 0.10 else "PRESENT (an arm would be needed; not run)"))
    out.append(f"(b1) non-Gaussian marginals: median skewness share {med('skew_share'):.3f}, excess-kurtosis share {med('kurt_share'):.3f} -> "
               + ("ABSENT, REFUTED on the pack by absence (no arm)" if med("skew_share") <= 0.10 and med("kurt_share") <= 0.10 else "PRESENT (an arm would be needed; not run)"))
    longest = {u: longest_run(load_user(root, u)["regimes"]) for u in users}
    out.append(f"(c) Dmax truncation: longest planted run per user {sorted(longest.values())} (Dmax {DMAX}) -> "
               + ("REFUTED (no planted run is longer than Dmax)" if max(longest.values()) <= DMAX else "NOT refuted (a planted run is longer than Dmax)") + "; a minimum-dwell effect is UNTESTED by refit (see R3 for whether the extra state is a contiguous piece)")
    for arm, name in (("Q", "decorrelated (within-run principal axes, unit variance)"), ("R", "independent subset (|r| <= 0.5 with the kept features)")):
        ar = {r["job"]["user"]: r for r in recs if r.get("ok") and r["job"].get("arm", "N") == arm and r["job"]["mode"] == "FULL"}
        if not ar:
            out.append(f"(b2) arm {arm} {name}: NOT RUN")
            continue
        have = [u for u in p_users if u in ar]
        removed = [u for u in have if (S.select_offline(ar[u]["per_k"], K_RANGE) or 99) <= ar[u]["planted_k"]]
        exact = [u for u in have if S.select_offline(ar[u]["per_k"], K_RANGE) == ar[u]["planted_k"]]
        sel_old = [S.select_offline(ar[u]["per_k"], OLD_RANGE) for u in sorted(ar)]
        sel_new = [S.select_offline(ar[u]["per_k"], K_RANGE) for u in sorted(ar)]
        nf = sorted({ar[u].get("n_features") for u in ar})
        out.append(f"(b2) arm {arm} {name}: {len(ar)} users with a record ({len(have)} of the {len(p_users)} baseline P users); features {nf}; selected K on {{2,3,4}} "
                   f"{ {k: sel_old.count(k) for k in sorted(set(sel_old), key=str)} }, on {{2..6}} { {k: sel_new.count(k) for k in sorted(set(sel_new), key=str)} }; at most the planted K in {len(removed)} of {len(have)} P users, exactly the planted K in {len(exact)}"
                   f" -> {redundancy_reading(len(removed), len(have))}")
        for u in sorted(ar):
            pk = ar[u]["per_k"]
            out.append(f"     {u} | BIC " + " ".join(f"{pk[str(k)]['bic']:.0f}" if pk[str(k)].get("ok") else "none" for k in K_RANGE) + f" | selected {S.select_offline(pk, OLD_RANGE)} / {S.select_offline(pk, K_RANGE)}"
                       + (f" | kept {ar[u]['kept']}" if ar[u].get("kept") is not None else ""))
    pr = penalty_reading_pack([dict(per_k=full[u]["per_k"], planted_k=full[u]["planted_k"]) for u in p_users])
    out.append(f"(d) penalty, offline on the baseline fits of the {pr['n_p']} P users: users still above the planted K on {{2..6}} by criterion {pr.get('over')}; smallest multiplier making the selection equal to the planted K, sorted {pr.get('multipliers')},"
               f" median {pr.get('median_multiplier')} -> {pr['reading']} (cost side not measurable on the pack; a full-covariance count is UNTESTED as written)")
    return out


def analyze(root: str, recs: list) -> str:
    lines = ["WP11 F5 pack ANALYSIS (criteria Part 2: R1, R2, R3). 20 development users (easy and hard x Kolkata x seeds 1..10), gate-level; production restart loop, opa's engine settings; diagnosis only, no acceptance result.", ""]
    base = [r for r in recs if r["job"].get("arm", "N") == "N"]
    full = {r["job"]["user"]: r for r in base if r.get("ok") and r["job"]["mode"] == "FULL"}
    split = {r["job"]["user"]: r for r in base if r.get("ok") and r["job"]["mode"] == "SPLIT"}
    P = lines.append
    users = [u for u in USERS if u in full]
    # ---- R1 reproduction
    n_rep = 0
    worst_bic = worst_ll = 0.0
    P("=== R1 reproduction (FULL, K on {2,3,4} by the production rule against fit.json) ===")
    for uid in users:
        u = load_user(root, uid)
        pk = full[uid]["per_k"]
        sel = S.select_offline(pk, OLD_RANGE)
        ok = sel == u["opa_k"]
        n_rep += int(ok)
        d_b = max(rel_diff(pk[str(k)]["bic"], u["opa_bic"][str(k)]) for k in OLD_RANGE if pk[str(k)].get("ok"))
        d_l = max(rel_diff(pk[str(k)]["ll"], u["opa_ll"][str(k)]) for k in OLD_RANGE if pk[str(k)].get("ok"))
        worst_bic, worst_ll = max(worst_bic, d_b), max(worst_ll, d_l)
        P(f"  {uid}: here K={sel} opa K={u['opa_k']} planted {u['planted_k']} | BIC here {[round(pk[str(k)]['bic'], 2) for k in OLD_RANGE]} opa {[round(u['opa_bic'][str(k)], 2) for k in OLD_RANGE]} | max rel diff BIC {d_b:.2e} ll {d_l:.2e}")
    lo, hi = S.wilson(n_rep, len(users))
    P(f"K reproduced (selected K equals the pack's K) in {n_rep} of {len(users)} users (Wilson {lo:.0%}-{hi:.0%}); largest relative difference of bic_by_k {worst_bic:.2e}, of loglik_by_k {worst_ll:.2e}"
      f" -> {'IDENTICAL' if max(worst_bic, worst_ll) <= EXACT else 'NOT identical'} (limit {EXACT:g}); K = 4 reproduced: {'YES' if n_rep >= 18 else 'NO'} (needs 18 of 20)")
    # ---- R2 widening
    P("")
    P("=== R2 the widening to K = 6 (FULL) ===")
    n_p = n_moves = n_cap = n_over_old = n_over_new = 0
    fall45 = fall56 = 0
    for tier in ("easy", "hard", "all"):
        sel = [uid for uid in users if tier == "all" or uid.startswith(tier)]
        p_users = [uid for uid in sel if S.pattern_p(full[uid]["per_k"])]
        moves = [uid for uid in sel if S.select_offline(full[uid]["per_k"], K_RANGE) != S.select_offline(full[uid]["per_k"], OLD_RANGE)]
        cap = [uid for uid in p_users if (S.select_offline(full[uid]["per_k"], K_RANGE) or 0) >= 5]
        sel_old = [S.select_offline(full[uid]["per_k"], OLD_RANGE) for uid in sel]
        sel_new = [S.select_offline(full[uid]["per_k"], K_RANGE) for uid in sel]
        f45 = sum(1 for uid in sel if full[uid]["per_k"]["5"].get("ok") and full[uid]["per_k"]["4"].get("ok") and full[uid]["per_k"]["5"]["bic"] < full[uid]["per_k"]["4"]["bic"])
        f56 = sum(1 for uid in sel if full[uid]["per_k"]["6"].get("ok") and full[uid]["per_k"]["5"].get("ok") and full[uid]["per_k"]["6"]["bic"] < full[uid]["per_k"]["5"]["bic"])
        P(f"  {tier} ({len(sel)} users): P {len(p_users)}; selected K on {{2,3,4}} {dict(sorted({k: sel_old.count(k) for k in set(sel_old)}.items(), key=lambda t: str(t[0])))}, on {{2..6}} {dict(sorted({k: sel_new.count(k) for k in set(sel_new)}.items(), key=lambda t: str(t[0])))}; "
          f"MOVES {len(moves)}; cap is the reason for {len(cap)} of {len(p_users)} P users -> {'the cap IS the reason' if p_users and len(cap) >= len(p_users) / 2 else 'the cap is NOT the reason'}; BIC(5) < BIC(4) in {f45}, BIC(6) < BIC(5) in {f56}")
    P("  per user: BIC by K 2..6 | loglik by K 2..6 | selected on {2,3,4} / {2..6}")
    for uid in users:
        pk = full[uid]["per_k"]
        P(f"   {uid} | " + " ".join(f"{pk[str(k)]['bic']:.0f}" if pk[str(k)].get("ok") else "none" for k in K_RANGE) + " | " + " ".join(f"{pk[str(k)]['ll']:.0f}" if pk[str(k)].get("ok") else "none" for k in K_RANGE)
          + f" | {S.select_offline(pk, OLD_RANGE)} {S.select_offline(pk, K_RANGE)}" + ("  P" if S.pattern_p(pk) else "")
          + " | collapsed " + "".join("C" if pk[str(k)].get("collapsed") else "." for k in K_RANGE) + " nconv " + "/".join(str(pk[str(k)].get("n_converged")) for k in K_RANGE))
    # medians by K
    P("  per K (median over the 20 users): K | n_params | median dBIC to K=2 | median dLL to K=2 | no converged restart")
    for k in K_RANGE:
        d_b = [full[u]["per_k"][str(k)]["bic"] - full[u]["per_k"]["2"]["bic"] for u in users if full[u]["per_k"][str(k)].get("ok") and full[u]["per_k"]["2"].get("ok")]
        d_l = [full[u]["per_k"][str(k)]["ll"] - full[u]["per_k"]["2"]["ll"] for u in users if full[u]["per_k"][str(k)].get("ok") and full[u]["per_k"]["2"].get("ok")]
        npar = next((full[u]["per_k"][str(k)]["n_params"] for u in users if full[u]["per_k"][str(k)].get("ok")), None)
        P(f"   {k} | {npar} | {S.median(d_b):+.1f} | {S.median(d_l):+.1f} | {sum(1 for u in users if not full[u]['per_k'][str(k)].get('ok'))} of {len(users)}")
    # ---- held-out (SPLIT)
    P("")
    P("=== R2 held-out one-step prediction by K (SPLIT: train rows 0..119, test rows 120..149) ===")
    su = [u for u in USERS if u in split]
    if su:
        agree = loss = 0
        losses = []
        P("  per user: BIC by K (train) | held-out by K | BIC choice on {2..6} / held-out best")
        for uid in su:
            pk = split[uid]["per_k"]
            b, h = S.select_offline(pk, K_RANGE), S.heldout_best(pk)
            agree += int(b == h)
            hv = {k: pk[str(k)]["heldout"] for k in K_RANGE if pk[str(k)].get("ok") and pk[str(k)].get("heldout_finite")}
            if b in hv and hv:
                losses.append(max(hv.values()) - hv[b])
            P(f"   {uid} | " + " ".join(f"{pk[str(k)]['bic']:.0f}" if pk[str(k)].get("ok") else "none" for k in K_RANGE) + " | " + " ".join(f"{pk[str(k)]['heldout']:.2f}" if pk[str(k)].get("heldout_finite") else "n/a" for k in K_RANGE) + f" | {b} / {h}")
        P(f"  BIC choice = held-out best K in {agree} of {len(su)} users; mean held-out loss of the BIC choice vs the held-out best {statistics.mean(losses) if losses else float('nan'):.3f} nats/day (median {statistics.median(losses) if losses else float('nan'):.3f})")
        for k in K_RANGE:
            hs = [split[u]["per_k"][str(k)]["heldout"] for u in su if split[u]["per_k"][str(k)].get("heldout_finite")]
            h2 = [split[u]["per_k"][str(k)]["heldout"] - split[u]["per_k"]["2"]["heldout"] for u in su if split[u]["per_k"][str(k)].get("heldout_finite") and split[u]["per_k"]["2"].get("heldout_finite")]
            P(f"   K={k}: median held-out {S.median(hs):.3f}; median difference to K=2 {S.median(h2):+.3f}; held-out best at K in {sum(1 for u in su if S.heldout_best(split[u]['per_k']) == k)} users; BIC min at K in {sum(1 for u in su if S.select_offline(split[u]['per_k'], K_RANGE) == k)} users")
    else:
        P("  SPLIT not run")
    # ---- R3 which regime is the extra state
    P("")
    P("=== R3 the extra state against the planted regimes (FULL, the K = 4 fit; development users: planted labels allowed) ===")
    for uid in users:
        u = load_user(root, uid)
        r4 = full[uid]["per_k"]["4"]
        if not r4.get("ok"):
            P(f"  {uid}: K = 4 not fitted")
            continue
        rep = split_report(u["regimes"], np.asarray(r4["states"]), 4)
        extra = (f"planted regime {rep['split_planted']} split into pieces, larger piece {rep['larger_piece_share']:.0%} of its days, smaller piece {rep['smaller_piece_days']} days, at most {rep['max_runs_per_segment']} run(s) per planted segment"
                 if "split_planted" in rep else "no planted regime is the majority of two fitted states")
        P(f"  {uid}: minimum purity {rep['purity_min']:.2f}; {extra}; effective days per fitted state {[round(x, 1) for x in r4['eff']]}; table (rows planted, columns fitted) {rep['table']}")
    if users:
        lines.extend(arm_section(root, full, recs))
    return "\n".join(lines) + "\n"


def main(argv: list) -> int:
    if len(argv) >= 4 and argv[1] == "run":
        root, out = argv[2], argv[3]
        args = argv[4:]
        workers, mode, users, arm = 2, "BOTH", USERS, "N"
        if "--workers" in args:
            workers = int(args[args.index("--workers") + 1])
        if "--mode" in args:
            mode = args[args.index("--mode") + 1]
        if "--arm" in args:
            arm = args[args.index("--arm") + 1]
            if arm not in ARMS:
                raise SystemExit(f"unknown arm {arm!r}")
        if "--users" in args:
            i = args.index("--users")
            users = [a for a in args[i + 1:] if not a.startswith("--")]
        modes = ("FULL", "SPLIT") if mode == "BOTH" else (mode,)
        run_jobs(make_jobs(root, modes, users, arm), out, workers)
        return 0
    if len(argv) == 5 and argv[1] == "identity":
        res = identity_check(argv[2], argv[3])
        Path(argv[4]).write_text(json.dumps(res, indent=1, sort_keys=True))
        print(json.dumps({u: {k: v for k, v in r.items() if k.startswith("equal") or k == "K"} for u, r in res.items()}, indent=1))
        return 0 if all(r.get("equal_bic") and r.get("equal_ll") and r.get("equal_K") for r in res.values()) else 1
    if len(argv) == 4 and argv[1] == "describe":
        text = describe_report(argv[2])
        Path(argv[3]).write_text(text)
        print(text)
        return 0
    if len(argv) == 5 and argv[1] == "pieces":
        text = pieces_report(argv[2], load_records(argv[3]))
        Path(argv[4]).write_text(text)
        print(text)
        return 0
    if len(argv) == 5 and argv[1] == "analyze":
        text = analyze(argv[2], load_records(argv[3]))
        Path(argv[4]).write_text(text)
        print(text)
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
