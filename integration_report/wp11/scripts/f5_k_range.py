"""WP11 F5: K selection at the top of the search range, diagnosis on the repository's own generator. Design and rule: tests/PREDECLARED_CRITERIA_WP11.md Part 1 (committed before any scored fit here).
Study use only; nothing in `backbone/` is changed. Development users 12001..12018 of the identity-stream generator (setting S0 and one-factor variations of it). The golden development pack is NOT read here.

  run      PYTHONPATH=. python3 integration_report/wp11/scripts/f5_k_range.py run OUT.jsonl CELL [CELL ...] [--workers 2]
           CELL = PLANTED_K:TRAIN_DAYS:ARM, e.g. 3:120:A  (18 users per cell: 12001..12006 hard, 12007..12012 medium, 12013..12018 easy)
  analyze  PYTHONPATH=. python3 integration_report/wp11/scripts/f5_k_range.py analyze FITS.jsonl OUT.txt

ARMS (one factor each against arm A, the pipeline as it is): B within-regime persistence ar 0; C missing cells left missing (marginalised per cell); D = B and C; E regime means drift 1.0 sd; G ar 0.8;
W weekly cycle (period 7 days, amplitude 0.7 within-regime sd, a random phase per feature); H heavy tails (scale mixture, Student t with 4 df, same sd); S skewed noise (log-normal, s = 0.6, same mean and sd);
L long dwells (log-mean ln 30, 10 to 70 days); X short dwells (log-mean ln 5, 2 to 10 days); LD = the L data fitted with Dmax 60.
One job = one user in one cell: the production restart loop (`fit_with_random_restarts`, 10 restarts, 100 iterations, Dmax 45 unless the arm says otherwise, seeds user + 1000 K + i, as `select_k_by_bic` with base seed = user)
for K = 2..6, BIC with the production n_obs, the held-out mean one-step log density of the 30 days after the train block (frozen parameters, forward filter over train + test), collapse and separation diagnostics."""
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

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "integration_report" / "wp10b" / "scripts"))
sys.path.insert(0, str(HERE))

K_RANGE = (2, 3, 4, 5, 6)
OLD_RANGE = (2, 3, 4)
N_TEST = 30
N_INIT, N_ITER, MAX_DURATION = 10, 100, 45
STRATUM_BOUNDS = {"hard": (0.4, 0.9), "medium": (0.9, 1.6), "easy": (1.6, 3.0)}
USERS = {"hard": range(12001, 12007), "medium": range(12007, 12013), "easy": range(12013, 12019)}
_BASE = dict(ar=0.4, nan_native=False, drift=0.0, weekly=0.0, tails=0.0, skew=0.0, dwell=None, dmax=MAX_DURATION)
ARMS = {"A": dict(_BASE), "B": {**_BASE, "ar": 0.0}, "C": {**_BASE, "nan_native": True}, "D": {**_BASE, "ar": 0.0, "nan_native": True}, "E": {**_BASE, "drift": 1.0}, "G": {**_BASE, "ar": 0.8},
        "W": {**_BASE, "weekly": 0.7}, "H": {**_BASE, "tails": 4.0}, "S": {**_BASE, "skew": 0.6},
        "L": {**_BASE, "dwell": dict(dwell_log_mean=float(np.log(30.0)), dwell_min=10, dwell_max=70)}, "X": {**_BASE, "dwell": dict(dwell_log_mean=float(np.log(5.0)), dwell_min=2, dwell_max=10)},
        "LD": {**_BASE, "dwell": dict(dwell_log_mean=float(np.log(30.0)), dwell_min=10, dwell_max=70), "dmax": 60}}
NECESSITY = {"B": "A", "C": "A", "D": "A", "LD": "L"}          # arm -> the arm it removes a factor from (same data otherwise)
SUFFICIENCY = ("E", "G", "W", "H", "S", "L", "X")              # factor switched on against arm A
P_MIN_USERS = 3                     # criteria: pattern "reproduced" at least 3 of 18
REMOVE_SHARE = 2.0 / 3.0            # criteria: a factor is a cause when turning it off removes P in at least two thirds of the users that show it
CRITERIA = ("bic", "bic_cells", "bic_legacy", "aic")           # offline alternatives (criteria Part 1)
MULTIPLIERS = (1.0, 1.25, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0)       # penalty multipliers scanned for the "how much heavier would the penalty have to be" number


def heavy_tail(r: np.ndarray, nu: float, rng) -> np.ndarray:
    """Scale mixture: standard-normal residuals r become Student t with nu degrees of freedom, rescaled to unit variance (nu > 2)."""
    chi2 = rng.chisquare(nu, size=r.shape)
    return r * np.sqrt(nu / chi2) / np.sqrt(nu / (nu - 2.0))


def lognormal_skew(r: np.ndarray, s: float) -> np.ndarray:
    """Log-normal transform with parameter s of standard-normal residuals, centred and scaled to mean 0 and variance 1 (skewness (e^(s^2) + 2) sqrt(e^(s^2) - 1))."""
    return (np.exp(s * r) - np.exp(s * s / 2.0)) / np.sqrt(np.exp(s * s) * (np.exp(s * s) - 1.0))


def weekly_cycle(n_days: int, user: int, n_features: int) -> np.ndarray:
    """Unit-amplitude sinusoid of period 7 days, a random phase per feature (stream [user, 7])."""
    phase = np.random.default_rng([user, 7]).uniform(0.0, 2.0 * np.pi, n_features)
    return np.sin(2.0 * np.pi * np.arange(n_days)[:, None] / 7.0 + phase)


# ------------------------------------------------------------------------------------------------- data
def make_data(job: dict) -> dict:
    """The model input the integration pipeline builds for days [0, t_train + 30) with the scaler of the TRAIN days only (as `dual_lib.user_data`); the arm's one change is applied to the generated stream first."""
    from data.synthetic_identity import IdentitySpec, generate_identity_stream
    arm = ARMS[job["arm"]]
    lo, hi = STRATUM_BOUNDS[job["stratum"]]
    t_train = int(job["t_train"])
    user = int(job["user"])
    n_days = t_train + N_TEST
    spec = IdentitySpec(n_regimes=int(job["planted_k"]), sep_lo=lo, sep_hi=hi, ar=arm["ar"], **(arm["dwell"] or {}))
    st = generate_identity_stream(user, n_days=n_days, spec=spec, drift_sd=arm["drift"])
    raw = st.X_obs.copy()
    wsd, means_t, F = st.truth["within_sd"], st.truth["means_t"], raw.shape[1]
    if arm["tails"] or arm["skew"] or arm["weekly"]:
        r = (st.X_full - means_t) / wsd                                                      # standardised residuals of the planted model
        if arm["tails"]:
            r = heavy_tail(r, float(arm["tails"]), np.random.default_rng([user, 8]))
        if arm["skew"]:
            r = lognormal_skew(r, float(arm["skew"]))
        full = means_t + wsd * r
        if arm["weekly"]:
            full = full + wsd * float(arm["weekly"]) * weekly_cycle(n_days, user, F)
        raw = np.where(np.isnan(raw), np.nan, full)
    mean = np.nanmean(raw[:t_train], axis=0)
    std = np.nanstd(raw[:t_train], axis=0)
    std = np.where(std > 0, std, 1.0)
    z = (raw - mean) / std
    day_missing = np.isnan(raw).all(axis=1)
    if not arm["nan_native"]:
        z = np.where(np.isnan(z), 0.0, z)
    z[day_missing] = np.nan
    return dict(X=z, t_train=t_train, day_missing=day_missing, labels=st.labels, sep=float(st.truth["user"]["sep"]))


# ------------------------------------------------------------------------------------------------- one fit
def fit_one_k(X_train: np.ndarray, X_all: np.ndarray, t_train: int, day_missing: np.ndarray, K: int, user: int, n_init: int = N_INIT, n_iter: int = N_ITER, bypass: bool = False,
              max_duration: int = MAX_DURATION, with_states: bool = False) -> dict:
    """Production restart loop for one K, then the scores. `ok` False = no restart converged (production gives that candidate BIC = inf and skips it). n_init, n_iter, bypass: production values by default; a test passes small ones."""
    import dual_lib as D
    from backbone.hssm.fitting import fit_with_random_restarts
    from backbone.hssm.gating import count_present_sessions
    from backbone.hssm.k_adequacy import pairwise_separation
    t0 = time.time()
    rec = dict(k=int(K), ok=False)
    try:
        model, run_log = fit_with_random_restarts(X_train, n_regimes=K, n_features=X_train.shape[1], n_init=n_init, n_iter=n_iter, max_duration=max_duration, base_seed=int(user) + K * 1000,
                                                  verbose=False, bypass_init_gate=bypass)
    except Exception as exc:                                       # FittingConvergenceError in production; recorded, never hidden
        rec.update(error=f"{type(exc).__name__}: {exc}"[:160], n_converged=0, seconds=round(time.time() - t0, 2))
        return rec
    n_conv = int(sum(1 for r in run_log if r["converged"]))
    n_obs = count_present_sessions(X_train) if count_present_sessions(X_train) > 0 else X_train.shape[0]
    cr = model.collapse_report_
    lp = D.baseline_increments(model, X_all)
    held, n_days, finite = D.test_mean(lp, t_train, day_missing)
    sep, _ = pairwise_separation(np.asarray(model.mu), np.asarray(model.var))
    rec.update(ok=True, bic=float(model.bic(n_observations=n_obs)), ll=float(model.log_likelihood_), n_params=int(model.n_params()), n_obs=int(n_obs), n_cells=int((~np.isnan(X_train)).sum()),
               n_converged=n_conv, min_eff=float(cr["min_effective_days"]), collapsed=bool(cr["collapsed"]), n_var_floor=int(cr["n_variance_at_floor"]), min_sep=float(sep), heldout=held,
               n_test_days=int(n_days), heldout_finite=bool(finite), eff=[float(x) for x in cr["effective_days"]], seconds=round(time.time() - t0, 2))
    if with_states:                                                   # Part 3a: the per-day state of the training rows (posterior argmax), read after every stored number
        post, _, _ = model._forward_backward(X_train)
        rec["states"] = [int(x) for x in np.argmax(post, axis=1)]
        rec["dwell_mean"] = [float(x) for x in np.exp(np.asarray(model.dur_mu) + np.asarray(model.dur_sigma) ** 2 / 2)]
    return rec


def fit_job(job: dict) -> dict:
    logging.disable(logging.CRITICAL)
    import dual_lib as D
    t0 = time.time()
    rec = dict(job=job, ok=False)
    try:
        with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            warnings.simplefilter("ignore")
            d = make_data(job)
            X, t_train = d["X"], d["t_train"]
            tf = job.get("tf")                                             # Part 3a: "DW" = the label-free prototype DW1, estimated on the training rows only
            tau = None
            if tf in ("DW", "B1", "B1TF", "B1RS", "B1PI"):
                from f5_dw import diff_whiten
                X = diff_whiten(X, fit_rows=np.arange(len(X)) < t_train)[0]
                if tf != "DW":                                             # Part 3b/3d: time scale from the training rows only
                    import f5_b1 as B
                    tau = B.persistence_tau(X[:t_train])
            elif tf is not None:
                raise ValueError(f"unknown transform {tf!r}")
            new = "tf" in job or job.get("states")                          # Part 3a jobs store states and the planted labels of the training rows
            dmax = int(ARMS[job["arm"]]["dmax"])
            per_k = {}
            for K in K_RANGE:
                if tau is not None:
                    dwell = B.mean_dwell(tau, K, dmax)                       # (not `D`: that name is dual_lib in this function)
                    n_init_k = N_INIT
                    if tf == "B1":
                        cls = B.fixed_dwell_class(dwell)
                    else:                                                    # Part 3d candidates
                        import f5_hq as HQ
                        if tf == "B1PI":
                            n_init_k = N_INIT + 1
                            cls = HQ.pi_class(dwell, X[:t_train], special_seed=int(job["user"]) + K * 1000 + N_INIT)
                        else:
                            cls = HQ.full_cov_class(dwell, tf[2:])
                    with B.model_class(cls):
                        per_k[str(K)] = fit_one_k(X[:t_train], X, t_train, d["day_missing"], K, int(job["user"]), n_init=n_init_k, max_duration=dmax, with_states=bool(new))
                    per_k[str(K)].update(b1_applied=True, b1_tau=tau, b1_dwell=dwell)
                else:
                    per_k[str(K)] = fit_one_k(X[:t_train], X, t_train, d["day_missing"], K, int(job["user"]), max_duration=dmax, with_states=bool(new))
                    if tf != "DW":
                        per_k[str(K)].update(b1_applied=False, b1_tau=None)
            single = None
            if not ARMS[job["arm"]]["nan_native"]:
                lp1 = D.gaussian_increments(X[:t_train], X[t_train:])
                keep = ~d["day_missing"][t_train:]
                single = float(np.nanmean(lp1[keep])) if keep.any() else None
        rec.update(ok=True, per_k=per_k, single_gaussian=single, sep=d["sep"])
        if new:
            rec["labels_train"] = [int(x) for x in np.asarray(d["labels"])[:t_train]]
    except Exception as exc:
        rec.update(error=f"{type(exc).__name__}: {exc}"[:200])
    rec["seconds"] = round(time.time() - t0, 2)
    return rec


def jobs_for_cell(cell: str) -> list:
    """cell = planted:t_train:arm[:tf]; tf "DW" (Part 3a) adds the DW1 transform; tf "S" = baseline that stores states (new Part 3a baseline cells)."""
    parts = cell.split(":")
    planted, t_train, arm = parts[:3]
    assert arm in ARMS, arm
    extra = {}
    if len(parts) == 4:
        extra = {"tf": parts[3]} if parts[3] in ("DW", "B1", "B1TF", "B1RS", "B1PI") else {"states": True} if parts[3] == "S" else None
        assert extra is not None, parts[3]
    return [dict(user=u, stratum=s, planted_k=int(planted), t_train=int(t_train), arm=arm, n_init=N_INIT, n_iter=N_ITER, **extra) for s, us in USERS.items() for u in us]


def job_key(job: dict) -> str:
    return json.dumps(job, sort_keys=True)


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
            print(i, "/", len(todo), j["user"], j["stratum"], f"K{j['planted_k']}", f"T{j['t_train']}", j["arm"], "ok" if rec["ok"] else rec.get("error"), rec["seconds"], "s", f"{time.time() - t0:.0f}s elapsed", flush=True)


# ------------------------------------------------------------------------------------------------- selection (production rule, offline)
def crit_value(r: dict, crit: str, mult: float = 1.0) -> float:
    """The value minimised: production BIC, or one of the declared offline alternatives. `mult` scales the penalty part only (criteria: how much heavier would the penalty have to be)."""
    k, ll, npar = r["k"], r["ll"], r["n_params"]
    if crit == "bic":
        if mult == 1.0 and "bic" in r:
            return float(r["bic"])                                              # exactly the production value (`model.bic`)
        return -2.0 * ll + mult * npar * math.log(max(r["n_obs"], 1))
    if crit == "bic_cells":
        return -2.0 * ll + mult * npar * math.log(max(r["n_cells"], 1))
    if crit == "bic_legacy":
        return -2.0 * ll + mult * (npar + k) * math.log(max(r["n_obs"], 1))        # the legacy transition count K(K-1) instead of K(K-2)
    if crit == "aic":
        return -2.0 * ll + mult * 2.0 * npar
    raise ValueError(crit)


def select_offline(per_k: dict, ks, crit: str = "bic", mult: float = 1.0) -> int | None:
    """The production rule of `select_k_by_bic` on the stored per-K fits: a candidate with no converged restart is skipped (BIC inf); the lowest value among candidates that are not collapsed wins; if every
    candidate is collapsed the lowest value among them wins. None when no candidate converged."""
    healthy, degraded = [], []
    for k in ks:
        r = per_k[str(k)]
        if not r.get("ok"):
            continue
        (degraded if r["collapsed"] else healthy).append((crit_value(r, crit, mult), k))
    pool = healthy or degraded
    return min(pool)[1] if pool else None


def pattern_p(per_k: dict) -> bool:
    """P: BIC(2) > BIC(3) > BIC(4) strictly and the selected K on {2, 3, 4} is 4."""
    if not all(per_k[str(k)].get("ok") for k in OLD_RANGE):
        return False
    b = [per_k[str(k)]["bic"] for k in OLD_RANGE]
    return bool(b[0] > b[1] > b[2] and select_offline(per_k, OLD_RANGE) == 4)


def heldout_best(per_k: dict, ks=K_RANGE) -> int | None:
    pool = [(per_k[str(k)]["heldout"], k) for k in ks if per_k[str(k)].get("ok") and per_k[str(k)].get("heldout_finite")]
    return max(pool)[1] if pool else None


def multiplier_needed(per_k: dict, planted: int, exact: bool = False) -> float | None:
    """Smallest scanned penalty multiplier at which the BIC selection on {2..6} is not above the planted K (exact: equal to it). None when no scanned multiplier does it."""
    for m in MULTIPLIERS:
        s = select_offline(per_k, K_RANGE, "bic", m)
        if s is not None and (s == planted if exact else s <= planted):
            return m
    return None


def wilson(k: int, n: int, z: float = 1.96) -> tuple:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def cell_of(rec: dict) -> tuple:
    j = rec["job"]
    return (j["planted_k"], j["t_train"], j["arm"])


def cell_summary(recs: list) -> dict:
    """Counts of the criteria's definitions for one cell (all users of the cell)."""
    n = len(recs)
    out = dict(n=n, sel_old={}, sel_new={}, P=0, moves=0, cap_reason=0, over_old=0, over_new=0, under_new=0, agree_heldout=0, n_heldout=0, heldout_loss=[], P_users=[], by_crit={}, mult_over=[], mult_exact=[])
    pk = recs[0]["job"]["planted_k"]
    for r in recs:
        pk_ = r["per_k"]
        so, sn = select_offline(pk_, OLD_RANGE), select_offline(pk_, K_RANGE)
        out["sel_old"][so] = out["sel_old"].get(so, 0) + 1
        out["sel_new"][sn] = out["sel_new"].get(sn, 0) + 1
        out["over_old"] += int(so is not None and so > pk)
        out["over_new"] += int(sn is not None and sn > pk)
        out["under_new"] += int(sn is not None and sn < pk)
        if so != sn:
            out["moves"] += 1
        isp = pattern_p(pk_)
        if isp:
            out["P"] += 1
            out["P_users"].append(r["job"]["user"])
            out["cap_reason"] += int(sn in (5, 6))
            out["mult_over"].append(multiplier_needed(pk_, pk))
            out["mult_exact"].append(multiplier_needed(pk_, pk, exact=True))
        for c in CRITERIA:
            s = select_offline(pk_, K_RANGE, c)
            d = out["by_crit"].setdefault(c, dict(over=0, under=0, equal=0, P_over=0))
            d["over"] += int(s is not None and s > pk)
            d["under"] += int(s is not None and s < pk)
            d["equal"] += int(s == pk)
            d["P_over"] += int(isp and s is not None and s > pk)
        hb = heldout_best(pk_)
        d = out["by_crit"].setdefault("heldout", dict(over=0, under=0, equal=0, P_over=0))
        d["over"] += int(hb is not None and hb > pk)
        d["under"] += int(hb is not None and hb < pk)
        d["equal"] += int(hb == pk)
        d["P_over"] += int(isp and hb is not None and hb > pk)
        if hb is not None and sn is not None and pk_[str(sn)].get("heldout_finite"):
            out["n_heldout"] += 1
            out["agree_heldout"] += int(hb == sn)
            out["heldout_loss"].append(pk_[str(hb)]["heldout"] - pk_[str(sn)]["heldout"])
    return out


def median(xs):
    xs = [x for x in xs if x is not None and np.isfinite(x)]
    return statistics.median(xs) if xs else float("nan")


def per_k_table(recs: list) -> list:
    """Per K: median BIC and loglik relative to K = 2 (a per-user difference), median held-out score and its difference to K = 2, share of users whose BIC / held-out minimum (maximum) is at K, share not converged."""
    rows = []
    n = len(recs)
    for k in K_RANGE:
        d_bic, d_ll, held, d_held, nonconv = [], [], [], [], 0
        for r in recs:
            a, b = r["per_k"]["2"], r["per_k"][str(k)]
            if not b.get("ok"):
                nonconv += 1
                continue
            if a.get("ok"):
                d_bic.append(b["bic"] - a["bic"])
                d_ll.append(b["ll"] - a["ll"])
                if a.get("heldout_finite") and b.get("heldout_finite"):
                    d_held.append(b["heldout"] - a["heldout"])
            if b.get("heldout_finite"):
                held.append(b["heldout"])
        rows.append(dict(k=k, med_dbic=median(d_bic), med_dll=median(d_ll), med_heldout=median(held), med_dheld=median(d_held), nonconv=nonconv, n=n,
                         n_params=next((r["per_k"][str(k)]["n_params"] for r in recs if r["per_k"][str(k)].get("ok")), None),
                         min_bic_share=sum(1 for r in recs if select_offline(r["per_k"], K_RANGE) == k) / n, max_held_share=sum(1 for r in recs if heldout_best(r["per_k"]) == k) / n))
    return rows


EXPLANATIONS = {"(a) a within-regime drift or weekly cycle": ("E", "W"), "(b) non-Gaussian emissions (heavy tails, skew)": ("H", "S"), "(c) the duration structure": ("L", "X")}


def arm_reading(arm_recs: list, base_recs: list) -> str:
    """Criteria Part 1c, clarification 4: SUPPORTED / REFUTED / INCONCLUSIVE for one factor arm against arm A of the same planted K and length (planted K = 3)."""
    pa = sum(pattern_p(r["per_k"]) for r in base_recs)
    pb = sum(pattern_p(r["per_k"]) for r in arm_recs)
    over_a = sum(1 for r in base_recs if (select_offline(r["per_k"], K_RANGE) or 0) > r["job"]["planted_k"])
    over_b = sum(1 for r in arm_recs if (select_offline(r["per_k"], K_RANGE) or 0) > r["job"]["planted_k"])
    if pb >= P_MIN_USERS and pa <= 2:
        return "SUPPORTED"
    if pb <= 2 and over_b <= over_a + 2:
        return "REFUTED"
    return "INCONCLUSIVE"


def explanation_reading(arm_readings: dict) -> str:
    """Clarification 4: SUPPORTED when any arm run is SUPPORTED; REFUTED (at the declared strength) when every arm run is REFUTED; otherwise INCONCLUSIVE; NOT RUN when no arm was run."""
    if not arm_readings:
        return "NOT RUN"
    vals = list(arm_readings.values())
    if "SUPPORTED" in vals:
        return "SUPPORTED"
    if all(v == "REFUTED" for v in vals):
        return "REFUTED at the declared strength"
    return "INCONCLUSIVE"


def penalty_cell_reading(cell_recs: list, base_recs: list) -> str:
    """Clarification 5 for one planted-K = 3 cell: SUPPORTED / REFUTED / INCONCLUSIVE / UNTESTED (fewer than 3 users that are P)."""
    p_users = [r for r in cell_recs if pattern_p(r["per_k"])]
    if len(p_users) < P_MIN_USERS:
        return "UNTESTED"
    planted = cell_recs[0]["job"]["planted_k"]
    over = {c: sum(1 for r in p_users if (select_offline(r["per_k"], K_RANGE, c) or 0) > planted) for c in ("bic_cells", "bic_legacy")}
    under_base = sum(1 for r in base_recs if (select_offline(r["per_k"], K_RANGE) or 99) < planted)
    for c in ("bic_cells", "bic_legacy"):
        under_c = sum(1 for r in base_recs if (select_offline(r["per_k"], K_RANGE, c) or 99) < planted)
        if over[c] <= len(p_users) / 3.0 and under_c <= under_base + 2:
            return "SUPPORTED"
    needed = [multiplier_needed(r["per_k"], planted, exact=True) for r in p_users]
    needed = sorted(math.inf if m is None else m for m in needed)
    n = len(needed)
    med = needed[n // 2] if n % 2 else (needed[n // 2 - 1] + needed[n // 2]) / 2.0
    if med > 4.0:
        return "REFUTED"
    return "INCONCLUSIVE"


def penalty_explanation_reading(cell_readings: dict) -> str:
    """Clarification 5: SUPPORTED when any cell is, REFUTED when every cell with a case is, UNTESTED when no cell has a case, otherwise INCONCLUSIVE."""
    vals = [v for v in cell_readings.values() if v != "UNTESTED"]
    if not vals:
        return "UNTESTED"
    if "SUPPORTED" in vals:
        return "SUPPORTED"
    if all(v == "REFUTED" for v in vals):
        return "REFUTED"
    return "INCONCLUSIVE"


def analyze(recs: list) -> tuple:
    recs = [r for r in recs if r.get("ok")]
    cells: dict = {}
    for r in recs:
        cells.setdefault(cell_of(r), []).append(r)
    lines: list = []

    def P(*a):
        lines.append(" ".join(str(x) for x in a))

    summ = {}
    P("WP11 F5 ANALYSIS (criteria Part 1). Development users 12001..12018 of the repository's generator; production restart loop; K = 2..6; BIC as production (n_obs = days with at least half the features present).")
    P("Definitions: P = BIC(2) > BIC(3) > BIC(4) and selected K on {2,3,4} is 4; MOVES = selected K on {2..6} differs from that on {2,3,4}; cap is the reason for a P user = selected K on {2..6} is 5 or 6.")
    for cell in sorted(cells):
        rs = cells[cell]
        s = cell_summary(rs)
        summ[cell] = s
        planted, t_train, arm = cell
        P(f"\n=== cell planted K = {planted}, train days {t_train}, arm {arm} ({ARMS[arm]}); {s['n']} users ===")
        P(f"selected K on {{2,3,4}}: {dict(sorted(s['sel_old'].items(), key=lambda kv: (kv[0] is None, kv[0])))}   on {{2..6}}: {dict(sorted(s['sel_new'].items(), key=lambda kv: (kv[0] is None, kv[0])))}")
        lo, hi = wilson(s["P"], s["n"])
        P(f"P (pattern) users: {s['P']} of {s['n']} (Wilson {lo:.0%}-{hi:.0%}) {'REPRODUCED' if s['P'] >= P_MIN_USERS else 'not reproduced'}; users {s['P_users']}")
        P(f"MOVES (selected K changes when the range is widened to 6): {s['moves']} of {s['n']}")
        if s["P"]:
            P(f"cap is the reason (P users that select 5 or 6 on {{2..6}}): {s['cap_reason']} of {s['P']} -> the cap {'IS' if s['cap_reason'] * 2 >= s['P'] else 'IS NOT'} the reason for this cell")
            P(f"penalty multiplier at which the BIC selection on {{2..6}} is not above the planted K, P users: {s['mult_over']}; equal to the planted K: {s['mult_exact']} (None = none of {MULTIPLIERS} does it)")
        P(f"over-selection vs planted K = {planted}: on {{2,3,4}} {s['over_old']} of {s['n']}; on {{2..6}} {s['over_new']} of {s['n']}; under-selection on {{2..6}}: {s['under_new']} of {s['n']}")
        P("selection on {2..6} by criterion (over / equal / under the planted K; of the P users still over): " + "; ".join(
            f"{c} {d['over']}/{d['equal']}/{d['under']} (P still over {d['P_over']})" for c, d in s["by_crit"].items()))
        if s["n_heldout"]:
            P(f"BIC choice (2..6) = held-out-best K in {s['agree_heldout']} of {s['n_heldout']}; mean held-out loss of the BIC choice vs the held-out best: {np.mean(s['heldout_loss']):.4f} nats/day (median {np.median(s['heldout_loss']):.4f})")
        P("per K (medians over the cell; dBIC, dLL, dHeld are per-user differences to K = 2): K | n_params | median dBIC | median dLL | median held-out | median dHeld | BIC-min share | held-out-max share | no restart converged")
        for row in per_k_table(rs):
            P(f"  {row['k']} | {row['n_params']} | {row['med_dbic']:+.1f} | {row['med_dll']:+.1f} | {row['med_heldout']:+.4f} | {row['med_dheld']:+.4f} | {row['min_bic_share']:.0%} | {row['max_held_share']:.0%} | {row['nonconv']} of {row['n']}")
        singles = [r["single_gaussian"] for r in rs if r.get("single_gaussian") is not None]
        if singles:
            P(f"  single Gaussian (K = 1 comparator, full covariance), median held-out: {median(singles):+.4f}")
        for stratum in ("hard", "medium", "easy"):
            sub = [r for r in rs if r["job"]["stratum"] == stratum]
            so = [select_offline(r["per_k"], OLD_RANGE) for r in sub]
            sn = [select_offline(r["per_k"], K_RANGE) for r in sub]
            P(f"  {stratum}: selected on {{2,3,4}} {sorted(so, key=lambda x: (x is None, x))}; on {{2..6}} {sorted(sn, key=lambda x: (x is None, x))}; P {sum(pattern_p(r['per_k']) for r in sub)} of {len(sub)}")
        pu = [r for r in rs if pattern_p(r["per_k"])]
        if pu:
            P("  P users, per-K diagnostics (median over the P users): K | min effective days | collapsed | regime-mean separation (pooled sd) | variances at floor")
            for k in K_RANGE:
                ok = [r["per_k"][str(k)] for r in pu if r["per_k"][str(k)].get("ok")]
                if ok:
                    P(f"   {k} | {median([x['min_eff'] for x in ok]):.1f} | {sum(x['collapsed'] for x in ok)} of {len(ok)} | {median([x['min_sep'] for x in ok]):.2f} | {median([x['n_var_floor'] for x in ok]):.0f}")
        P("  per user: user stratum | BIC by K 2..6 | held-out by K 2..6 | sel(2-4) sel(2-6) heldout-best")
        for r in sorted(rs, key=lambda r: r["job"]["user"]):
            pk = r["per_k"]
            bics = " ".join(f"{pk[str(k)]['bic']:.0f}" if pk[str(k)].get("ok") else "inf" for k in K_RANGE)
            hs = " ".join(f"{pk[str(k)]['heldout']:+.3f}" if pk[str(k)].get("ok") and pk[str(k)].get("heldout_finite") else "NA" for k in K_RANGE)
            P(f"   {r['job']['user']} {r['job']['stratum']:6s} | {bics} | {hs} | {select_offline(pk, OLD_RANGE)} {select_offline(pk, K_RANGE)} {heldout_best(pk)}{'  P' if pattern_p(pk) else ''}")
    # ---- causes (criteria, one factor against its reference arm, same users)
    causes = []
    for (planted, t_train, arm), rs in sorted(cells.items()):
        if arm == "A":
            continue
        ref_arm = NECESSITY.get(arm, "A")
        base = cells.get((planted, t_train, ref_arm))
        if not base:
            continue
        pa = {r["job"]["user"] for r in base if pattern_p(r["per_k"])}
        pb = {r["job"]["user"] for r in rs if pattern_p(r["per_k"])}
        if arm in NECESSITY:
            still = len(pa & pb)
            removed = len(pa) - still
            verdict = "a cause (necessity)" if pa and removed >= REMOVE_SHARE * len(pa) and len(pa) >= P_MIN_USERS else "UNKNOWN (not shown to be a cause)"
            causes.append((planted, t_train, arm, f"P in arm {ref_arm} {len(pa)} users; of these still P in arm {arm}: {still}; removed {removed}; P in arm {arm} overall {len(pb)}", verdict))
        elif arm in SUFFICIENCY:
            verdict = "a cause (sufficiency)" if len(pb) >= P_MIN_USERS and len(pa) <= 2 else "UNKNOWN (not shown to be a cause)"
            causes.append((planted, t_train, arm, f"P in arm A {len(pa)} users; P in arm {arm} {len(pb)}", verdict))
    if causes:
        P("\n=== causes (criteria Part 1; one factor against its reference arm; same users, planted K and length) ===")
        for c in causes:
            P(f"planted K {c[0]}, train days {c[1]}, arm {c[2]} ({ARMS[c[2]]}): {c[3]} -> {c[4]}")
    # ---- the four explanations (criteria Part 1, 1c): planted K = 3 cells only
    readings = {}
    for name, arms in EXPLANATIONS.items():
        per_arm = {}
        for arm in arms:
            arm_cell, base = cells.get((3, 120, arm)), cells.get((3, 120, "A"))
            if arm_cell and base:
                per_arm[arm] = arm_reading(arm_cell, base)
        readings[name] = dict(arms=per_arm, reading=explanation_reading(per_arm))
    pen = {}
    for (planted, t_train, arm), rs in sorted(cells.items()):
        if planted == 3:
            base = cells.get((3, t_train, "A"))
            if base:
                pen[f"{t_train}:{arm}"] = penalty_cell_reading(rs, base)
    readings["(d) the BIC penalty itself"] = dict(arms=pen, reading=penalty_explanation_reading(pen))
    P("\n=== readings of the four explanations (criteria Part 1, 1b, 1c; planted K = 3 cells; the cells with planted K = 4 and 5 are controls and give no cause statement) ===")
    for name, v in readings.items():
        P(f"{name}: {v['reading']}   (per arm/cell: {v['arms']})")
    return "\n".join(lines) + "\n", dict(readings=readings, cells={str(k): {kk: vv for kk, vv in v.items() if kk != "heldout_loss"} for k, v in summ.items()}, causes=causes)


def main(argv: list) -> int:
    if len(argv) >= 4 and argv[1] == "run":
        workers = 2
        args = argv[2:]
        if "--workers" in args:
            i = args.index("--workers")
            workers = int(args[i + 1])
            args = args[:i] + args[i + 2:]
        jobs = [j for cell in args[1:] for j in jobs_for_cell(cell)]
        run_jobs(jobs, args[0], workers)
        return 0
    if len(argv) == 4 and argv[1] == "analyze":
        text, js = analyze(load_records(argv[2]))
        Path(argv[3]).write_text(text)
        Path(argv[3]).with_suffix(".json").write_text(json.dumps(js, indent=1, default=str))
        print(text)
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
