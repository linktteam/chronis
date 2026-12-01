"""WP11 F5 H2 validation on my own generator (criteria Part 3f). usage:
   python f5_h2_study.py run OUT.jsonl [--methods C1,H2,H2S,N,B1] [--cells i,ii2,ii3,ii4,iii,iv] [--workers 2]
   python f5_h2_study.py eval OUT.jsonl REPORT.txt [JSON]
Cells (development users 12001..12018; hard 12001-6, medium 12007-12, easy 12013-18 by separation 0.5-0.8, 0.8-1.3, 1.3-2.0; 150 days, the first 120 fitted, the last 30 held out):
  i    unequal dwells (lognormal means 24, 12, 8 days, log-sd 0.3, clipped 7..45), ordered cycle 0 -> 1 -> 2 -> 0, K = 3
  ii2/ii3/ii4  equal dwells (mean 14, log-sd 0.35, clipped 7..45), random order, K = 2, 3, 4
  iii  the HETERO spec of Part 3e with the dwells and order of ii, K = 3
  iv   ii at K = 3 plus, inside phases of at least 20 days, one inserted stretch of 3..6 days of another regime per 30 days
Planted labels are drawn by this study (lognormal "mean" = the arithmetic mean: log-mean = log(m) - s^2 / 2; the first phase is left-censored at a uniform point of its drawn length)
and passed to the generator's additive `labels=` option. Label-free fits; the labels only score. Resumable."""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import logging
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

N_DAYS, T_TRAIN = 150, 120
K_RANGE = (2, 3, 4, 5, 6)
N_INIT, N_ITER, DMAX = 10, 100, 45
STRATUM_SEP = {"hard": (0.5, 0.8), "medium": (0.8, 1.3), "easy": (1.3, 2.0)}
USERS = {"hard": range(12001, 12007), "medium": range(12007, 12013), "easy": range(12013, 12019)}
CELLS = ("i", "ii2", "ii3", "ii4", "iii", "iv")
PLANTED_K = {"i": 3, "ii2": 2, "ii3": 3, "ii4": 4, "iii": 3, "iv": 3}
CELL_SEED = {"i": 1, "ii2": 2, "ii3": 3, "ii4": 4, "iii": 5, "iv": 6}
CYCLE_MEANS, CYCLE_LOGSD = (24.0, 12.0, 8.0), 0.3
EQ_MEAN, EQ_LOGSD = 14.0, 0.35
CLIP = (7, 45)
STRETCH_LEN, STRETCH_BLOCK, STRETCH_HOST_MIN, STRETCH_MARGIN = (3, 6), 30, 20, 3
METHODS = ("C1", "H2", "H2S", "N", "B1")
INFO_CELLS = ("ii3", "iii")                    # N and B1 only here (information measure (b), time box)


# ---------------------------------------------------------------- planted labels
def _dwell(rng, mean: float, logsd: float) -> int:
    return int(np.clip(round(rng.lognormal(np.log(mean) - logsd ** 2 / 2, logsd)), *CLIP))


def planted_labels(cell: str, user: int) -> tuple:
    """(labels over N_DAYS, inserted stretches [(start, length, regime, host)]); my own random stream, seeded by (user, cell)."""
    rng = np.random.default_rng([int(user), CELL_SEED[cell], 3])
    K = PLANTED_K[cell]
    cyc = cell == "i"
    cur = int(rng.integers(0, K))
    lab, first = [], True
    while len(lab) < N_DAYS:
        d = _dwell(rng, CYCLE_MEANS[cur], CYCLE_LOGSD) if cyc else _dwell(rng, EQ_MEAN, EQ_LOGSD)
        if first:
            d = int(rng.integers(1, d + 1))                                   # left-censored first phase
            first = False
        lab += [cur] * d
        cur = (cur + 1) % K if cyc else int(rng.choice([k for k in range(K) if k != cur]))
    lab = np.array(lab[:N_DAYS], dtype=int)
    stretches = []
    if cell == "iv":
        base = lab.copy()
        starts = np.r_[0, np.flatnonzero(np.diff(base)) + 1]
        ends = np.r_[starts[1:], N_DAYS]
        for b in range(N_DAYS // STRETCH_BLOCK):
            L = int(rng.integers(STRETCH_LEN[0], STRETCH_LEN[1] + 1))
            lo_b, hi_b = b * STRETCH_BLOCK, (b + 1) * STRETCH_BLOCK
            cand = [s for s0, e0 in zip(starts, ends) if e0 - s0 >= STRETCH_HOST_MIN
                    for s in range(max(lo_b, s0 + STRETCH_MARGIN), min(hi_b, e0 - STRETCH_MARGIN) - L + 1)]
            if not cand:
                continue
            s = int(cand[int(rng.integers(0, len(cand)))])
            host = int(base[s])
            r = int(rng.choice([k for k in range(K) if k != host]))
            lab[s:s + L] = r
            stretches.append((s, L, r, host))
    return lab, stretches


def make_data(cell: str, user: int, stratum: str) -> dict:
    """As `f5_k_range.make_data`: scaler from the TRAIN days, a missing single feature 0, a missing day a NaN row."""
    from data.synthetic_identity import IdentitySpec, generate_identity_stream
    lo, hi = STRATUM_SEP[stratum]
    K = PLANTED_K[cell]
    if cell == "iii":
        spec = IdentitySpec(n_regimes=K, sep_lo=lo, sep_hi=hi, sd_log_loading=0.8, sd_log_noise=0.5, offset_sd=1.0, ar=0.0)
    else:
        spec = IdentitySpec(n_regimes=K, sep_lo=lo, sep_hi=hi)
    labels, stretches = planted_labels(cell, user)
    st = generate_identity_stream(int(user), n_days=N_DAYS, spec=spec, labels=labels)
    raw = st.X_obs.copy()
    mean = np.nanmean(raw[:T_TRAIN], axis=0)
    std = np.nanstd(raw[:T_TRAIN], axis=0)
    std = np.where(std > 0, std, 1.0)
    z = (raw - mean) / std
    day_missing = np.isnan(raw).all(axis=1)
    z = np.where(np.isnan(z), 0.0, z)
    z[day_missing] = np.nan
    true_means = np.asarray(st.truth["user"]["means"], float) if "means" in st.truth.get("user", {}) else None
    return dict(X=z, day_missing=day_missing, labels=np.asarray(st.labels, int), stretches=stretches, sep=float(st.truth["user"]["sep"]), ar=float(spec.ar), hetero=cell == "iii",
                means_t=np.asarray(st.truth["means_t"], float), within_sd=np.asarray(st.truth["within_sd"], float), scale=(mean, std), true_means=true_means)


# ---------------------------------------------------------------- fits
def posterior_entropy(regime_post: np.ndarray, present: np.ndarray) -> float:
    g = np.clip(regime_post[present], 1e-300, 1.0)
    return float(-(regime_post[present] * np.log(g)).sum())


def fit_h2_k(Y: np.ndarray, day_missing: np.ndarray, K: int, user: int, d_center: float, alpha: float, n_init: int = N_INIT, n_iter: int = N_ITER) -> dict:
    """One H2 fit (production restart loop with the H2 class), then: BIC and log-likelihood (read first), the day posterior entropy (ICL), the phase layer,
    the daily layer and the held-out increments of the last rows, all on the fitted parameters."""
    import dual_lib as D
    import f5_h2 as H
    from backbone.hssm.fitting import fit_with_random_restarts
    from backbone.hssm.gating import count_present_sessions
    t0 = time.time()
    rec = dict(k=int(K), ok=False, d_center=float(d_center))
    Ytr = Y[:T_TRAIN]
    try:
        model, log = fit_with_random_restarts(Ytr, n_regimes=K, n_features=Y.shape[1], n_init=n_init, n_iter=n_iter, max_duration=H.DMAX_H2, base_seed=int(user) + K * 1000,
                                              verbose=False, model_cls=H.h2_class(d_center, alpha))
    except Exception as exc:
        rec.update(error=f"{type(exc).__name__}: {exc}"[:160], n_converged=0, seconds=round(time.time() - t0, 2))
        return rec
    n_obs = count_present_sessions(Ytr) if count_present_sessions(Ytr) > 0 else Ytr.shape[0]
    bic, ll, npar = float(model.bic(n_observations=n_obs)), float(model.log_likelihood_), int(model.n_params())
    present = ~np.isnan(Ytr).all(axis=1)
    post, _, _ = model._forward_backward(Ytr)
    ent = posterior_entropy(post, present)
    phase = model.phase_states(Ytr)
    daily = model.filtered_states(Ytr)
    with np.errstate(invalid="ignore", divide="ignore"):
        from scipy.special import logsumexp
        alpha_all = model._forward(Y)[3]
        lse = logsumexp(alpha_all.reshape(len(Y), -1), axis=1)
    lp = np.diff(np.concatenate([[0.0], lse]))
    held, n_days, finite = D.test_mean(lp, T_TRAIN, day_missing)
    dwell = (np.exp(model._duration_logpmf()) * np.arange(1, model.Dmax + 1)).sum(axis=1)          # the mean of the fitted law on 7..90 (as truncated and discretised)
    rec.update(ok=True, bic=bic, ll=ll, n_params=npar, n_obs=int(n_obs), icl=bic + 2.0 * ent, entropy=ent, n_converged=int(sum(1 for r in log if r["converged"])),
               collapsed=bool(model.collapse_report_["collapsed"]), heldout=held, n_test_days=int(n_days), heldout_finite=bool(finite),
               states=[int(x) for x in post.argmax(axis=1)], phase=[int(x) for x in phase], daily=[int(x) for x in daily],
               dwell_mean=[float(x) for x in dwell], dur_sigma=[float(x) for x in model.dur_sigma], A=np.asarray(model.A).round(6).tolist(),
               fit_state=str(getattr(model.fit_state_, "name", model.fit_state_)), seconds=round(time.time() - t0, 2))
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
            from f5_dw import diff_whiten
            from f5_k_range import fit_one_k
            d = make_data(job["cell"], int(job["user"]), job["stratum"])
            X, dm = d["X"], d["day_missing"]
            user, meth = int(job["user"]), job["method"]
            per_k, extra = {}, {}
            if meth == "N":
                for K in K_RANGE:
                    per_k[str(K)] = fit_one_k(X[:T_TRAIN], X, T_TRAIN, dm, K, user, max_duration=DMAX, with_states=True)
            else:
                Y, W = diff_whiten(X, fit_rows=np.arange(len(X)) < T_TRAIN)
                tau = B.persistence_tau(Y[:T_TRAIN])
                extra = dict(tau=tau, logdet_W=float(np.linalg.slogdet(W)[1]))
                for K in K_RANGE:
                    dwell = B.mean_dwell(tau, K, DMAX) if tau is not None else None
                    if meth in ("H2", "H2S"):
                        dc = dwell if dwell is not None else H.D_DEFAULT
                        per_k[str(K)] = fit_h2_k(Y, dm, K, user, dc, H.ALPHA_SPARSE if meth == "H2S" else 1.0)
                        per_k[str(K)].update(own_tau=tau is not None)
                    elif dwell is None:                                       # no time scale: the DW1 fit (as fit_hssm's fallback)
                        per_k[str(K)] = fit_one_k(Y[:T_TRAIN], Y, T_TRAIN, dm, K, user, max_duration=DMAX, with_states=True)
                        per_k[str(K)].update(b1_applied=False)
                    else:
                        cls = HQ.full_cov_class(dwell, "TF") if meth == "C1" else B.fixed_dwell_class(dwell)
                        with B.model_class(cls):
                            per_k[str(K)] = fit_one_k(Y[:T_TRAIN], Y, T_TRAIN, dm, K, user, max_duration=DMAX, with_states=True)
                        per_k[str(K)].update(b1_applied=True, b1_dwell=dwell)
        rec.update(ok=True, per_k=per_k, labels_train=[int(x) for x in d["labels"][:T_TRAIN]], stretches=d["stretches"], sep=d["sep"],
                   present_train=[bool(x) for x in ~dm[:T_TRAIN]], **extra)
    except Exception as exc:
        rec.update(error=f"{type(exc).__name__}: {exc}"[:200])
    rec["seconds"] = round(time.time() - t0, 2)
    return rec


def all_jobs(methods=METHODS, cells=CELLS) -> list:
    jobs = []
    for m in methods:
        for c in cells:
            if m in ("N", "B1") and c not in INFO_CELLS:
                continue
            jobs += [dict(cell=c, user=u, stratum=s, method=m) for s, us in USERS.items() for u in us]
    return jobs


def job_key(job: dict) -> str:
    return json.dumps(job, sort_keys=True)


def load(path) -> list:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def run_jobs(jobs: list, out: str, workers: int) -> None:
    import multiprocessing as mp
    done = {job_key(r["job"]) for r in load(out)} if os.path.exists(out) else set()
    todo = [j for j in jobs if job_key(j) not in done]
    print(f"{len(jobs)} jobs, {len(jobs) - len(todo)} done, {len(todo)} to run", flush=True)
    t0 = time.time()
    with open(out, "a") as fh, mp.Pool(min(workers, max(1, len(todo)))) as pool:
        for i, rec in enumerate(pool.imap_unordered(fit_job, todo), 1):
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
            j = rec["job"]
            print(i, "/", len(todo), j["method"], j["cell"], j["user"], "ok" if rec["ok"] else rec.get("error"), rec["seconds"], "s", f"{time.time() - t0:.0f}s", flush=True)


def _jsonable(o):
    """Tuple dict keys -> 'a|b' strings (JSON keys must be scalars)."""
    if isinstance(o, dict):
        return {("|".join(map(str, k)) if isinstance(k, tuple) else k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    return o


def main(argv) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "eval"))
    ap.add_argument("out")
    ap.add_argument("report", nargs="?")
    ap.add_argument("json", nargs="?")
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--cells", default=",".join(CELLS))
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args(argv)
    if a.cmd == "run":
        run_jobs(all_jobs(tuple(a.methods.split(",")), tuple(a.cells.split(","))), a.out, a.workers)
        return 0
    import f5_h2_eval as E
    res = E.evaluate(load(a.out))
    Path(a.report).write_text(E.report(res))
    if a.json:
        Path(a.json).write_text(json.dumps(_jsonable(res), indent=1, default=float))
    print(Path(a.report).read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
