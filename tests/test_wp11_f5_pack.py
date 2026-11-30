"""WP11 F5 on the golden development pack: the study script `integration_report/wp11/scripts/f5_pack.py` (tests/PREDECLARED_CRITERIA_WP11.md Part 2). No pack file is read: every test builds a small
synthetic pack in `tmp_path` with the same file layout (z_matrix.csv, timestamps.json, truth.json, gate_input.csv, fit.json)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "integration_report" / "wp11" / "scripts"))
import f5_pack as P  # noqa: E402

UID = "easy/kolkata/seed001"
FEATS = [f"f{i}" for i in range(3)]


def _planted_data(T=60, F=3, seed=0, runs=((0, 20, 0), (20, 40, 1), (40, 60, 2))):
    rng = np.random.default_rng(seed)
    reg = np.zeros(T, dtype=int)
    X = np.zeros((T, F))
    for a, b, r in runs:
        reg[a:b] = r
        X[a:b] = (r - 1.0) * 2.0 + rng.normal(0, 0.4, (b - a, F))
    return X, reg


def make_pack(root: Path, uid=UID, X=None, reg=None, role="development", opa_k=2, T=60):
    if X is None:
        X, reg = _planted_data(T=T)
    d = root / uid
    d.mkdir(parents=True)
    pd.DataFrame(X, columns=[f"f{i}" for i in range(X.shape[1])]).to_csv(d / "z_matrix.csv", index=False)
    (d / "timestamps.json").write_text(json.dumps([float(i) for i in range(len(X))]))
    (d / "truth.json").write_text(json.dumps(dict(role=role, k=3, regime_by_day=[int(r) for r in reg])))
    dates = pd.date_range("2026-06-01", periods=len(X), freq="D")
    pd.DataFrame(dict(row=range(len(X)), local_date=dates.strftime("%Y-%m-%d"))).to_csv(d / "gate_input.csv", index=False)
    (d / "fit.json").write_text(json.dumps(dict(engine_call=dict(candidate_ks=[2, 3], dataset_hash="h", max_iter=100, model_type="baseline", n_initializations=10, random_seed=0, user_id="u"),
                                              engine_result=dict(K=opa_k, convergence_metadata=dict(bic_by_k={"2": 1.0, "3": 2.0, "4": 3.0}, loglik_by_k={"2": -1.0, "3": -2.0, "4": -3.0})))))
    return d


def test_constants_are_the_declared_ones():
    assert P.K_RANGE == (2, 3, 4, 5, 6) and P.OLD_RANGE == (2, 3, 4)
    assert (P.N_INIT, P.N_ITER, P.MAX_DURATION, P.BASE_SEED) == (10, 200, 45, 0)
    assert (P.N_TRAIN, P.N_TEST) == (120, 30)
    assert len(P.USERS) == 20 and P.USERS[0] == "easy/kolkata/seed001" and P.USERS[9] == "easy/kolkata/seed010" and P.USERS[10] == "hard/kolkata/seed001" and P.USERS[-1] == "hard/kolkata/seed010"
    assert P.IDENTITY_USERS == ("easy/kolkata/seed001", "easy/kolkata/seed002", "hard/kolkata/seed001", "hard/kolkata/seed002")
    assert (P.MIN_RUN, P.SLOPE_T, P.ANOVA_P, P.SKEW_ABS, P.KURT_ABS, P.CORR_ABS, P.EXACT) == (12, 3.0, 0.01, 0.5, 1.0, 0.7, 1e-9)


def test_load_user_reads_the_pack_and_refuses_a_non_development_role(tmp_path):
    X, reg = _planted_data()
    X[5] = np.nan
    make_pack(tmp_path, X=X, reg=reg)
    u = P.load_user(tmp_path, UID)
    assert u["X"].shape == (60, 3) and u["ts"].tolist() == list(map(float, range(60))) and u["planted_k"] == 3 and u["opa_k"] == 2
    assert u["day_missing"].sum() == 1 and u["day_missing"][5] and u["regimes"].tolist() == reg.tolist() and u["features"] == FEATS
    assert u["opa_bic"] == {"2": 1.0, "3": 2.0, "4": 3.0} and u["opa_ll"] == {"2": -1.0, "3": -2.0, "4": -3.0} and u["call"]["random_seed"] == 0
    make_pack(tmp_path, uid="hard/kolkata/seed001", X=X, reg=reg, role="holdout")
    with pytest.raises(ValueError, match="development"):
        P.load_user(tmp_path, "hard/kolkata/seed001")


def test_job_key_ignores_the_pack_location_and_nothing_else():
    a = dict(user="u", mode="FULL", root="/a", n_init=10, n_iter=200)
    assert P.job_key(a) == P.job_key({**a, "root": "/b"})
    assert P.job_key(a) != P.job_key({**a, "mode": "SPLIT"}) and P.job_key(a) != P.job_key({**a, "user": "v"}) and P.job_key(a) != P.job_key({**a, "n_iter": 100})
    jobs = P.make_jobs("/r", ("FULL", "SPLIT"))
    assert len(jobs) == 40 and {j["mode"] for j in jobs} == {"FULL", "SPLIT"} and all(j["n_init"] == 10 and j["n_iter"] == 200 for j in jobs)
    assert [j["user"] for j in jobs[:20]] == P.USERS and len(P.make_jobs("/r", ("FULL",), ["easy/kolkata/seed003"])) == 1


def test_planted_runs_need_the_minimum_length():
    reg = np.array([0] * 11 + [1] * 12 + [2] * 30 + [0] * 5)
    assert P.planted_runs(reg) == [(11, 23), (23, 53)]                       # 11 days and 5 days are too short, 12 is enough
    assert P.planted_runs(reg, min_len=5) == [(0, 11), (11, 23), (23, 53), (53, 58)] and P.planted_runs(reg, min_len=11) == [(0, 11), (11, 23), (23, 53)]
    assert P.planted_runs(np.zeros(12, dtype=int)) == [(0, 12)] and P.planted_runs(np.zeros(11, dtype=int)) == []


def test_contingency_and_the_split_report_name_the_split_regime_and_its_runs():
    planted = np.array([1] * 30 + [2] * 40 + [3] * 30)               # ids are 1..3: mapped by sorted value
    fitted = np.array([0] * 30 + [1] * 25 + [3] * 15 + [2] * 30)     # planted 2 is split: fitted 1 (25 days) and fitted 3 (15 days, one run)
    m = P.contingency(planted, fitted, 3, 4)
    assert m.tolist() == [[30, 0, 0, 0], [0, 25, 0, 15], [0, 0, 30, 0]]
    rep = P.split_report(planted, fitted, 4)
    assert rep["n_split"] == 1 and rep["split_planted"] == 1 and rep["larger_piece_share"] == pytest.approx(25 / 40) and rep["smaller_piece_days"] == 15 and rep["smaller_piece_state"] == 3
    assert rep["max_runs_per_segment"] == 1 and rep["purity_min"] == pytest.approx(1.0)
    inter = fitted.copy()
    inter[30:70] = np.array([1, 3] * 20)                             # interleaved: the smaller piece has 20 separate runs
    rep2 = P.split_report(planted, inter, 4)
    assert rep2["split_planted"] == 1 and rep2["max_runs_per_segment"] == 20
    clean = np.array([0] * 30 + [1] * 40 + [2] * 30)
    rep3 = P.split_report(planted, clean, 3)
    assert rep3["n_split"] == 0 and "split_planted" not in rep3 and rep3["purity_min"] == pytest.approx(1.0)
    mixed = np.array([0] * 15 + [1] * 15 + [2] * 40 + [1] * 30)       # fitted state 1 has 15 days of planted 1 and 30 of planted 3: purity 30 / 45
    assert P.split_report(planted, mixed, 3)["purity_min"] == pytest.approx(30 / 45)


def test_describe_user_separates_trend_weekly_persistence_shape_and_redundancy():
    T, F = 150, 12
    reg = np.repeat([0, 1, 2], 50)
    dates = pd.date_range("2026-06-01", periods=T, freq="D").to_numpy()
    rng = np.random.default_rng(3)
    plain = rng.normal(0, 1, (T, F))
    r0 = P.describe_user(plain, reg, dates)
    assert r0["n_runs"] == 3 and r0["n_run_days"] == 150
    assert r0["trend_share"] <= 0.1 and r0["weekly_share"] <= 0.2 and abs(r0["lag1_median"]) < 0.25 and r0["skew_share"] <= 0.3 and r0["corr_pairs_share"] == 0.0 and r0["pc1_share"] < 0.2
    trend = plain + np.concatenate([np.linspace(0, 6, 50)] * 3)[:, None]                         # a strong trend inside every run, on all features
    assert P.describe_user(trend, reg, dates)["trend_share"] > 0.9
    wd = pd.DatetimeIndex(dates).dayofweek.to_numpy()
    weekly = plain + 2.0 * np.sin(2 * np.pi * wd / 7.0)[:, None]
    assert P.describe_user(weekly, reg, dates)["weekly_share"] > 0.9 and P.describe_user(plain, reg, dates)["weekly_share"] < 0.5
    ar = np.zeros((T, F))
    for t in range(1, T):
        ar[t] = 0.8 * ar[t - 1] + rng.normal(0, 1, F)
    assert 0.7 < P.describe_user(ar, reg, dates)["lag1_median"] < 0.9                              # lag 1 of an AR(0.8) is about 0.8 (lag 2 would be about 0.64)
    skewed = np.exp(rng.normal(0, 1, (T, F)))                                                    # log-normal: strongly skewed, heavy tailed
    rs = P.describe_user(skewed, reg, dates)
    assert rs["skew_share"] > 0.9 and rs["kurt_share"] > 0.9
    common = rng.normal(0, 1, (T, 1)) + 0.3 * rng.normal(0, 1, (T, F))                          # one shared factor: the features are redundant
    rc = P.describe_user(common, reg, dates)
    assert rc["corr_pairs_share"] > 0.9 and rc["pc1_share"] > 0.8 and rc["median_abs_corr"] > 0.8


def test_describe_user_ignores_short_runs_and_missing_days():
    T, F = 60, 3
    reg = np.array([0] * 30 + [1] * 8 + [2] * 22)                                                # the 8-day run is below the minimum
    rng = np.random.default_rng(1)
    X = rng.normal(0, 1, (T, F))
    X[3] = np.nan                                                                                 # a missing day inside a run
    dates = pd.date_range("2026-06-01", periods=T, freq="D").to_numpy()
    r = P.describe_user(X, reg, dates)
    assert r["n_runs"] == 2 and r["n_run_days"] == 52
    assert np.isfinite(r["lag1_median"]) and np.isfinite(r["pc1_share"])


def test_a_full_job_matches_a_direct_production_fit_per_k(tmp_path):
    from backbone.hssm.fitting import fit_with_random_restarts
    from backbone.hssm.gating import count_present_sessions
    X, reg = _planted_data()
    X[7] = np.nan
    make_pack(tmp_path, X=X, reg=reg)
    job = dict(user=UID, mode="FULL", root=str(tmp_path), n_init=10, n_iter=60, bypass=False)
    rec = P.fit_job(job)
    assert rec["ok"] and rec["n_rows"] == 60 and rec["n_present"] == 59 and rec["planted_k"] == 3 and set(rec["per_k"]) == {"2", "3", "4", "5", "6"}
    u = P.load_user(tmp_path, UID)
    for K in (2, 3):
        m, log = fit_with_random_restarts(u["X"], n_regimes=K, n_features=3, n_init=10, n_iter=60, max_duration=45, base_seed=K * 1000, verbose=False, timestamps=u["ts"])
        r = rec["per_k"][str(K)]
        assert r["ok"] and r["bic"] == m.bic(n_observations=count_present_sessions(u["X"])) and r["ll"] == m.log_likelihood_ and r["n_obs"] == 59 and r["n_cells"] == 59 * 3
        assert r["n_converged"] == sum(1 for x in log if x["converged"]) and len(r["states"]) == 60 and len(r["mu"]) == K and len(r["var"][0]) == 3 and len(r["duration_mu"]) == K
        assert r["heldout_finite"] is False and r["n_test_days"] == 0                                # FULL: no test block
    json.dumps(rec)                                                                                    # the record is JSON-safe


def test_a_full_job_scores_no_held_out_block_and_a_split_job_scores_one_per_k(tmp_path, monkeypatch):
    """The FULL record has no test block (its `heldout_finite` is False whether or not a block is scored on empty rows, so the recorded fields alone cannot tell): count the scorer's calls."""
    import dual_lib as D
    calls = []
    real = D.test_mean

    def counting(*a, **k):
        calls.append(1)
        return real(*a, **k)
    monkeypatch.setattr(D, "test_mean", counting)
    X, reg = _planted_data(T=150, runs=((0, 50, 0), (50, 100, 1), (100, 150, 2)))
    make_pack(tmp_path, X=X, reg=reg, T=150)
    monkeypatch.setattr(P, "K_RANGE", (2, 3))
    rec = P.fit_job(dict(user=UID, mode="FULL", root=str(tmp_path), n_init=10, n_iter=60, bypass=False))
    assert rec["ok"] and all(v["ok"] for v in rec["per_k"].values()) and calls == []
    rec = P.fit_job(dict(user=UID, mode="SPLIT", root=str(tmp_path), n_init=10, n_iter=60, bypass=False))
    assert rec["ok"] and all(v["ok"] for v in rec["per_k"].values()) and len(calls) == 2


def test_fit_pack_k_reads_bic_and_loglik_before_any_forward_pass(monkeypatch):
    """Part 2d: `_forward_backward` re-evaluates and overwrites `log_likelihood_` (last digit); production (`select_k_by_bic`, hence `fit_hssm`) reads BIC and the log-likelihood
    right after the fit. The harness must read them at the same point, so that its per-K numbers equal `fit_hssm`'s exactly."""
    import backbone.hssm.fitting as fitting
    from backbone.hssm.gating import count_present_sessions
    X, _ = _planted_data()
    X[7] = np.nan
    ts = np.arange(60.0)
    dm = np.isnan(X).all(axis=1)
    real = fitting.fit_with_random_restarts
    seen = {}

    def wrapped(Xa, **kw):
        model, log = real(Xa, **kw)
        seen["ll"] = float(model.log_likelihood_)
        seen["bic"] = float(model.bic(n_observations=count_present_sessions(Xa)))
        orig = model._forward_backward

        def moved(Xb):                                                          # a forward pass that moves the stored value, as the real one does in the last digit
            out = orig(Xb)
            model.log_likelihood_ = model.log_likelihood_ + 1.0
            return out
        model._forward_backward = moved
        return model, log
    monkeypatch.setattr(fitting, "fit_with_random_restarts", wrapped)
    rec = P.fit_pack_k(X, X, 60, dm, ts, 2, n_init=10, n_iter=60, heldout=False)
    assert rec["ok"] and rec["ll"] == seen["ll"] and rec["bic"] == seen["bic"]
    monkeypatch.setattr(fitting, "fit_with_random_restarts", real)
    _, rep = fitting.select_k_by_bic(X, n_features=3, k_candidates=(2,), n_init=10, n_iter=60, max_duration=45, base_seed=0, timestamps=ts)
    rec2 = P.fit_pack_k(X, X, 60, dm, ts, 2, n_init=10, n_iter=60, heldout=False)
    assert rec2["bic"] == rep["bic_by_k"][2] and rec2["ll"] == rep["loglik_by_k"][2]


def test_a_split_job_trains_on_120_rows_and_scores_the_last_30(tmp_path):
    X, reg = _planted_data(T=150, runs=((0, 50, 0), (50, 100, 1), (100, 150, 2)))
    X[130] = np.nan
    X[10] = np.nan
    make_pack(tmp_path, X=X, reg=reg, T=150)
    rec = P.fit_job(dict(user=UID, mode="SPLIT", root=str(tmp_path), n_init=10, n_iter=60, bypass=False))
    assert rec["ok"] and rec["n_rows"] == 150
    for K in (2, 3):
        r = rec["per_k"][str(K)]
        assert r["ok"] and r["n_obs"] == 119 and r["n_cells"] == 119 * 3 and r["n_test_days"] == 29 and r["heldout_finite"] and np.isfinite(r["heldout"]) and len(r["states"]) == 120
    bad = P.fit_job(dict(user=UID, mode="NEITHER", root=str(tmp_path)))
    assert not bad["ok"] and "NEITHER" in bad["error"]


def test_the_identity_check_equals_fit_hssm_exactly(tmp_path, monkeypatch):
    X, reg = _planted_data()
    make_pack(tmp_path, X=X, reg=reg)
    monkeypatch.setattr(P, "IDENTITY_USERS", (UID,))
    monkeypatch.setattr(P, "K_RANGE", (2, 3))
    monkeypatch.setattr(P, "OLD_RANGE", (2, 3))
    rec = P.fit_job(dict(user=UID, mode="FULL", root=str(tmp_path), n_init=10, n_iter=100, bypass=False))
    fits = tmp_path / "fits.jsonl"
    fits.write_text(json.dumps(rec) + "\n")
    res = P.identity_check(str(tmp_path), str(fits))
    r = res[UID]
    assert r["equal_bic"] and r["equal_ll"] and r["equal_K"] and r["K"] in (2, 3)
    rec["per_k"]["2"]["bic"] += 1e-9                                                                   # any difference at all must be seen
    fits.write_text(json.dumps(rec) + "\n")
    assert not P.identity_check(str(tmp_path), str(fits))[UID]["equal_bic"]
    rec["per_k"]["2"]["bic"] -= 1e-9
    rec["per_k"]["2"]["ll"] += 1e-9
    fits.write_text(json.dumps(rec) + "\n")
    r2 = P.identity_check(str(tmp_path), str(fits))[UID]
    assert r2["equal_bic"] and not r2["equal_ll"]
    rec["per_k"]["2"]["ll"] -= 1e-9
    other = 3 if r["K"] == 2 else 2                                                                    # make my offline choice the OTHER K: a different selected K must be seen too
    rec["per_k"][str(other)]["bic"] = min(v["bic"] for v in rec["per_k"].values()) - 1000.0
    fits.write_text(json.dumps(rec) + "\n")
    assert P.identity_check(str(tmp_path), str(fits))[UID]["equal_K"] is False


def test_run_jobs_is_resumable(tmp_path, monkeypatch):
    calls = []

    def fake(job):
        calls.append(job["user"])
        return dict(job=job, ok=True, per_k={}, seconds=0.0)
    monkeypatch.setattr(P, "fit_job", fake)
    import multiprocessing as mp

    class Pool:
        def __init__(self, n): pass
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def imap_unordered(self, f, it): return (f(x) for x in it)
    monkeypatch.setattr(mp, "Pool", Pool)
    out = tmp_path / "o.jsonl"
    jobs = P.make_jobs("/r", ("FULL",), P.USERS[:3])
    P.run_jobs(jobs, str(out), 1)
    assert calls == P.USERS[:3] and len(P.load_records(out)) == 3
    P.run_jobs(P.make_jobs("/other/root", ("FULL",), P.USERS[:4]), str(out), 1)                       # the first three are done whatever the pack's location
    assert calls == P.USERS[:4] and len(P.load_records(out)) == 4


def _rec(uid, mode, bics, held=None, states=None, planted=3, root="/r"):
    pk = {}
    for k, b in zip(P.K_RANGE, bics):
        pk[str(k)] = dict(k=k, ok=True, bic=b, ll=-b / 2, n_params=30 + 10 * k, n_obs=144, n_cells=1700, n_converged=10, conv_rate=1.0, min_eff=20.0, collapsed=False, n_var_floor=0, min_sep=2.0,
                          heldout=(held[k - 2] if held else float("nan")), n_test_days=30 if held else 0, heldout_finite=bool(held), eff=[40.0] * k, states=(states or [0] * 150), mu=[], var=[], duration_mu=[], duration_sigma=[])
    return dict(job=dict(user=uid, mode=mode, root=root), ok=True, per_k=pk, planted_k=planted, n_rows=150, n_present=144, seconds=1.0)


def test_analyze_counts_reproduction_the_widening_and_the_held_out_choice(tmp_path):
    reg = np.repeat([0, 1, 2], 50)
    X, _ = _planted_data(T=150, runs=((0, 50, 0), (50, 100, 1), (100, 150, 2)))
    users = ["easy/kolkata/seed001", "easy/kolkata/seed002", "hard/kolkata/seed001"]
    for uid in users:
        make_pack(tmp_path, uid=uid, X=X, reg=reg, opa_k=4, T=150)
    # BIC 2 > 3 > 4 > ... : K = 4 selected, P; the third user falls on to K = 5 when the range is widened (BIC(5) < BIC(4)) but not P
    bics = {users[0]: [100, 90, 80, 85, 95], users[1]: [100, 90, 80, 85, 95], users[2]: [100, 90, 80, 70, 95]}
    held = [-9.0, -8.5, -8.9, -9.2, -9.5]
    recs = [_rec(u, "FULL", bics[u], states=[int(x) % 4 for x in range(150)]) for u in users] + [_rec(u, "SPLIT", bics[u], held=held) for u in users]
    text = P.analyze(str(tmp_path), recs)
    assert "K reproduced (selected K equals the pack's K) in 3 of 3 users" in text and "K = 4 reproduced: NO (needs 18 of 20)" in text
    assert "NOT identical" in text                                                                    # opa's stored numbers are 1.0 / 2.0 / 3.0 in the fixture
    assert "easy (2 users): P 2;" in text and "hard (1 users): P 1;" in text.replace("P 1", "P 1") or "hard (1 users): P 0;" in text
    assert "MOVES 0" in text.split("easy (2 users)")[1].split("\n")[0]                                # the easy users stay at K = 4
    assert "BIC choice = held-out best K in 0 of 3 users" in text                                    # BIC picks 4, held-out is best at K = 3
    assert "all (3 users)" in text and "R3" in text


def test_the_cap_is_the_reason_when_half_of_the_p_users_select_five_or_six(tmp_path):
    reg = np.repeat([0, 1, 2], 50)
    X, _ = _planted_data(T=150, runs=((0, 50, 0), (50, 100, 1), (100, 150, 2)))
    users = ["easy/kolkata/seed001", "easy/kolkata/seed002"]
    for uid in users:
        make_pack(tmp_path, uid=uid, X=X, reg=reg, opa_k=4, T=150)
    # P needs 4 selected on {2,3,4} and BIC(2) > BIC(3) > BIC(4); user 1 then selects 5 on {2..6}, user 2 stays at 4
    recs = [_rec(users[0], "FULL", [100, 90, 80, 70, 95]), _rec(users[1], "FULL", [100, 90, 80, 85, 95])]
    text = P.analyze(str(tmp_path), recs)
    easy = [ln for ln in text.splitlines() if ln.strip().startswith("easy (2 users)")][0]
    assert "P 2;" in easy and "cap is the reason for 1 of 2 P users -> the cap IS the reason" in easy and "MOVES 1" in easy
    recs2 = [_rec(users[0], "FULL", [100, 90, 80, 70, 95]), _rec(users[1], "FULL", [100, 90, 80, 85, 95]), _rec("hard/kolkata/seed001", "FULL", [100, 90, 80, 85, 95])]
    make_pack(tmp_path, uid="hard/kolkata/seed001", X=X, reg=reg, opa_k=4, T=150)
    text2 = P.analyze(str(tmp_path), recs2)
    allrow = [ln for ln in text2.splitlines() if ln.strip().startswith("all (3 users)")][0]
    assert "P 3;" in allrow and "cap is the reason for 1 of 3 P users -> the cap is NOT the reason" in allrow


def test_the_reproduction_threshold_is_eighteen_of_twenty(tmp_path):
    reg = np.repeat([0, 1, 2], 50)
    X, _ = _planted_data(T=150, runs=((0, 50, 0), (50, 100, 1), (100, 150, 2)))
    recs = []
    for i, uid in enumerate(P.USERS):
        make_pack(tmp_path, uid=uid, X=X, reg=reg, opa_k=4, T=150)
        recs.append(_rec(uid, "FULL", [100, 90, 80, 85, 95] if i >= 2 else [100, 90, 95, 99, 99]))      # users 0 and 1 select 3, the other 18 select 4
    text = P.analyze(str(tmp_path), recs)
    assert "in 18 of 20 users" in text and "K = 4 reproduced: YES (needs 18 of 20)" in text
    recs[2] = _rec(P.USERS[2], "FULL", [100, 90, 95, 99, 99])
    assert "in 17 of 20 users" in P.analyze(str(tmp_path), recs) and "K = 4 reproduced: NO" in P.analyze(str(tmp_path), recs)


def test_the_numerical_agreement_is_identical_only_within_one_part_in_a_billion(tmp_path):
    reg = np.repeat([0, 1, 2], 50)
    X, _ = _planted_data(T=150, runs=((0, 50, 0), (50, 100, 1), (100, 150, 2)))
    uid = P.USERS[0]
    d = make_pack(tmp_path, uid=uid, X=X, reg=reg, opa_k=4, T=150)
    fit = json.loads((d / "fit.json").read_text())
    fit["engine_result"]["convergence_metadata"]["bic_by_k"] = {"2": 100.0, "3": 90.0, "4": 80.0}
    fit["engine_result"]["convergence_metadata"]["loglik_by_k"] = {"2": -50.0, "3": -45.0, "4": -40.0}
    (d / "fit.json").write_text(json.dumps(fit))
    same = _rec(uid, "FULL", [100.0, 90.0, 80.0, 85.0, 95.0])
    assert "IDENTICAL" in P.analyze(str(tmp_path), [same]).split("K = 4 reproduced")[0].splitlines()[-1] and "NOT identical" not in P.analyze(str(tmp_path), [same])
    near = _rec(uid, "FULL", [100.0, 90.0, 80.0 * (1 + 5e-10), 85.0, 95.0])                            # within 1e-9 relative
    assert "NOT identical" not in P.analyze(str(tmp_path), [near])
    far = _rec(uid, "FULL", [100.0, 90.0, 80.0 * (1 + 5e-9), 85.0, 95.0])                              # beyond it
    assert "NOT identical" in P.analyze(str(tmp_path), [far])


def test_rel_diff_is_relative_to_the_reference():
    assert P.rel_diff(101.0, 100.0) == pytest.approx(0.01) and P.rel_diff(99.0, 100.0) == pytest.approx(0.01) and P.rel_diff(1.0, 0.0) > 1e290


# ------------------------------------------------------------------------------------------------- the step-3 arms (criteria Part 2b)
def _correlated_runs(seed=2, T=150, F=4):
    rng = np.random.default_rng(seed)
    reg = np.repeat([0, 1, 2], 50)
    A = np.array([[1.0, 0.0, 0.0, 0.0], [0.9, 0.3, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, -0.8, 0.5]])            # f1 ~ f0 and f3 ~ -f2 are redundant pairs
    X = rng.normal(0, 1, (T, F)) @ A.T + np.repeat([[0, 0, 0, 0], [4, 4, 0, 0], [0, 0, 5, -5]], 50, axis=0)
    return X, reg


def test_pooled_within_cov_uses_runs_of_the_minimum_length_and_the_right_degrees_of_freedom():
    X, reg = _correlated_runs()
    C, dof = P.pooled_within_cov(X, reg)
    assert dof == 150 - 3 and C.shape == (4, 4) and np.allclose(C, C.T) and C[0, 1] > 0.8 and C[2, 3] < -0.6
    ref = sum((X[a:b] - X[a:b].mean(axis=0)).T @ (X[a:b] - X[a:b].mean(axis=0)) for a, b in ((0, 50), (50, 100), (100, 150))) / 147
    assert np.allclose(C, ref)
    reg2 = reg.copy()
    reg2[:50] = np.tile([1, 0], 25)                                                              # the first block is no longer a run of 12 days: only two runs count
    C2, dof2 = P.pooled_within_cov(X, reg2)
    assert dof2 == 100 - 2
    X2 = X.copy()
    X2[10] = np.nan
    assert P.pooled_within_cov(X2, reg)[1] == 149 - 3                                              # a missing day is not a row of the covariance
    with pytest.raises(ValueError, match="degrees of freedom"):
        P.pooled_within_cov(np.random.default_rng(0).normal(size=(12, 12)), np.zeros(12, dtype=int))                # 11 degrees of freedom for 12 features
    assert P.pooled_within_cov(np.random.default_rng(0).normal(size=(14, 12)), np.zeros(14, dtype=int))[1] == 13


def test_the_decorrelating_arm_gives_an_identity_within_run_covariance_and_keeps_missing_days():
    X, reg = _correlated_runs()
    X[7] = np.nan
    Xq = P.whiten_within_runs(X, reg)
    assert Xq.shape == X.shape and np.isnan(Xq[7]).all() and np.isfinite(np.delete(Xq, 7, axis=0)).all()
    C, _ = P.pooled_within_cov(Xq, reg)
    assert np.allclose(C, np.eye(4), atol=1e-8)                                                    # unit variance and no correlation inside the runs
    assert np.allclose(np.nanmean(Xq[0:50] , axis=0) - np.nanmean(Xq[50:100], axis=0), (np.nanmean(X[0:50], axis=0) - np.nanmean(X[50:100], axis=0)) @ (np.linalg.eigh(P.pooled_within_cov(X, reg)[0])[1] / np.sqrt(np.linalg.eigh(P.pooled_within_cov(X, reg)[0])[0])))
    X3 = X.copy()
    X3[3, 1] = np.nan                                                                                 # one missing feature: not supported, stated
    with pytest.raises(ValueError, match="some but not all"):
        P.whiten_within_runs(X3, reg)
    flat = X.copy()
    flat[:, 1] = flat[:, 0]                                                                           # an exactly redundant feature: the eigenvalue floor keeps the result finite
    assert np.isfinite(np.delete(P.whiten_within_runs(np.delete(flat, 7, axis=0), np.delete(reg, 7)), 0, axis=0)).all()


def test_the_decorrelating_arm_floors_the_eigenvalues_of_a_nearly_singular_covariance():
    """A feature that is a copy of another up to noise 1e-8 leaves one within-run eigenvalue far below the floor (1e-10 of the largest): the floor keeps that axis near zero (the
    whitened trace is the rank, 2), while an unfloored eigenvalue would scale the noise axis back up to unit variance (trace 3, or nan for a negative eigenvalue)."""
    X, reg = _planted_data()
    X[:, 2] = X[:, 0] + 1e-8 * np.random.default_rng(3).normal(size=len(X))
    W = P.whiten_within_runs(X, reg)
    assert np.isfinite(W).all()
    C, _ = P.pooled_within_cov(W, reg)
    assert abs(np.trace(C) - 2.0) < 1e-3


def test_the_independent_subset_keeps_a_feature_only_when_every_kept_correlation_is_small():
    X, reg = _correlated_runs()
    assert P.independent_subset(X, reg) == [0, 2]                                                    # f1 ~ f0 and f3 ~ -f2 are dropped
    C, _ = P.pooled_within_cov(X, reg)
    sd = np.sqrt(np.diag(C))
    r01, r23 = abs(C[0, 1] / (sd[0] * sd[1])), abs(C[2, 3] / (sd[2] * sd[3]))
    assert r23 < r01
    assert P.independent_subset(X, reg, r_max=r01) == [0, 1, 2, 3]                                   # a correlation equal to the threshold keeps the feature ("at most")
    assert P.independent_subset(X, reg, r_max=r01 + 1e-9) == [0, 1, 2, 3]
    assert P.independent_subset(X, reg, r_max=r01 - 1e-9) == [0, 2, 3]                               # just below |r01|: f1 is dropped, f3 (|r23| smaller) is kept
    assert P.independent_subset(X, reg, r_max=r23 - 1e-9) == [0, 2]
    assert P.independent_subset(X, reg, r_max=1.0) == [0, 1, 2, 3]
    assert P.INDEP_R == 0.5


def test_apply_arm_and_the_longest_planted_run():
    X, reg = _correlated_runs()
    assert P.apply_arm("N", X, reg)[0] is X and P.apply_arm("N", X, reg)[1] is None
    xq, kq = P.apply_arm("Q", X, reg)
    assert xq.shape == X.shape and kq is None
    xr, kr = P.apply_arm("R", X, reg)
    assert kr == [0, 2] and np.array_equal(xr, X[:, [0, 2]])
    with pytest.raises(ValueError, match="unknown arm"):
        P.apply_arm("Z", X, reg)
    assert P.longest_run(np.array([0, 0, 1, 1, 1, 0])) == 3 and P.longest_run(np.array([5])) == 1 and P.longest_run(np.array([0, 1, 0, 1])) == 1 and P.longest_run(np.zeros(7, dtype=int)) == 7
    assert P.DMAX == 45 and P.EIG_FLOOR == 1e-10 and P.ARMS == ("N", "Q", "R", "DW", "B1", "B1TF", "B1PI")              # DW, B1 and the Part 3d candidates: label-free


def test_the_arm_key_is_only_in_the_jobs_of_an_arm():
    base = P.make_jobs("/r", ("FULL",), P.USERS[:1])[0]
    assert "arm" not in base and P.make_jobs("/r", ("FULL",), P.USERS[:1], "Q")[0]["arm"] == "Q" and P.make_jobs("/r", ("FULL",), P.USERS[:1], "R")[0]["arm"] == "R"
    assert P.job_key(base) != P.job_key(P.make_jobs("/r", ("FULL",), P.USERS[:1], "Q")[0]) and P.job_key(P.make_jobs("/r", ("FULL",), P.USERS[:1], "Q")[0]) != P.job_key(P.make_jobs("/r", ("FULL",), P.USERS[:1], "R")[0])
    assert P.job_key(base) == json.dumps({k: v for k, v in base.items() if k != "root"}, sort_keys=True)                  # the baseline key is what it was before the arms existed


def test_an_arm_job_fits_the_transformed_matrix_and_records_the_arm(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "K_RANGE", (2, 3))
    X, reg = _correlated_runs(T=150)
    make_pack(tmp_path, X=np.hstack([X, X[:, :1] * 0 + np.random.default_rng(0).normal(size=(150, 1))])[:, :3], reg=reg, T=150)
    q = P.fit_job(dict(user=UID, mode="FULL", root=str(tmp_path), n_init=10, n_iter=60, bypass=False, arm="Q"))
    assert q["ok"] and q["arm"] == "Q" and q["n_features"] == 3 and q["kept"] is None and q["per_k"]["2"]["ok"] and len(q["per_k"]["2"]["var"][0]) == 3
    r = P.fit_job(dict(user=UID, mode="FULL", root=str(tmp_path), n_init=10, n_iter=60, bypass=False, arm="R"))
    assert r["ok"] and r["arm"] == "R" and r["kept"] == P.independent_subset(P.load_user(tmp_path, UID)["X"], reg) and r["n_features"] == len(r["kept"]) and len(r["per_k"]["2"]["var"][0]) == len(r["kept"])
    n = P.fit_job(dict(user=UID, mode="FULL", root=str(tmp_path), n_init=10, n_iter=60, bypass=False))
    assert n["ok"] and n["arm"] == "N" and n["kept"] is None and n["n_features"] == 3
    bad = P.fit_job(dict(user=UID, mode="SPLIT", root=str(tmp_path), n_init=10, n_iter=60, arm="Q"))
    assert not bad["ok"] and "FULL fits only" in bad["error"]


def test_the_redundancy_reading_thresholds_are_two_thirds_and_one_third():
    assert P.redundancy_reading(14, 20) == "CAUSE" and P.redundancy_reading(13, 20) == "INCONCLUSIVE"
    assert P.redundancy_reading(6, 20) == "REFUTED" and P.redundancy_reading(7, 20) == "INCONCLUSIVE"
    assert P.redundancy_reading(2, 3) == "CAUSE" and P.redundancy_reading(1, 3) == "REFUTED" and P.redundancy_reading(0, 5) == "REFUTED" and P.redundancy_reading(5, 5) == "CAUSE"
    assert P.redundancy_reading(0, 0) == "UNTESTED"


def _pk(lls, planted=3):
    pk = {}
    for k, ll in zip(P.K_RANGE, lls):
        pk[str(k)] = dict(k=k, ok=True, ll=ll, n_params=33 + 20 * (k - 2) + (k - 2) ** 2, n_obs=100, n_cells=600, collapsed=False)
        pk[str(k)]["bic"] = S_crit(pk[str(k)])
    return dict(per_k=pk, planted_k=planted)


def S_crit(r):
    return P.S.crit_value(r, "bic")


P_FIX = (-1000.0, -900.0, -846.0, -840.0, -836.0)          # P; ln(cells) penalty selects 3
P_STUCK = (-1000.0, -900.0, -820.0, -815.0, -810.0)        # P; every alternative still selects 4; multiplier 2 gives 3
P_HUGE = (-1000.0, -930.0, -700.0, -690.0, -680.0)         # P; no scanned multiplier gives K = 3
P_SIX = (-1000.0, -600.0, -350.0, -347.0, -345.0)          # P; multiplier 6 gives 3
P_CELLS = (-1000.0, -900.0, -835.0, -832.0, -830.0)      # P; ln(cells) penalty selects 3, the legacy transition count still selects 4


def test_the_penalty_reading_on_the_pack_branches():
    fix = [_pk(P_FIX) for _ in range(3)]
    assert P.S.pattern_p(fix[0]["per_k"]) and P.penalty_reading_pack(fix)["reading"] == "SUPPORTED" and P.penalty_reading_pack(fix)["over"]["bic"] == 3 and P.penalty_reading_pack(fix)["over"]["bic_cells"] == 0
    stuck = [_pk(P_STUCK) for _ in range(3)]
    assert P.penalty_reading_pack(stuck)["reading"] == "INCONCLUSIVE" and P.penalty_reading_pack(stuck)["median_multiplier"] == 2.0
    huge = [_pk(P_HUGE) for _ in range(3)]
    r = P.penalty_reading_pack(huge)
    assert r["reading"] == "REFUTED" and r["median_multiplier"] == float("inf")
    assert P.penalty_reading_pack([_pk(P_SIX) for _ in range(3)])["reading"] == "REFUTED"                                    # median 6 > 4
    six = [_pk(P_SIX), _pk(P_STUCK), _pk(P_STUCK)]
    assert P.penalty_reading_pack(six)["reading"] == "INCONCLUSIVE" and P.penalty_reading_pack(six)["median_multiplier"] == 2.0      # median 2: not above 4
    third = [_pk(P_FIX) for _ in range(4)] + [_pk(P_STUCK) for _ in range(2)]
    assert P.penalty_reading_pack(third)["over"]["bic_cells"] == 2 and P.penalty_reading_pack(third)["reading"] == "SUPPORTED"      # 2 of 6 = one third still above: allowed
    over_third = [_pk(P_FIX) for _ in range(3)] + [_pk(P_STUCK) for _ in range(3)]
    assert P.penalty_reading_pack(over_third)["over"]["bic_cells"] == 3 and P.penalty_reading_pack(over_third)["reading"] == "INCONCLUSIVE"
    assert P.penalty_reading_pack([])["reading"] == "UNTESTED"
    cells = [_pk(P_CELLS) for _ in range(3)]
    rc = P.penalty_reading_pack(cells)
    assert rc["over"]["bic"] == 3 and rc["over"]["bic_cells"] == 0 and rc["over"]["bic_legacy"] == 3 and rc["reading"] == "SUPPORTED"      # either criterion is enough ("bic_cells or bic_legacy")
    two_fifths = [_pk(P_FIX) for _ in range(3)] + [_pk(P_STUCK) for _ in range(2)]
    r5 = P.penalty_reading_pack(two_fifths)
    assert r5["over"]["bic_cells"] == 2 and r5["over"]["bic_legacy"] == 2 and r5["reading"] == "INCONCLUSIVE"                          # 2 of 5 is more than one third


def test_the_arm_section_reads_the_arms_against_the_baseline_p_users(tmp_path):
    reg = np.repeat([0, 1, 2], 50)
    X, _ = _planted_data(T=150, runs=((0, 50, 0), (50, 100, 1), (100, 150, 2)))
    users = P.USERS[:3]
    for uid in users:
        make_pack(tmp_path, uid=uid, X=X, reg=reg, opa_k=4, T=150)
    base = [_rec(u, "FULL", [100, 90, 80, 85, 95]) for u in users]                                         # P: K = 4 selected
    arm_q = [{**_rec(u, "FULL", [100, 90, 95, 99, 99]), "job": dict(user=u, mode="FULL", root="/r", arm="Q"), "arm": "Q", "n_features": 12, "kept": None} for u in users]       # selects 3
    text = P.analyze(str(tmp_path), base + arm_q)
    q = [ln for ln in text.splitlines() if ln.startswith("(b2) arm Q")][0]
    assert "3 users with a record (3 of the 3 baseline P users)" in q and "at most the planted K in 3 of 3 P users, exactly the planted K in 3 -> CAUSE" in q
    assert "(b2) arm R" in text and "NOT RUN" in [ln for ln in text.splitlines() if ln.startswith("(b2) arm R")][0]
    arm_r = [{**_rec(u, "FULL", [100, 90, 80, 85, 95]), "job": dict(user=u, mode="FULL", root="/r", arm="R"), "arm": "R", "n_features": 5, "kept": [0, 1, 2, 3, 4]} for u in users]            # still selects 4
    text2 = P.analyze(str(tmp_path), base + arm_q + arm_r)
    r = [ln for ln in text2.splitlines() if ln.startswith("(b2) arm R")][0]
    assert "at most the planted K in 0 of 3 P users" in r and r.endswith("-> REFUTED")
    assert "longest planted run per user [50, 50, 50] (Dmax 45) -> NOT refuted (a planted run is longer than Dmax)" in text2            # 50-day runs are longer than Dmax
    short = tmp_path / "short"
    reg5 = np.repeat([0, 1, 2, 0, 1], 30)
    for uid in users:
        make_pack(short, uid=uid, X=X, reg=reg5, opa_k=4, T=150)
    text3 = P.analyze(str(short), base)
    assert "longest planted run per user [30, 30, 30] (Dmax 45) -> REFUTED (no planted run is longer than Dmax)" in text3
    reg45 = np.repeat([0, 1, 2], [45, 60, 45])
    equal = tmp_path / "equal"
    for uid in users:
        make_pack(equal, uid=uid, X=X, reg=np.repeat([0, 1, 2, 0], [45, 45, 45, 15]), opa_k=4, T=150)
    assert "(Dmax 45) -> REFUTED" in P.analyze(str(equal), base)                                                                        # a run of exactly Dmax is not longer than Dmax
    assert "(a) trend / weekly cycle" in text2 and "(d) penalty, offline on the baseline fits of the 3 P users" in text2
    assert "baseline P users (BIC falls 2 > 3 > 4 and K = 4 is selected on {2,3,4}): 3 of 3" in text2


def test_fit_pack_k_passes_the_engine_settings_to_the_production_restart_loop(tmp_path, monkeypatch):
    import backbone.hssm.fitting as fitting
    seen = []
    real = fitting.fit_with_random_restarts

    def spy(X, **kw):
        seen.append(dict(kw, rows=len(X)))
        return real(X, **kw)
    monkeypatch.setattr(fitting, "fit_with_random_restarts", spy)
    X, reg = _planted_data(T=150, runs=((0, 50, 0), (50, 100, 1), (100, 150, 2)))
    make_pack(tmp_path, X=X, reg=reg, T=150)
    monkeypatch.setattr(P, "K_RANGE", (2,))
    P.fit_job(dict(user=UID, mode="FULL", root=str(tmp_path), n_init=10, n_iter=40, bypass=False))
    P.fit_job(dict(user=UID, mode="SPLIT", root=str(tmp_path), n_init=10, n_iter=40, bypass=False))
    full, split = seen
    assert full["rows"] == 150 and split["rows"] == 120
    assert full["n_regimes"] == split["n_regimes"] == 2 and full["n_features"] == 3 and full["n_init"] == 10 and full["n_iter"] == 40 and full["max_duration"] == 45
    assert full["base_seed"] == split["base_seed"] == 2000 and full["bypass_init_gate"] is False and full["verbose"] is False
    assert np.array_equal(full["timestamps"], np.arange(150.0)) and np.array_equal(split["timestamps"], np.arange(120.0))


def test_the_absence_rules_follow_the_declared_thresholds(tmp_path):
    reg = np.repeat([0, 1, 2], 50)
    rng = np.random.default_rng(5)
    plain = rng.normal(0, 1, (150, 12))
    users = P.USERS[:2]
    base = [_rec(u, "FULL", [100, 90, 80, 85, 95]) for u in users]
    make = lambda root, X: [make_pack(root, uid=u, X=X, reg=reg, opa_k=4, T=150) for u in users]       # noqa: E731
    make(tmp_path / "plain", plain)
    text = P.analyze(str(tmp_path / "plain"), base)
    a = [ln for ln in text.splitlines() if ln.startswith("(a) trend")][0]
    b = [ln for ln in text.splitlines() if ln.startswith("(b1)")][0]
    assert "ABSENT, explanation (a) REFUTED on the pack by absence (no arm)" in a and "ABSENT, REFUTED on the pack by absence (no arm)" in b
    trend = plain + np.concatenate([np.linspace(0, 6, 50)] * 3)[:, None]
    make(tmp_path / "trend", trend)
    a2 = [ln for ln in P.analyze(str(tmp_path / "trend"), base).splitlines() if ln.startswith("(a) trend")][0]
    assert "PRESENT (an arm would be needed; not run)" in a2
    some_trend = plain.copy()                                                                                    # 4 of 12 features trend: share 1/3, above 0.10 and below 0.50
    some_trend[:, :4] += np.concatenate([np.linspace(0, 6, 50)] * 3)[:, None]
    make(tmp_path / "some_trend", some_trend)
    a3 = [ln for ln in P.analyze(str(tmp_path / "some_trend"), base).splitlines() if ln.startswith("(a) trend")][0]
    assert "PRESENT (an arm would be needed; not run)" in a3
    some_skew = plain.copy()
    some_skew[:, :4] = np.exp(rng.normal(0, 1, (150, 4)))
    make(tmp_path / "some_skew", some_skew)
    b3 = [ln for ln in P.analyze(str(tmp_path / "some_skew"), base).splitlines() if ln.startswith("(b1)")][0]
    assert "PRESENT (an arm would be needed; not run)" in b3
    skewed = np.exp(rng.normal(0, 1, (150, 12)))
    make(tmp_path / "skew", skewed)
    b2 = [ln for ln in P.analyze(str(tmp_path / "skew"), base).splitlines() if ln.startswith("(b1)")][0]
    assert "PRESENT (an arm would be needed; not run)" in b2


def test_pair_geometry_distinguishes_a_cut_through_a_correlated_cloud_from_a_separate_regime():
    F = 12
    rng = np.random.default_rng(4)
    Q, _ = np.linalg.qr(rng.normal(size=(F, F)))
    lam = np.array([8.0, 2.0, 1.0, 0.5] + [0.05] * 8)
    C = (Q * lam) @ Q.T
    pc1 = Q[:, 0]
    var = np.diag(C)
    mu = np.zeros(F)
    g = P.pair_geometry(mu + 0.8 * np.sqrt(lam[0]) * pc1, mu - 0.8 * np.sqrt(lam[0]) * pc1, var, var, C)            # halves of a Gaussian cut along its leading axis
    assert g["d_full"] == pytest.approx(1.6, abs=1e-9) and g["cos_pc1"] == pytest.approx(1.0, abs=1e-9) and g["span_share"] == pytest.approx(1.0, abs=1e-9)
    assert g["d_diag"] > g["d_full"]                                                                                 # the engine's metric overcounts a move along a correlated axis
    far = P.pair_geometry(mu + 5.0 * Q[:, 11], mu - 5.0 * Q[:, 11], var, var, C)                                       # along a tiny-variance axis: far apart in the pooled metric
    assert far["d_full"] > 40 and far["span_share"] < 1e-9 and far["cos_pc1"] < 1e-9
    d = np.zeros(F)
    d[0] = 3.0
    flat = P.pair_geometry(d, np.zeros(F), np.full(F, 2.0), np.full(F, 4.0), np.eye(F))
    assert flat["d_diag"] == pytest.approx(3.0 / np.sqrt(3.0)) and flat["d_full"] == pytest.approx(3.0)              # variances are averaged: (2 + 4) / 2 = 3
    assert flat["span_share"] in (pytest.approx(0.0), pytest.approx(1.0))
    sp = P.pair_geometry(np.arange(F, dtype=float), np.zeros(F), np.ones(F), np.ones(F), np.diag(np.arange(1.0, F + 1)))
    assert 0.0 < sp["span_share"] < 1.0 and sp["span_share"] == pytest.approx(sum(i * i for i in range(8, 12)) / sum(i * i for i in range(12)))   # the 4 leading axes of a diagonal C are the last 4 coordinates


def test_pieces_report_names_the_split_pair_and_reads_the_means_of_the_right_states(tmp_path):
    reg = np.repeat([0, 1, 2], 50)
    X, _ = _planted_data(T=150, runs=((0, 50, 0), (50, 100, 1), (100, 150, 2)))
    uid = P.USERS[0]
    make_pack(tmp_path, uid=uid, X=X, reg=reg, opa_k=4, T=150)
    states = [0] * 50 + [1] * 25 + [3] * 25 + [2] * 50                                   # planted 1 (50 days) is cut into fitted 1 (25) and 3 (25): equal halves (a tie in size goes to the higher state index; the distance does not depend on which is called larger)
    rec = _rec(uid, "FULL", [100, 90, 80, 85, 95], states=states)
    rec["per_k"]["4"]["mu"] = [[0.0] * 3, [1.0, 0.0, 0.0], [5.0] * 3, [-1.0, 0.0, 0.0]]
    rec["per_k"]["4"]["var"] = [[1.0] * 3, [1.0] * 3, [1.0] * 3, [1.0] * 3]
    rec["per_k"]["4"]["eff"] = [50.0, 25.0, 50.0, 25.0]
    text = P.pieces_report(str(tmp_path), [rec])
    line = [ln for ln in text.splitlines() if ln.startswith(uid)][0]
    assert "| 1 | 25/25 |" in line and "| 2.00 |" in line                                    # means (1,0,0) and (-1,0,0): distance 2 in the unit-variance metric
    assert "MEDIAN over 1 users" in text
    clean = _rec(uid, "FULL", [100, 90, 80, 85, 95], states=[0] * 50 + [1] * 50 + [2] * 50)
    assert f"{uid} | no planted regime is split" in P.pieces_report(str(tmp_path), [clean])
    assert P.pieces_report(str(tmp_path), [rec], tier="hard").count("\n") == 2         # no hard user in the records: the header only
