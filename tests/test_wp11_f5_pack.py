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
    pd.DataFrame(X, columns=FEATS).to_csv(d / "z_matrix.csv", index=False)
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
    assert P.describe_user(ar, reg, dates)["lag1_median"] > 0.6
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
