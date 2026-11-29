"""WP11 F5: the study script for "K selection at the top of the search range" (tests/PREDECLARED_CRITERIA_WP11.md Part 1). No evidence file is read; tests use synthetic per-K records, the generator, and small real fits."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "integration_report" / "wp11" / "scripts"))
import f5_k_range as F  # noqa: E402


def _k(bic, collapsed=False, ok=True, held=-9.0, ll=-900.0, n_params=50, k=0):
    if not ok:
        return dict(k=0, ok=False, error="none converged", n_converged=0)
    return dict(k=k, ok=True, bic=bic, ll=ll, n_params=n_params, n_obs=100, n_cells=600, n_converged=10, min_eff=5.0, collapsed=collapsed, n_var_floor=0, min_sep=1.0, heldout=held, n_test_days=30, heldout_finite=True)


def _per_k(bics, **kw):
    """bics: BIC for K = 2..6 (None = no restart converged)."""
    return {str(k): (_k(b, k=k, **kw) if b is not None else _k(0, ok=False)) for k, b in zip(F.K_RANGE, bics)}


def test_constants_are_the_declared_ones():
    assert F.K_RANGE == (2, 3, 4, 5, 6) and F.OLD_RANGE == (2, 3, 4)
    assert F.N_INIT == 10 and F.N_ITER == 100 and F.MAX_DURATION == 45 and F.N_TEST == 30
    assert F.P_MIN_USERS == 3 and F.REMOVE_SHARE == pytest.approx(2.0 / 3.0)
    assert F.STRATUM_BOUNDS == {"hard": (0.4, 0.9), "medium": (0.9, 1.6), "easy": (1.6, 3.0)}
    base = dict(ar=0.4, nan_native=False, drift=0.0, weekly=0.0, tails=0.0, skew=0.0, dwell=None, dmax=45)
    assert F.ARMS["A"] == base
    for arm, change in dict(B=dict(ar=0.0), C=dict(nan_native=True), D=dict(ar=0.0, nan_native=True), E=dict(drift=1.0), G=dict(ar=0.8), W=dict(weekly=0.7), H=dict(tails=4.0), S=dict(skew=0.6)).items():
        assert F.ARMS[arm] == {**base, **change}, arm                                    # one change against A (D has the two it names)
    assert F.ARMS["L"]["dwell"] == dict(dwell_log_mean=pytest.approx(np.log(30.0)), dwell_min=10, dwell_max=70) and F.ARMS["L"]["dmax"] == 45
    assert F.ARMS["X"]["dwell"] == dict(dwell_log_mean=pytest.approx(np.log(5.0)), dwell_min=2, dwell_max=10)
    assert F.ARMS["LD"]["dwell"] == F.ARMS["L"]["dwell"] and F.ARMS["LD"]["dmax"] == 60
    assert F.NECESSITY == {"B": "A", "C": "A", "D": "A", "LD": "L"} and F.SUFFICIENCY == ("E", "G", "W", "H", "S", "L", "X")
    assert F.CRITERIA == ("bic", "bic_cells", "bic_legacy", "aic") and F.MULTIPLIERS == (1.0, 1.25, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0)


def test_jobs_cover_the_declared_eighteen_users_and_nothing_else():
    jobs = F.jobs_for_cell("3:120:A")
    assert [j["user"] for j in jobs] == list(range(12001, 12019)) and len(jobs) == 18
    assert [j["stratum"] for j in jobs] == ["hard"] * 6 + ["medium"] * 6 + ["easy"] * 6
    assert {(j["planted_k"], j["t_train"], j["arm"]) for j in jobs} == {(3, 120, "A")}
    assert all(12001 <= j["user"] <= 12018 for j in jobs)                                              # the declared development sub-range; evaluation 12101..12136 and reserve 12901..12999 untouched
    with pytest.raises(AssertionError):
        F.jobs_for_cell("3:120:Z")


def test_the_selection_rule_is_lowest_bic_among_healthy_candidates():
    assert F.select_offline(_per_k([2100, 2000, 1900, 1950, 2000]), F.OLD_RANGE) == 4
    assert F.select_offline(_per_k([2100, 2000, 1900, 1850, 1800]), F.K_RANGE) == 6
    assert F.select_offline(_per_k([2100, 2000, 1900, 1950, 2000]), F.K_RANGE) == 4
    assert F.select_offline(_per_k([2000, 2100, 2200, 2300, 2400]), F.K_RANGE) == 2


def test_an_unconverged_candidate_is_skipped_and_a_collapsed_one_is_demoted():
    pk = _per_k([2100, 2000, 1900, 1800, 1700])
    pk["6"] = _k(0, ok=False)                                         # K = 6: no restart converged -> skipped (production gives it BIC inf)
    assert F.select_offline(pk, F.K_RANGE) == 5
    pk["5"]["collapsed"] = True                                       # K = 5 collapsed -> demoted while a healthy candidate exists
    assert F.select_offline(pk, F.K_RANGE) == 4
    allc = _per_k([2100, 2000, 1900], collapsed=True)
    assert F.select_offline({**allc, "5": _k(0, ok=False), "6": _k(0, ok=False)}, F.K_RANGE) == 4        # every candidate collapsed: the lowest BIC among them
    assert F.select_offline({k: _k(0, ok=False) for k in map(str, F.K_RANGE)}, F.K_RANGE) is None


def test_pattern_p_needs_a_strict_fall_to_four_and_four_selected():
    assert F.pattern_p(_per_k([2100, 2000, 1900, 1950, 2000])) is True
    assert F.pattern_p(_per_k([2100, 2000, 1900, 1800, 1700])) is True                      # P looks at the old range only; the cap question is separate
    assert F.pattern_p(_per_k([2100, 2000, 2000, 1950, 2000])) is False                      # a tie 3 = 4 is not a strict fall
    assert F.pattern_p(_per_k([2100, 2100, 1900, 1950, 2000])) is False                      # a tie 2 = 3 is not a strict fall (K = 4 is still the lowest)
    assert F.pattern_p(_per_k([2100, 2000, 2050, 1950, 2000])) is False                      # not monotone
    assert F.pattern_p(_per_k([2000, 2100, 2200, 2300, 2400])) is False
    pk = _per_k([2100, 2000, 1900, 1950, 2000])
    pk["4"]["collapsed"] = True                                                             # selected K on {2,3,4} would be 3 (K = 4 is demoted)
    assert F.pattern_p(pk) is False
    pk = _per_k([2100, 2000, None, 1950, 2000])
    assert F.pattern_p(pk) is False                                                         # K = 4 did not converge


def test_heldout_best_ignores_non_finite_and_unconverged():
    pk = _per_k([2100, 2000, 1900, 1950, 2000])
    for k, h in zip(F.K_RANGE, (-9.5, -9.1, -9.3, -9.0, -9.4)):
        pk[str(k)]["heldout"] = h
    assert F.heldout_best(pk) == 5
    pk["5"]["heldout_finite"] = False
    assert F.heldout_best(pk) == 3
    pk["3"] = _k(0, ok=False)
    assert F.heldout_best(pk) == 4
    assert F.heldout_best(pk, ks=(5,)) is None


def test_wilson_interval():
    lo, hi = F.wilson(3, 18)
    assert lo == pytest.approx(0.0586, abs=2e-3) and hi == pytest.approx(0.3918, abs=2e-3)
    assert F.wilson(0, 18)[0] == pytest.approx(0.0, abs=1e-9) and np.isnan(F.wilson(0, 0)[0])


def _rec(user, per_k, planted=3, t_train=120, arm="A", stratum="easy"):
    return dict(job=dict(user=user, stratum=stratum, planted_k=planted, t_train=t_train, arm=arm), ok=True, per_k=per_k, single_gaussian=-9.6, sep=1.0, seconds=1.0)


def test_cell_summary_counts_the_declared_quantities():
    p_stays = _per_k([2100, 2000, 1900, 1950, 2000])                   # P, selected 4 on both ranges -> cap NOT the reason
    p_moves = _per_k([2100, 2000, 1900, 1850, 1900])                   # P, selected 4 on {2,3,4}, 5 on {2..6} -> MOVES, cap IS the reason
    right = _per_k([2100, 1900, 1950, 2000, 2050])                     # selects 3 on both
    for per_k in (p_stays, p_moves, right):
        for k in F.K_RANGE:
            per_k[str(k)]["heldout"] = -9.0 - 0.1 * abs(k - 3)         # held-out best is K = 3
    s = F.cell_summary([_rec(1, p_stays), _rec(2, p_moves), _rec(3, right)])
    assert s["n"] == 3 and s["P"] == 2 and s["P_users"] == [1, 2] and s["moves"] == 1 and s["cap_reason"] == 1
    assert s["sel_old"] == {4: 2, 3: 1} and s["sel_new"] == {4: 1, 5: 1, 3: 1}
    assert s["over_old"] == 2 and s["over_new"] == 2 and s["under_new"] == 0
    assert s["n_heldout"] == 3 and s["agree_heldout"] == 1                                  # only the user who selected 3 agrees with the held-out best 3
    assert s["heldout_loss"] == [pytest.approx(0.1), pytest.approx(0.2), pytest.approx(0.0)]


def test_per_k_table_uses_per_user_differences_to_k2():
    r1 = _per_k([2100, 2000, 1900, 1950, 2000])
    r2 = _per_k([2200, 2150, 2100, 2160, 2300])
    rows = F.per_k_table([_rec(1, r1), _rec(2, r2)])
    assert [r["k"] for r in rows] == list(F.K_RANGE)
    assert rows[0]["med_dbic"] == 0.0 and rows[1]["med_dbic"] == pytest.approx((-100 + -50) / 2)
    assert rows[2]["med_dbic"] == pytest.approx((-200 + -100) / 2)
    assert rows[2]["min_bic_share"] == 1.0 and rows[0]["nonconv"] == 0
    r3 = _per_k([2100, 2000, None, 1950, 2000])
    assert F.per_k_table([_rec(3, r3)])[2]["nonconv"] == 1


def test_cause_verdicts_follow_the_declared_two_thirds_and_three_users_rules():
    pP = _per_k([2100, 2000, 1900, 1950, 2000])
    pN = _per_k([2000, 2100, 2200, 2300, 2400])
    base = [_rec(u, pP) for u in range(1, 5)] + [_rec(u, pN) for u in range(5, 19)]                              # P in 4 users of arm A
    off_ok = [_rec(u, pN, arm="B") for u in range(1, 19)]                                                         # turning ar off removes all 4
    off_two = [_rec(u, pP if u <= 2 else pN, arm="B") for u in range(1, 19)]                                      # removes 2 of 4: below two thirds
    off_three = [_rec(u, pP if u <= 1 else pN, arm="B") for u in range(1, 19)]                                    # removes 3 of 4: 0.75 >= two thirds
    for recs, expect in ((off_ok, "a cause (necessity)"), (off_two, "UNKNOWN"), (off_three, "a cause (necessity)")):
        _, js = F.analyze(base + recs)
        assert js["causes"][0][4].startswith(expect), (expect, js["causes"])
    few = [_rec(u, pP) for u in range(1, 3)] + [_rec(u, pN) for u in range(3, 19)]                               # P in only 2 users of arm A: not reproduced, so no necessity claim
    _, js = F.analyze(few + off_ok)
    assert js["causes"][0][4].startswith("UNKNOWN")
    suff_yes = [_rec(u, pP if u <= 3 else pN, arm="E") for u in range(1, 19)]
    suff_no = [_rec(u, pP if u <= 2 else pN, arm="E") for u in range(1, 19)]
    a_none = [_rec(u, pN) for u in range(1, 19)]
    assert F.analyze(a_none + suff_yes)[1]["causes"][0][4].startswith("a cause (sufficiency)")
    assert F.analyze(a_none + suff_no)[1]["causes"][0][4].startswith("UNKNOWN")
    a_two = [_rec(u, pP if u <= 2 else pN) for u in range(1, 19)]
    assert F.analyze(a_two + suff_yes)[1]["causes"][0][4].startswith("a cause (sufficiency)")                     # at most 2 in arm A is still "absent"
    a_three = [_rec(u, pP if u <= 3 else pN) for u in range(1, 19)]
    assert F.analyze(a_three + suff_yes)[1]["causes"][0][4].startswith("UNKNOWN")                                 # 3 in arm A: not absent


def test_analyze_prints_the_words_and_is_json_serialisable():
    pP = _per_k([2100, 2000, 1900, 1850, 1900])
    recs = [_rec(u, pP) for u in range(1, 6)]
    text, js = F.analyze(recs)
    assert "REPRODUCED" in text and "not reproduced" not in text
    assert "the cap IS the reason" in text and "MOVES" in text and "single Gaussian" in text
    json.dumps(js, default=str)
    text, _ = F.analyze([_rec(u, _per_k([2000, 2100, 2200, 2300, 2400])) for u in range(1, 6)])
    assert "not reproduced" in text and "IS NOT" not in text.split("cap is the reason")[0] if "cap is the reason" in text else True


# ------------------------------------------------------------------------------------------------- data and the real fit path
def _job(arm, planted=3, t_train=60, user=12001, stratum="easy"):
    return dict(user=user, stratum=stratum, planted_k=planted, t_train=t_train, arm=arm)


def test_the_arms_change_only_what_they_declare():
    a, b, c, d = (F.make_data(_job(x)) for x in "ABCD")
    assert a["X"].shape == (90, 7) and a["t_train"] == 60
    assert np.array_equal(a["labels"], b["labels"]) and np.array_equal(a["day_missing"], b["day_missing"]) and np.array_equal(a["day_missing"], c["day_missing"])
    assert not np.array_equal(a["X"], b["X"], equal_nan=True)                                # ar 0 changes the noise
    nan_a = np.isnan(a["X"]).any(axis=1) & ~a["day_missing"]
    assert not nan_a.any() and not (np.isnan(b["X"]).any(axis=1) & ~b["day_missing"]).any()            # arms A and B fill single missing cells with 0
    assert (np.isnan(c["X"]).any(axis=1) & ~c["day_missing"]).any() and (np.isnan(d["X"]).any(axis=1) & ~d["day_missing"]).any()    # C and D keep them missing
    filled = np.isnan(c["X"]) & ~a["day_missing"][:, None]
    assert np.all(a["X"][filled] == 0.0)                                                 # the pipeline stand-in is exactly 0 in the z scale
    assert np.allclose(np.nan_to_num(c["X"], nan=0.0)[~a["day_missing"]], a["X"][~a["day_missing"]])       # arm C is arm A with the filled cells left missing
    assert a["sep"] == b["sep"] == c["sep"]
    e = F.make_data(_job("E"))
    assert np.array_equal(e["labels"], a["labels"]) and not np.array_equal(e["X"], a["X"], equal_nan=True)


def test_the_scaler_is_the_train_scaler_only():
    # arm C keeps missing cells missing, so over the TRAIN rows every feature has exactly mean 0 and standard deviation 1 (the scaler of the train days); the test rows are not centred
    d = F.make_data(_job("C", t_train=60))
    tr, te = d["X"][:60], d["X"][60:]
    assert np.allclose(np.nanmean(tr, axis=0), 0.0, atol=1e-9) and np.allclose(np.nanstd(tr, axis=0), 1.0, atol=1e-9)
    assert np.abs(np.nanmean(te, axis=0)).max() > 1e-3
    t2 = F.make_data(_job("A", t_train=60, user=12002))
    assert d["X"].shape == t2["X"].shape and not np.array_equal(d["X"], t2["X"], equal_nan=True)


def test_the_offline_rule_equals_select_k_by_bic_on_small_fits():
    from backbone.hssm.fitting import select_k_by_bic
    job = _job("A", t_train=60, stratum="hard", user=12001)
    d = F.make_data(job)
    X = d["X"]
    per_k = {str(k): F.fit_one_k(X[:60], X, 60, d["day_missing"], k, job["user"], n_init=2, n_iter=100, bypass=True) for k in F.OLD_RANGE}
    model, report = select_k_by_bic(X[:60], 7, k_candidates=F.OLD_RANGE, n_init=2, n_iter=100, base_seed=job["user"], bypass_init_gate=True)
    for k in F.OLD_RANGE:
        if per_k[str(k)]["ok"]:
            assert per_k[str(k)]["bic"] == pytest.approx(report["bic_by_k"][k], rel=0, abs=1e-9)
        else:
            assert report["bic_by_k"][k] == float("inf")
    assert F.select_offline({**per_k, "5": _k(0, ok=False), "6": _k(0, ok=False)}, F.OLD_RANGE) == report["selected_k"]
    assert per_k["3"]["n_params"] == 53 and per_k["4"]["n_params"] == 75 and per_k["2"]["n_params"] == 33     # (K-1) + K(K-2) + 2KF + 2K at F = 7
    assert per_k["3"]["n_obs"] < 60 and per_k["3"]["n_cells"] == int((~np.isnan(X[:60])).sum())               # n_obs counts days with at least half the features present (this window has a missing day), n_cells the observed cells


def test_a_non_converging_candidate_is_recorded_not_raised(monkeypatch):
    import backbone.hssm.fitting as fitting
    d = F.make_data(_job("A", t_train=60))

    def boom(*a, **k):
        raise fitting.FittingConvergenceError("none converged")
    monkeypatch.setattr(fitting, "fit_with_random_restarts", boom)
    rec = F.fit_one_k(d["X"][:60], d["X"], 60, d["day_missing"], 4, 12001, n_init=2, n_iter=5, bypass=True)
    assert rec["ok"] is False and rec["n_converged"] == 0 and "FittingConvergenceError" in rec["error"]


def test_run_jobs_is_resumable_and_main_analyze_prints(tmp_path, capsys, monkeypatch):
    pP = _per_k([2100, 2000, 1900, 1950, 2000])
    jobs = F.jobs_for_cell("3:120:A")[:3]
    out = tmp_path / "fits.jsonl"
    calls = []

    def fake_fit(job):
        calls.append(job["user"])
        return dict(job=job, ok=True, per_k=pP, single_gaussian=-9.6, sep=1.0, seconds=0.1)
    monkeypatch.setattr(F, "fit_job", fake_fit)

    class _Pool:                                                                       # no real processes in the test
        def __init__(self, *a, **k): pass
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def imap_unordered(self, fn, items): return map(fn, items)
    import multiprocessing as mp
    monkeypatch.setattr(mp, "Pool", _Pool)
    F.run_jobs(jobs, str(out), workers=2)
    F.run_jobs(jobs, str(out), workers=2)
    assert calls == [j["user"] for j in jobs]                                           # the second call found everything done
    assert len(F.load_records(out)) == 3
    res = tmp_path / "res.txt"
    assert F.main(["x", "analyze", str(out), str(res)]) == 0
    assert "P (pattern) users: 3 of 3" in res.read_text() and res.with_suffix(".json").exists()
    assert "cap is the reason" in capsys.readouterr().out


# ------------------------------------------------------------------------------------------------- WP11 additions: the new arms, the alternative criteria, the necessity pair LD / L
def test_the_noise_arms_keep_labels_and_missingness_and_change_only_the_noise():
    a = F.make_data(_job("A", t_train=60, user=12013))
    for arm in ("W", "H", "S", "E", "G"):
        d = F.make_data(_job(arm, t_train=60, user=12013))
        assert np.array_equal(d["labels"], a["labels"]) and np.array_equal(d["day_missing"], a["day_missing"]), arm
        assert np.array_equal(np.isnan(d["X"]), np.isnan(a["X"])), arm              # the same cells are present; only values change
        assert not np.array_equal(d["X"], a["X"], equal_nan=True), arm
    for arm in ("L", "X", "LD"):
        d = F.make_data(_job(arm, t_train=60, user=12013))
        assert not np.array_equal(d["labels"], a["labels"]), arm                     # the dwell structure changes the planted path
    assert np.array_equal(F.make_data(_job("L", user=12013))["labels"], F.make_data(_job("LD", user=12013))["labels"])
    assert np.array_equal(F.make_data(_job("L", user=12013))["X"], F.make_data(_job("LD", user=12013))["X"], equal_nan=True)      # LD differs from L only in the fit's Dmax


def test_dwell_arms_have_the_declared_dwell_lengths():
    def runs(lab):
        cut = np.r_[0, np.flatnonzero(np.diff(lab)) + 1, len(lab)]
        return np.diff(cut)
    long_runs = np.concatenate([runs(F.make_data(_job("L", t_train=240, user=u))["labels"])[1:-1] for u in range(12013, 12019)])
    short_runs = np.concatenate([runs(F.make_data(_job("X", t_train=240, user=u))["labels"])[1:-1] for u in range(12013, 12019)])
    assert long_runs.min() >= 10 and long_runs.max() <= 70 and np.median(long_runs) > 20
    assert short_runs.min() >= 2 and short_runs.max() <= 10 and np.median(short_runs) < 8


def test_the_residual_transforms_have_unit_variance_and_the_declared_shape():
    # the production functions at scale: scale-mixture t(4) has variance 1 and heavy tails; the log-normal with s = 0.6 has mean 0, variance 1, skewness near 2.3
    from scipy import stats
    rng = np.random.default_rng(0)
    r = rng.standard_normal(400000)
    t = F.heavy_tail(r, 4.0, np.random.default_rng(1))
    assert t.var() == pytest.approx(1.0, abs=0.06) and stats.kurtosis(t) > 4.0 and abs(t.mean()) < 0.01
    ln = F.lognormal_skew(r, 0.6)
    assert ln.mean() == pytest.approx(0.0, abs=0.01) and ln.var() == pytest.approx(1.0, abs=0.02) and stats.skew(ln) == pytest.approx(2.28, abs=0.15)
    assert np.allclose(F.lognormal_skew(np.zeros(3), 0.6), (1.0 - np.exp(0.18)) / np.sqrt(np.exp(0.36) * (np.exp(0.36) - 1.0)))
    w = F.weekly_cycle(70, 12013, 7)
    assert w.shape == (70, 7) and np.abs(w).max() <= 1.0 and np.allclose(w[7:], w[:-7])                 # unit amplitude, period 7 exactly
    assert not np.allclose(w[:, 0], w[:, 1])                                                               # a phase per feature
    assert np.array_equal(F.weekly_cycle(70, 12013, 7), w) and not np.array_equal(F.weekly_cycle(70, 12014, 7), w)
    # in the data: the heavy-tailed arm has heavier tails, the skewed arm a larger skew of the standardised values of a feature than arm A (a long stream, easy user)
    a, h, sk = (F.make_data(_job(x, t_train=240, user=12013)) for x in "AHS")
    def col(d, f=2):
        x = d["X"][:240, f]
        return x[~np.isnan(x) & (x != 0.0)]
    assert stats.kurtosis(col(h)) > stats.kurtosis(col(a)) - 0.2 and stats.skew(col(sk)) > stats.skew(col(a))


def test_the_weekly_arm_adds_a_period_seven_component():
    a = F.make_data(_job("A", t_train=240, user=12013))
    w = F.make_data(_job("W", t_train=240, user=12013))
    diff = np.where(np.isnan(a["X"]) | np.isnan(w["X"]), np.nan, w["X"] - a["X"])
    d0 = diff[:, 0]
    ok = ~np.isnan(d0)
    t = np.arange(len(d0))
    # the added component is a sinusoid of period 7: its lag-7 autocorrelation is 1 (up to the z-scoring scale), its lag-3 autocorrelation is not
    x = d0[ok & np.roll(ok, 7)]
    lag7 = np.corrcoef(d0[7:][ok[7:] & ok[:-7]], d0[:-7][ok[7:] & ok[:-7]])[0, 1]
    lag1 = np.corrcoef(d0[1:][ok[1:] & ok[:-1]], d0[:-1][ok[1:] & ok[:-1]])[0, 1]
    assert lag7 > 0.9 and lag1 < 0.8 and len(x) > 100 and t.size == 270            # (a period-7 sinusoid has lag-1 autocorrelation cos(2 pi / 7) = 0.62; z-scoring rescales the two arms differently, so lag 7 is near 1, not exactly 1)


def test_the_alternative_criteria_and_the_multiplier_scan():
    import math
    r = dict(k=4, ok=True, ll=-900.0, n_params=75, n_obs=117, n_cells=700, collapsed=False)
    assert F.crit_value(r, "bic") == pytest.approx(1800.0 + 75 * math.log(117))
    assert F.crit_value(r, "bic_cells") == pytest.approx(1800.0 + 75 * math.log(700))
    assert F.crit_value(r, "bic_legacy") == pytest.approx(1800.0 + 79 * math.log(117))             # K(K-1) transitions instead of K(K-2): +K parameters
    assert F.crit_value(r, "aic") == pytest.approx(1800.0 + 150.0)
    assert F.crit_value(r, "bic", 2.0) == pytest.approx(1800.0 + 2 * 75 * math.log(117))
    with pytest.raises(ValueError):
        F.crit_value(r, "hqc")
    # a user whose loglik keeps rising: K = 4 wins at multiplier 1, K = 3 at a heavier penalty
    def mk(k, ll):
        return dict(k=k, ok=True, ll=ll, n_params=33 + 20 * (k - 2) + (k - 2) ** 2, n_obs=100, n_cells=600, collapsed=False, heldout=-9.0, heldout_finite=True)
    pk = {str(k): mk(k, ll) for k, ll in zip(F.K_RANGE, (-1000.0, -930.0, -870.0, -862.0, -858.0))}
    assert F.select_offline(pk, F.K_RANGE, "bic", 1.0) == 4
    assert F.multiplier_needed(pk, 3) == 1.25 and F.multiplier_needed(pk, 3, exact=True) == 1.25
    assert F.multiplier_needed(pk, 2, exact=True) == 1.5
    for c in F.CRITERIA:
        assert F.select_offline(pk, F.K_RANGE, c) in F.K_RANGE
    assert F.select_offline(pk, F.K_RANGE, "bic_cells") <= F.select_offline(pk, F.K_RANGE, "bic")         # a heavier penalty never selects a larger K here


def test_cell_summary_counts_the_criteria_columns():
    def mk(k, ll):
        return dict(k=k, ok=True, ll=ll, n_params=33 + 20 * (k - 2) + (k - 2) ** 2, n_obs=100, n_cells=600, collapsed=False, heldout=-9.0 - 0.1 * abs(k - 3), heldout_finite=True)
    def user(lls):
        pk = {str(k): mk(k, ll) for k, ll in zip(F.K_RANGE, lls)}
        for k in F.K_RANGE:
            pk[str(k)]["bic"] = F.crit_value(pk[str(k)], "bic")
        return pk
    p_user = user((-1000.0, -930.0, -870.0, -862.0, -858.0))       # P user: BIC falls to K = 4
    ok_user = user((-1000.0, -900.0, -895.0, -893.0, -892.0))      # selects K = 3
    s = F.cell_summary([_rec(1, p_user), _rec(2, ok_user)])
    assert s["P"] == 1 and s["P_users"] == [1] and s["by_crit"]["bic"]["over"] == 1 and s["by_crit"]["bic"]["P_over"] == 1
    assert s["by_crit"]["bic"]["equal"] == 1 and s["by_crit"]["heldout"]["equal"] == 2                      # the held-out best is K = 3 for both users
    assert s["by_crit"]["bic_cells"]["over"] <= s["by_crit"]["bic"]["over"]
    assert s["mult_over"] == [1.25] and s["mult_exact"] == [1.25]


def test_the_dmax_pair_ld_against_l_follows_the_two_thirds_rule():
    pP = _per_k([2100, 2000, 1900, 1950, 2000])
    pN = _per_k([2000, 2100, 2200, 2300, 2400])
    a_none = [_rec(u, pN) for u in range(1, 19)]
    l_cell = [_rec(u, pP if u <= 6 else pN, arm="L") for u in range(1, 19)]                                 # L shows P in 6 users (A has none: sufficiency)
    ld_removes = [_rec(u, pP if u <= 1 else pN, arm="LD") for u in range(1, 19)]                           # 5 of 6 removed
    ld_keeps = [_rec(u, pP if u <= 3 else pN, arm="LD") for u in range(1, 19)]                             # 3 of 6 removed
    res = F.analyze(a_none + l_cell + ld_removes)[1]["causes"]
    by_arm = {c[2]: c for c in res}
    assert by_arm["L"][4].startswith("a cause (sufficiency)") and by_arm["LD"][4].startswith("a cause (necessity)")
    assert by_arm["LD"][3].startswith("P in arm L 6 users")                                                  # LD is compared with L, not with A
    res = F.analyze(a_none + l_cell + ld_keeps)[1]["causes"]
    assert {c[2]: c for c in res}["LD"][4].startswith("UNKNOWN")


def test_fit_one_k_uses_the_production_seeds_and_settings(monkeypatch):
    import backbone.hssm.fitting as fitting
    seen = {}
    real = fitting.fit_with_random_restarts

    def spy(X, n_regimes, n_features, **kw):
        seen["K"], seen["kw"] = n_regimes, kw
        return real(X, n_regimes=n_regimes, n_features=n_features, **{**kw, "n_init": 2, "n_iter": 5, "bypass_init_gate": True})
    monkeypatch.setattr(fitting, "fit_with_random_restarts", spy)
    d = F.make_data(_job("A", t_train=60, user=12013))
    F.fit_one_k(d["X"][:60], d["X"], 60, d["day_missing"], 4, 12013)
    assert seen["K"] == 4 and seen["kw"]["base_seed"] == 12013 + 4 * 1000 and seen["kw"]["n_init"] == 10 and seen["kw"]["n_iter"] == 100 and seen["kw"]["max_duration"] == 45


def test_fit_job_fits_k_two_to_six_with_the_arms_dmax_and_a_single_gaussian_only_for_filled_arms(monkeypatch):
    calls = []

    def fake(Xtr, Xall, t_train, day_missing, K, user, **kw):
        calls.append((K, user, kw.get("max_duration"), Xtr.shape))
        return dict(k=K, ok=False, error="stub", n_converged=0)
    monkeypatch.setattr(F, "fit_one_k", fake)
    rec = F.fit_job(dict(user=12013, stratum="easy", planted_k=3, t_train=60, arm="LD"))
    assert rec["ok"] and [c[0] for c in calls] == [2, 3, 4, 5, 6] and {c[1] for c in calls} == {12013} and {c[2] for c in calls} == {60} and {c[3] for c in calls} == {(60, 7)}
    assert rec["single_gaussian"] is not None and list(rec["per_k"]) == ["2", "3", "4", "5", "6"]
    calls.clear()
    rec = F.fit_job(dict(user=12013, stratum="easy", planted_k=3, t_train=60, arm="A"))
    assert {c[2] for c in calls} == {45}
    rec = F.fit_job(dict(user=12013, stratum="easy", planted_k=3, t_train=60, arm="C"))
    assert rec["single_gaussian"] is None                                           # the full-covariance comparator needs complete rows
    bad = F.fit_job(dict(user=12013, stratum="easy", planted_k=3, t_train=60, arm="Z"))
    assert bad["ok"] is False and "KeyError" in bad["error"]


# ------------------------------------------------------------------------------------------------- criteria Part 1b / 1c: the readings of the explanations
def _user(lls, planted=3, user=1, arm="A", n_cells=600, t_train=120):
    pk = {}
    for k, ll in zip(F.K_RANGE, lls):
        pk[str(k)] = dict(k=k, ok=True, ll=ll, n_params=33 + 20 * (k - 2) + (k - 2) ** 2, n_obs=100, n_cells=n_cells, collapsed=False, heldout=-9.0, heldout_finite=True,
                         min_eff=5.0, min_sep=1.0, n_var_floor=0, n_converged=10, n_test_days=30)
        pk[str(k)]["bic"] = F.crit_value(pk[str(k)], "bic")
    return _rec(user, pk, planted=planted, arm=arm, t_train=t_train)


P_FIX = (-1000.0, -900.0, -846.0, -840.0, -836.0)         # P; the heavier ln(cells) penalty selects 3
P_STUCK = (-1000.0, -900.0, -820.0, -815.0, -810.0)       # P; every alternative still selects 4; K = 3 is reached with multiplier 2
P_HUGE = (-1000.0, -930.0, -700.0, -690.0, -680.0)        # P; no scanned multiplier gives exactly K = 3
P_SIX = (-1000.0, -600.0, -350.0, -347.0, -345.0)         # P; the multiplier at which K = 3 is selected is 6 (above 4, below the largest scanned value 8)
CLEAN = (-1000.0, -870.0, -866.0, -864.0, -863.0)         # selects 3 everywhere
UNDER_CELLS = (-1000.0, -950.0, -945.0, -943.0, -942.0)   # BIC selects 3, bic_cells and bic_legacy select 2


def test_the_fixture_users_behave_as_the_readings_assume():
    assert F.pattern_p(_user(P_FIX)["per_k"]) and F.pattern_p(_user(P_STUCK)["per_k"]) and F.pattern_p(_user(P_HUGE)["per_k"]) and not F.pattern_p(_user(CLEAN)["per_k"])
    assert F.select_offline(_user(P_FIX)["per_k"], F.K_RANGE, "bic_cells") == 3 and F.select_offline(_user(P_STUCK)["per_k"], F.K_RANGE, "bic_cells") == 4
    assert F.select_offline(_user(UNDER_CELLS)["per_k"], F.K_RANGE) == 3 and F.select_offline(_user(UNDER_CELLS)["per_k"], F.K_RANGE, "bic_cells") == 2
    assert F.multiplier_needed(_user(P_STUCK)["per_k"], 3, exact=True) == 2.0 and F.multiplier_needed(_user(P_HUGE)["per_k"], 3, exact=True) is None
    assert F.pattern_p(_user(P_SIX)["per_k"]) and F.multiplier_needed(_user(P_SIX)["per_k"], 3, exact=True) == 6.0


def test_arm_reading_follows_the_declared_thresholds():
    clean = [_user(CLEAN, user=u) for u in range(18)]
    def cell(n_p, n_over_extra=0):
        return [_user(P_FIX if u < n_p else CLEAN, user=u, arm="W") for u in range(18)]
    assert F.arm_reading(cell(3), clean) == "SUPPORTED"
    assert F.arm_reading(cell(2), clean) == "REFUTED"
    base2 = [_user(P_FIX if u < 2 else CLEAN, user=u) for u in range(18)]
    assert F.arm_reading(cell(3), base2) == "SUPPORTED"                               # arm A with 2 P users still counts as "at most 2"
    base3 = [_user(P_FIX if u < 3 else CLEAN, user=u) for u in range(18)]
    assert F.arm_reading(cell(5), base3) == "INCONCLUSIVE"                             # arm A already has 3: the arm does not stand out
    assert F.arm_reading(cell(3), base3) == "INCONCLUSIVE"                             # 3 P users in the arm is not "at most 2": not REFUTED either
    assert F.arm_reading(cell(2), clean) == "REFUTED" and F.arm_reading(cell(0), clean) == "REFUTED"
    # at most 2 P users but more than 2 users above the planted K: not REFUTED (over-selection to K = 5 or 6 is not a P user)
    over5 = (-1000.0, -900.0, -899.0, -700.0, -690.0)                                  # selects 5: BIC(3) < BIC(4), so not P, but over-selects
    arm = [_user(over5, user=u, arm="W") for u in range(3)] + [_user(CLEAN, user=u, arm="W") for u in range(3, 18)]
    assert F.select_offline(arm[0]["per_k"], F.K_RANGE) > 3 and not F.pattern_p(arm[0]["per_k"])
    assert F.arm_reading(arm, clean) == "INCONCLUSIVE"                                  # 3 over-selecting users against 0 in arm A (> 0 + 2)
    assert F.arm_reading(arm[:2] + [_user(CLEAN, user=u, arm="W") for u in range(2, 18)], clean) == "REFUTED"      # 2 over-selecting users: within the 2 allowed


def test_explanation_reading_aggregates_its_arms():
    assert F.explanation_reading({}) == "NOT RUN"
    assert F.explanation_reading({"E": "SUPPORTED", "W": "REFUTED"}) == "SUPPORTED"
    assert F.explanation_reading({"E": "REFUTED", "W": "REFUTED"}) == "REFUTED at the declared strength"
    assert F.explanation_reading({"E": "REFUTED", "W": "INCONCLUSIVE"}) == "INCONCLUSIVE"
    assert F.explanation_reading({"E": "REFUTED"}) == "REFUTED at the declared strength"                 # one arm run, refuted
    assert F.explanation_reading({"H": "INCONCLUSIVE"}) == "INCONCLUSIVE"


def test_penalty_cell_reading_branches():
    def cell(lls, n=4, arm="W"):
        return [_user(lls, user=u, arm=arm) for u in range(n)] + [_user(CLEAN, user=u, arm=arm) for u in range(n, 18)]
    base = [_user(CLEAN, user=u) for u in range(18)]
    assert F.penalty_cell_reading(cell(P_FIX), base) == "SUPPORTED"
    assert F.penalty_cell_reading(cell(P_STUCK), base) == "INCONCLUSIVE"
    assert F.penalty_cell_reading(cell(P_HUGE), base) == "REFUTED"
    assert F.penalty_cell_reading(cell(P_FIX, n=2), base) == "UNTESTED"                                  # fewer than 3 users that are P
    # the side condition: the heavier penalty may not add more than 2 under-selected users in arm A
    base_under = [_user(UNDER_CELLS, user=u) for u in range(3)] + [_user(CLEAN, user=u) for u in range(3, 18)]
    assert F.penalty_cell_reading(cell(P_FIX), base_under) == "INCONCLUSIVE"                             # 3 extra under-selected users block SUPPORTED; the multiplier needed is 1.25
    base_under2 = [_user(UNDER_CELLS, user=u) for u in range(2)] + [_user(CLEAN, user=u) for u in range(2, 18)]
    assert F.penalty_cell_reading(cell(P_FIX), base_under2) == "SUPPORTED"                               # 2 extra are allowed
    # one third of the P users may still be over-selected, not more: 6 P users, 2 of which the heavier penalty does not fix
    mixed = [_user(P_FIX, user=u) for u in range(4)] + [_user(P_STUCK, user=u) for u in range(4, 6)] + [_user(CLEAN, user=u) for u in range(6, 18)]
    assert F.penalty_cell_reading(mixed, base) == "SUPPORTED"
    mixed3 = [_user(P_FIX, user=u) for u in range(3)] + [_user(P_STUCK, user=u) for u in range(3, 6)] + [_user(CLEAN, user=u) for u in range(6, 18)]
    assert F.penalty_cell_reading(mixed3, base) == "INCONCLUSIVE"                                         # 3 of 6 still over: more than a third
    # the median of the multipliers (infinite counts as infinite): 2 of 4 users with no multiplier is a median above 4
    half = [_user(P_HUGE, user=u) for u in range(2)] + [_user(P_STUCK, user=u) for u in range(2, 4)] + [_user(CLEAN, user=u) for u in range(4, 18)]
    assert F.penalty_cell_reading(half, base) == "REFUTED"
    third = [_user(P_HUGE, user=u) for u in range(1)] + [_user(P_STUCK, user=u) for u in range(1, 4)] + [_user(CLEAN, user=u) for u in range(4, 18)]
    assert F.penalty_cell_reading(third, base) == "INCONCLUSIVE"                                          # median 2.0
    six = [_user(P_SIX, user=u) for u in range(4)] + [_user(CLEAN, user=u) for u in range(4, 18)]
    assert F.penalty_cell_reading(six, base) == "REFUTED"                                                 # median multiplier 6: above 4 (a mutated limit of 8 would not refute)
    assert F.penalty_explanation_reading({"120:A": "UNTESTED"}) == "UNTESTED" and F.penalty_explanation_reading({}) == "UNTESTED"
    assert F.penalty_explanation_reading({"120:A": "UNTESTED", "120:S": "SUPPORTED"}) == "SUPPORTED"
    assert F.penalty_explanation_reading({"120:S": "REFUTED", "240:A": "UNTESTED"}) == "REFUTED"
    assert F.penalty_explanation_reading({"120:S": "REFUTED", "120:H": "INCONCLUSIVE"}) == "INCONCLUSIVE"
    assert F.penalty_explanation_reading({"120:S": "SUPPORTED", "120:H": "INCONCLUSIVE"}) == "SUPPORTED"          # any supported cell is enough
    assert F.penalty_explanation_reading({"120:S": "REFUTED", "120:G": "REFUTED"}) == "REFUTED"


def test_analyze_reports_the_four_explanations():
    recs = ([_user(CLEAN, user=u) for u in range(18)] + [_user(P_FIX if u < 5 else CLEAN, user=u, arm="S") for u in range(18)] + [_user(CLEAN, user=u, arm="E") for u in range(18)]
            + [_user(CLEAN, user=u, arm="W") for u in range(18)])
    text, js = F.analyze(recs)
    assert "readings of the four explanations" in text
    r = js["readings"]
    assert r["(b) non-Gaussian emissions (heavy tails, skew)"]["reading"] == "SUPPORTED" and r["(b) non-Gaussian emissions (heavy tails, skew)"]["arms"] == {"S": "SUPPORTED"}
    assert r["(a) a within-regime drift or weekly cycle"]["reading"] == "REFUTED at the declared strength" and r["(a) a within-regime drift or weekly cycle"]["arms"] == {"E": "REFUTED", "W": "REFUTED"}
    assert r["(c) the duration structure"]["reading"] == "NOT RUN"
    assert r["(d) the BIC penalty itself"]["reading"] == "SUPPORTED" and r["(d) the BIC penalty itself"]["arms"]["120:S"] == "SUPPORTED"
    # the control cells (planted K != 3) never enter the readings
    ctl = [_user(P_FIX, planted=4, user=u, t_train=240) for u in range(18)] + [_user(P_FIX, planted=4, user=u, arm="H") for u in range(18)]
    _, js2 = F.analyze(recs + ctl)
    assert set(js2["readings"]["(d) the BIC penalty itself"]["arms"]) == {"120:A", "120:S", "120:E", "120:W"}          # the planted-K = 4 control cells (240:A and 120:H) are not read
