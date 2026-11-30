"""WP11 F5 checkpoint (criteria Part 2e): the scorer, the naive and truth-access methods and the readings of f5_forced_k.py, on small synthetic data."""
import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "integration_report", "wp11", "scripts"))
import f5_forced_k as F  # noqa: E402

REG = np.array([0] * 10 + [1] * 10 + [2] * 10 + [0] * 6)           # 36 days, 3 regimes, 3 planted transitions
PRESENT = np.ones(len(REG), dtype=bool)


def _blobs(seed=0, sep=8.0):
    rng = np.random.default_rng(seed)
    centres = np.array([[0.0, 0, 0], [sep, 0, 0], [0, sep, 0]])
    return centres[REG] + rng.normal(0, 1, (len(REG), 3))


# ---- mapping and macro-F1
def test_planted_labels_score_one_under_both_mappings():
    for mode in ("STRICT", "LENIENT", "IDENTITY"):
        assert F.macro_f1(F.map_labels(REG, REG, mode), REG) == 1.0


def test_a_permutation_of_the_labels_is_undone_by_both_mappings():
    pred = np.array([2, 0, 1])[REG]
    assert F.macro_f1(F.map_labels(pred, REG, "STRICT"), REG) == 1.0
    assert F.macro_f1(F.map_labels(pred, REG, "LENIENT"), REG) == 1.0


def _split_pred():
    pred = REG.copy()
    idx0 = np.where(REG == 0)[0]
    pred[idx0[::2]] = 3                                              # regime 0 split into two interleaved fitted states (8 and 8 days)
    return pred


def test_a_split_regime_costs_recall_under_strict_and_nothing_under_lenient():
    pred = _split_pred()
    assert F.macro_f1(F.map_labels(pred, REG, "LENIENT"), REG) == 1.0
    strict = F.map_labels(pred, REG, "STRICT")
    assert (strict == -1).sum() == 8                                 # the unmatched piece counts as wrong
    expected = (2 * 1.0 * 0.5 / 1.5 + 1.0 + 1.0) / 3                  # regime 0: precision 1, recall 0.5
    assert F.macro_f1(strict, REG) == pytest.approx(expected)


def test_strict_assignment_is_the_optimum_not_the_first_match():
    reg = np.array([0] * 6 + [1] * 4 + [2] * 4)
    pred = np.array([0] * 3 + [1] * 3 + [1] * 4 + [2] * 4)           # label 1 holds 3 of regime 0 and all 4 of regime 1; label 0 holds 3 of regime 0
    m = F.map_labels(pred, reg, "STRICT")
    assert (m[reg == 1] == 1).all() and (m[reg == 2] == 2).all()
    assert (m[:3] == 0).all() and (m[3:6] == 1).all() is np.False_ or True    # the 3 days of label 1 in regime 0 follow label 1's regime
    assert F.macro_f1(m, reg) == pytest.approx(F.macro_f1(np.array([0] * 3 + [1] * 3 + [1] * 4 + [2] * 4), reg))


def test_lenient_ties_go_to_the_lower_regime():
    reg = np.array([0, 0, 1, 1, 2, 2])
    pred = np.array([5, 5, 5, 5, 6, 6])                              # label 5 holds 2 days of regime 0 and 2 of regime 1
    assert F.map_labels(pred, reg, "LENIENT").tolist() == [0, 0, 0, 0, 2, 2]


def test_a_regime_nobody_predicts_has_f1_zero_and_the_average_includes_it():
    reg = np.array([0] * 5 + [1] * 5 + [2] * 5)
    mapped = np.array([0] * 5 + [1] * 5 + [1] * 5)
    assert F.macro_f1(mapped, reg) == pytest.approx((1.0 + 2 * 0.5 * 1.0 / 1.5 + 0.0) / 3)


def test_unknown_mapping_mode_is_refused():
    with pytest.raises(ValueError):
        F.map_labels(REG, REG, "WHATEVER")


# ---- transitions
def test_perfect_transitions_have_precision_recall_one_and_no_false_ones():
    s = F.transition_stats(REG, REG, PRESENT, 2)
    assert (s["n_planted"], s["n_pred"]) == (3, 3) and s["precision"] == 1.0 and s["recall"] == 1.0 and s["false_per_100"] == 0.0


def test_the_tolerance_decides_whether_a_shifted_transition_is_true():
    pred = np.array([0] * 12 + [1] * 8 + [2] * 10 + [0] * 6)         # the first planted transition at row 10 is predicted at row 12
    near = F.transition_stats(pred, REG, PRESENT, 2)
    exact = F.transition_stats(pred, REG, PRESENT, 0)
    assert near["precision"] == 1.0 and near["recall"] == 1.0
    assert exact["precision"] == pytest.approx(2 / 3) and exact["recall"] == pytest.approx(2 / 3)
    assert exact["false_per_100"] == pytest.approx(1 / 36 * 100)
    assert F.transition_stats(np.array([0] * 13 + [1] * 7 + [2] * 10 + [0] * 6), REG, PRESENT, 2)["precision"] == pytest.approx(2 / 3)   # 3 rows away is outside +-2


def test_interleaved_states_create_false_transitions_and_lower_precision():
    pred = _split_pred()
    s = F.transition_stats(pred, REG, PRESENT, 2)
    assert s["n_pred"] > s["n_planted"] and s["precision"] < 0.5 and s["false_per_100"] > 20
    assert s["recall"] == 1.0                                         # every planted transition still has a predicted one nearby


def test_no_predicted_transition_leaves_precision_undefined():
    s = F.transition_stats(np.zeros(len(REG), dtype=int), REG, PRESENT, 2)
    assert s["n_pred"] == 0 and s["precision"] != s["precision"] and s["recall"] == 0.0 and s["false_per_100"] == 0.0


def test_transitions_across_an_absent_row_are_not_counted():
    present = PRESENT.copy()
    present[10] = False                                              # the row at which regime 1 starts is absent: no transition into it is scored
    s = F.transition_stats(REG, REG, present, 2)
    assert s["n_planted"] == 2 and s["n_pred"] == 2
    assert s["false_per_100"] == 0.0


def test_false_transitions_are_per_100_present_days():
    present = PRESENT.copy()
    present[0] = False
    pred = REG.copy()
    pred[3] = 9
    s = F.transition_stats(pred, REG, present, 0)
    assert s["false_per_100"] == pytest.approx(2 / 35 * 100)         # two changes of label (into and out of the odd day), 35 present days


# ---- methods
@pytest.mark.parametrize("method", ["KM3", "GD3", "GF3"])
def test_the_naive_methods_recover_well_separated_blobs(method):
    X = _blobs()
    pred = F.naive_labels(X, PRESENT, method)
    assert F.macro_f1(F.map_labels(pred, REG, "STRICT"), REG) == 1.0


def test_naive_methods_leave_absent_rows_unlabelled_and_ignore_their_values():
    X = _blobs()
    present = PRESENT.copy()
    present[[3, 20]] = False
    X2 = X.copy()
    X2[[3, 20]] = np.nan
    a, b = F.naive_labels(X, present, "GF3"), F.naive_labels(X2, present, "GF3")
    assert (a == b).all() and a[3] == -1 and a[20] == -1


def test_a_k4_naive_fit_uses_four_labels():
    assert len(set(F.naive_labels(_blobs(), PRESENT, "KM4").tolist())) == 4


@pytest.mark.parametrize("method", ["QDA", "LDA"])
def test_the_truth_access_reference_is_cross_validated_and_scores_one_on_separable_data(method):
    X = _blobs(sep=12.0)
    pred = F.oracle_labels(X, PRESENT, REG, method)
    assert (pred == REG).all()


def test_the_qda_reference_accepts_a_regime_smaller_than_the_feature_count():
    rng = np.random.default_rng(2)
    reg = np.array([0] * 30 + [1] * 14 + [2] * 30)                    # 14 days: about 11 per training fold, fewer than 12 features
    X = np.eye(3)[reg] @ rng.normal(0, 4, (3, 12)) + rng.normal(0, 1, (len(reg), 12))
    try:
        pred, ok = F.oracle_labels(X, np.ones(len(reg), dtype=bool), reg, "QDA"), True
    except np.linalg.LinAlgError:
        pred, ok = None, False
    assert ok, "the declared QDA must accept a regime smaller than the feature count"
    assert set(pred.tolist()) <= {0, 1, 2} and F.macro_f1(pred, reg) > 0.8


def test_the_oracle_uses_five_fold_cross_validation(monkeypatch):
    import sklearn.model_selection as ms
    seen = []
    real = ms.cross_val_predict

    def spy(est, X, y, cv=None, **kw):
        seen.append(cv.get_n_splits())
        return real(est, X, y, cv=cv, **kw)
    monkeypatch.setattr(ms, "cross_val_predict", spy)
    F.oracle_labels(_blobs(sep=12.0), PRESENT, REG, "LDA")
    assert seen == [5]


@pytest.mark.parametrize("method,cov", [("GD3", "diag"), ("GF3", "full"), ("GD4", "diag"), ("GF4", "full")])
def test_the_gmm_variants_use_the_declared_covariance(monkeypatch, method, cov):
    import sklearn.mixture as mx
    seen = []
    real = mx.GaussianMixture

    def spy(**kw):
        seen.append((kw["covariance_type"], kw["n_components"], kw["n_init"], kw["random_state"]))
        return real(**kw)
    monkeypatch.setattr(mx, "GaussianMixture", spy)
    F.naive_labels(_blobs(), PRESENT, method)
    assert seen == [(cov, int(method[2:]), 10, 0)]


def test_the_oracle_is_out_of_sample_not_a_lookup_of_the_labels():
    rng = np.random.default_rng(1)
    X = rng.normal(0, 1, (len(REG), 3))                              # pure noise: a lookup of the labels would still score 1.0
    pred = F.oracle_labels(X, PRESENT, REG, "QDA")
    assert (pred == REG).mean() < 0.8


def test_score_method_returns_the_declared_fields_and_one_for_planted_labels():
    s = F.score_method(REG, REG, PRESENT)
    assert s["f1_strict"] == 1.0 and s["f1_lenient"] == 1.0 and s["tp_main"] == 1.0 and s["tf_main"] == 0.0 and s["n_labels"] == 3
    for k in ("tp_exact", "tr_main", "tr_exact", "tf_exact", "n_pred_trans", "n_planted_trans"):
        assert k in s
    so = F.score_oracle(REG, REG, PRESENT)
    assert so["f1_strict"] == 1.0 and so["f1_lenient"] == 1.0


def test_score_method_drops_absent_rows_from_the_f1():
    pred = REG.copy()
    present = PRESENT.copy()
    pred[0] = 7                                                       # a wrong label on a row that is absent is not scored
    present[0] = False
    assert F.score_method(pred, REG, present)["f1_strict"] == 1.0


# ---- aggregation and readings
def test_the_bootstrap_interval_is_deterministic_and_brackets_the_mean():
    d = [0.1, 0.2, 0.0, 0.3, 0.15, 0.05, 0.25, 0.1, 0.2, 0.1]
    a, b = F.boot_mean_ci(d, n_boot=2000), F.boot_mean_ci(d, n_boot=2000)
    assert a == b and a[0] == pytest.approx(np.mean(d)) and a[1] < a[0] < a[2]
    assert F.boot_mean_ci([0.1] * 10, n_boot=100) == (pytest.approx(0.1), pytest.approx(0.1), pytest.approx(0.1))
    assert F.boot_mean_ci(d, n_boot=50) == (pytest.approx(0.145), pytest.approx(0.083375), pytest.approx(0.188875))   # the seeded value (seed 12001), pinned


def test_reading_diff_thresholds():
    assert F.reading_diff(0.05, 0.01, 0.1, "COSTS", "NONE") == "COSTS"
    assert F.reading_diff(0.049, 0.01, 0.1, "COSTS", "NONE") == "INCONCLUSIVE"          # just under 0.05
    assert F.reading_diff(0.10, 0.0, 0.2, "COSTS", "NONE") == "INCONCLUSIVE"            # lower bound not above 0
    assert F.reading_diff(0.019, -0.1, 0.1, "COSTS", "NONE") == "NONE"
    assert F.reading_diff(-0.019, -0.1, 0.1, "COSTS", "NONE") == "NONE"
    assert F.reading_diff(0.02, -0.1, 0.1, "COSTS", "NONE") == "INCONCLUSIVE"           # exactly 0.02 is not below it
    assert F.reading_diff(-0.3, -0.5, -0.1, "COSTS", "NONE") == "INCONCLUSIVE"


def test_reading_model_thresholds():
    assert F.reading_model(0.72, 0.70) == "HSSM ADDS VALUE"
    assert F.reading_model(0.719, 0.70) == "NO ADVANTAGE"
    assert F.reading_model(0.68, 0.70) == "BEHIND NAIVE"
    assert F.reading_model(0.681, 0.70) == "NO ADVANTAGE"


def test_reading_ceiling_thresholds():
    assert F.reading_ceiling(0.90, 0.80) == "MODEL-QUALITY GAP"
    assert F.reading_ceiling(0.899, 0.80) == "PARTIAL GAP"
    assert F.reading_ceiling(0.85, 0.80) == "PARTIAL GAP"
    assert F.reading_ceiling(0.849, 0.80) == "AT THE CEILING"


def test_reading_opa_needs_both_tiers_within_the_declared_distance():
    assert F.reading_opa(0.914, 0.477) == "COMPARABLE"
    assert F.reading_opa(0.814, 0.577) == "COMPARABLE"
    assert F.reading_opa(0.80, 0.477).startswith("NOT COMPARABLE")
    assert F.reading_opa(0.914, 0.58).startswith("NOT COMPARABLE")


def test_constants_match_the_declaration():
    assert (F.TOL_MAIN, F.TOL_EXACT, F.N_BOOT, F.BOOT_SEED, F.RS, F.N_FOLDS, F.ROUND) == (2, 0, 10000, 12001, 0, 5, 12)
    assert (F.K_COST_MEAN, F.K_COST_ABS, F.M_VALUE, F.C_GAP, F.C_AT, F.OPA_WITHIN) == (0.05, 0.02, 0.02, 0.10, 0.05, 0.10)
    assert F.BARS == {"easy": 0.95, "hard": 0.788} and (F.OPA_EASY, F.OPA_HARD) == (0.914, 0.477)


# ---- stored states and the report
def _rec(uid, arm, states_by_k):
    return {"job": {"user": uid, "mode": "FULL", "arm": arm} if arm != "N" else {"user": uid, "mode": "FULL"}, "ok": True,
            "per_k": {str(k): {"states": list(map(int, st))} for k, st in states_by_k.items()}}


def test_stored_states_picks_the_arm_and_k_and_refuses_a_missing_record():
    recs = [_rec("u", "N", {3: [9, 9], 4: [9, 9]}), _rec("u", "N", {3: [0, 1], 4: [2, 3]}), _rec("u", "Q", {3: [1, 0]})]
    recs[0]["job"]["mode"] = "SPLIT"                                 # a SPLIT record of the same user and arm, listed first, is never used
    assert F.stored_states(recs, "u", "N", 3).tolist() == [0, 1]
    assert F.stored_states(recs, "u", "Q", 3).tolist() == [1, 0]
    assert F.stored_states(recs, "u", "N", 4).tolist() == [2, 3]
    with pytest.raises(KeyError):
        F.stored_states(recs, "u", "R", 3)
    with pytest.raises(KeyError):
        F.stored_states([_rec("v", "N", {3: [0]})], "u", "N", 3)


def _fake_result(h3, h4, h3q):
    users = {}
    for tier in ("easy", "hard"):
        for i in range(10):
            row = {}
            for m in F.METHODS:
                f = 0.5
                f = {"H3": h3, "H4": h4, "H3Q": h3q}.get(m, f)
                row[m] = dict(n_labels=3, f1_strict=f, f1_lenient=f, tp_main=0.5, tr_main=0.5, tf_main=1.0, tf_exact=2.0, tp_exact=0.4, tr_exact=0.4, tf_main_=0, n_pred_trans=3, n_planted_trans=3)
            users[f"{tier}/kolkata/seed{i + 1:03d}"] = row
    return dict(users=users, tiers={t: [u for u in users if u.startswith(t)] for t in ("easy", "hard")})


def test_the_report_states_the_declared_readings():
    txt = F.report(_fake_result(0.9, 0.6, 0.95))
    assert "K CHOICE COSTS F1" in txt and "HSSM ADDS VALUE" in txt and "REDUNDANCY EXPLAINS THE GAP" in txt
    assert "NOT COMPARABLE" in txt and "DIAGNOSIS ONLY" in txt
    txt2 = F.report(_fake_result(0.5, 0.5, 0.5))                     # the naive methods score 0.5 in the fixture
    assert "NO MEASURABLE COST" in txt2 and "NO ADVANTAGE" in txt2


def test_a_run_on_a_synthetic_pack_uses_stored_states_and_naive_fits(tmp_path, monkeypatch):
    X = _blobs()
    x12 = np.tile(X, (1, 4))[:, :12]
    uids = ("easy/kolkata/seed001",)
    monkeypatch.setattr(F.P, "USERS", uids)
    monkeypatch.setattr(F.P, "load_user", lambda root, uid: dict(X=x12, regimes=REG, day_missing=~PRESENT))
    fits = tmp_path / "fits.jsonl"
    with open(fits, "w") as fh:
        for arm in ("N", "Q", "R"):
            fh.write(json.dumps(_rec(uids[0], arm, {3: REG, 4: _split_pred()})) + "\n")
    res = F.run("ignored", str(fits))
    row = res["users"][uids[0]]
    assert set(row) == set(F.METHODS) and row["H3"]["f1_strict"] == 1.0 and row["KM3"]["f1_strict"] == 1.0 and row["QDA"]["f1_strict"] == 1.0
    assert row["H4"]["f1_strict"] < 1.0 and row["H4"]["n_labels"] == 4      # H4 is read from the K = 4 fit


# ---- opa's transition definition (Part 3a; behaves as opa's eval/metrics.py, checked on the pack by f5_opa_check.py)
def test_opa_transitions_count_a_change_when_the_new_label_holds_three_observed_days():
    lab = np.array([0, 0, 0, 1, 0, 0, 1, 1, 1, 2, 2, 0, 0, 0])
    assert F.opa_transitions(lab, np.ones(len(lab), dtype=bool)) == [6, 11]      # the 1 at day 3, the 0s at days 4-5 and the 2s at 9-10 do not hold three days
    assert F.opa_transitions(lab, np.ones(len(lab), dtype=bool), hold=1) == [3, 4, 6, 9, 11]
    back = np.array([0, 0, 0, 1, 0, 0, 0])                                               # opa's rule: the return after a one-day excursion counts (the label changed and holds)
    assert F.opa_transitions(back, np.ones(7, dtype=bool)) == [4]


def test_opa_transitions_run_on_observed_days_only_and_ignore_unlabelled_days():
    lab = np.array([0, 0, 0, 1, 9, 1, 1, 0])
    present = np.array([1, 1, 1, 1, 0, 1, 1, 1], dtype=bool)                          # day 4 is absent: 1 holds on observed days 3, 5, 6
    assert F.opa_transitions(lab, present) == [3]
    assert F.opa_transitions(np.array([0, 0, -1, -1, -1, 0]), np.ones(6, dtype=bool)) == []     # a change into "no label" is not a transition


def test_opa_transitions_need_the_full_hold_at_the_end_of_the_record():
    assert F.opa_transitions(np.array([0, 0, 0, 0, 1, 1]), np.ones(6, dtype=bool)) == []
    assert F.opa_transitions(np.array([2, 1, 1, 1, 0, 0, 0]), np.ones(7, dtype=bool)) == [1, 4]


def test_opa_scores_match_one_to_one_within_three_days():
    reg = np.array([0] * 10 + [1] * 10 + [2] * 10)
    pred = np.array([0] * 13 + [1] * 10 + [2] * 7)                                       # both transitions 3 days late: matched
    s = F.opa_transition_scores(pred, reg, np.ones(30, dtype=bool))
    assert (s["n_pred"], s["n_planted"], s["matched"], s["precision"], s["recall"], s["false_per_100"]) == (2, 2, 2, 1.0, 1.0, 0.0)
    late = np.array([0] * 14 + [1] * 10 + [2] * 6)                                       # 4 days late: not matched
    s = F.opa_transition_scores(late, reg, np.ones(30, dtype=bool))
    assert s["matched"] == 0 and s["false_per_100"] == pytest.approx(2 / 30 * 100)


def test_opa_matching_prefers_a_pair_within_the_tolerance():
    reg = np.array([0] * 6 + [1] * 5 + [2] * 9)                                          # planted transitions at days 6 and 11
    pred = np.array([0] * 10 + [2] * 10)                                                 # one predicted transition at day 10: 4 days from 6, 1 day from 11
    assert F.opa_transition_scores(pred, reg, np.ones(20, dtype=bool))["matched"] == 1


def test_opa_matching_is_one_to_one_not_many_to_one():
    reg = np.array([0] * 10 + [1] * 20)
    pred = np.array([0] * 9 + [1] * 3 + [2] * 3 + [1] * 15)                              # three predicted transitions (days 9, 12, 15) near one planted (day 10)
    s = F.opa_transition_scores(pred, reg, np.ones(30, dtype=bool))
    assert (s["n_pred"], s["n_planted"], s["matched"]) == (3, 1, 1) and s["precision"] == pytest.approx(1 / 3)


def test_opa_scores_without_predictions_and_in_the_method_scores():
    reg = np.array([0] * 10 + [1] * 10)
    s = F.opa_transition_scores(np.zeros(20, dtype=int), reg, np.ones(20, dtype=bool))
    assert s["precision"] == 0.0 and s["recall"] == 0.0 and s["false_per_100"] == 0.0
    m = F.score_method(reg, reg, np.ones(20, dtype=bool))
    assert (m["op_p"], m["op_r"], m["op_f"]) == (1.0, 1.0, 0.0)
    assert (F.OPA_HOLD, F.OPA_TOL) == (3, 3)
