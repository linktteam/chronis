"""WP11 F5 checkpoint: mutation control of `f5_forced_k.py` against `tests/test_wp11_f5_forced.py` (criteria Part 2e).
Caught only if the NAMED test fails by its own assertion (runner: `mutation_runner10b.py`); the unmutated control runs first in the same invocation.
usage: PYTHONPATH=. python3.12 integration_report/wp11/scripts/mutation_wp11_f5_forced.py [out.txt] [workers]"""
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "wp10b" / "scripts"))
import mutation_runner10b as R

R._BASE_IGNORE = shutil.ignore_patterns(".git", "__pycache__", ".pytest_cache", "wp7r_evidence", "wp8_evidence", "wp9_evidence", "wp10a_evidence", "wp10b_evidence", "wp11_evidence")

S = "integration_report/wp11/scripts/f5_forced_k.py"
T = "tests/test_wp11_f5_forced.py::"
ONE = T + "test_planted_labels_score_one_under_both_mappings"
PERM = T + "test_a_permutation_of_the_labels_is_undone_by_both_mappings"
SPLIT = T + "test_a_split_regime_costs_recall_under_strict_and_nothing_under_lenient"
TIE = T + "test_lenient_ties_go_to_the_lower_regime"
ZERO = T + "test_a_regime_nobody_predicts_has_f1_zero_and_the_average_includes_it"
MODE = T + "test_unknown_mapping_mode_is_refused"
TPERF = T + "test_perfect_transitions_have_precision_recall_one_and_no_false_ones"
TOL = T + "test_the_tolerance_decides_whether_a_shifted_transition_is_true"
CV = T + "test_the_oracle_uses_five_fold_cross_validation"
GMMCOV = T + "test_the_gmm_variants_use_the_declared_covariance"
INTER = T + "test_interleaved_states_create_false_transitions_and_lower_precision"
NOPRED = T + "test_no_predicted_transition_leaves_precision_undefined"
ABSENT = T + "test_transitions_across_an_absent_row_are_not_counted"
PER100 = T + "test_false_transitions_are_per_100_present_days"
NAIVE = T + "test_the_naive_methods_recover_well_separated_blobs"
NABS = T + "test_naive_methods_leave_absent_rows_unlabelled_and_ignore_their_values"
K4 = T + "test_a_k4_naive_fit_uses_four_labels"
ORC = T + "test_the_truth_access_reference_is_cross_validated_and_scores_one_on_separable_data"
QSMALL = T + "test_the_qda_reference_accepts_a_regime_smaller_than_the_feature_count"
OOS = T + "test_the_oracle_is_out_of_sample_not_a_lookup_of_the_labels"
SCORE = T + "test_score_method_returns_the_declared_fields_and_one_for_planted_labels"
SABS = T + "test_score_method_drops_absent_rows_from_the_f1"
BOOT = T + "test_the_bootstrap_interval_is_deterministic_and_brackets_the_mean"
RD = T + "test_reading_diff_thresholds"
RM = T + "test_reading_model_thresholds"
RC = T + "test_reading_ceiling_thresholds"
RO = T + "test_reading_opa_needs_both_tiers_within_the_declared_distance"
CONST = T + "test_constants_match_the_declaration"
STORED = T + "test_stored_states_picks_the_arm_and_k_and_refuses_a_missing_record"
REP = T + "test_the_report_states_the_declared_readings"
RUN = T + "test_a_run_on_a_synthetic_pack_uses_stored_states_and_naive_fits"

MUT = [
    ("G01 strict uses the first match, not the optimum", S, "rows, cols = linear_sum_assignment(-C)", "rows, cols = np.arange(min(C.shape)), np.arange(min(C.shape))", [PERM]),
    ("G02 lenient takes the regime with fewest days", S, "REGIMES[int(np.argmax(C[i]))]", "REGIMES[int(np.argmin(C[i]))]", [PERM, SPLIT, TIE]),
    ("G03 unmatched states are mapped anyway", S, "    out = np.full(pred.shape, -1, dtype=int)\n    if mode == \"STRICT\":", "    out = np.zeros(pred.shape, dtype=int)\n    if mode == \"STRICT\":", [SPLIT]),
    ("G04 recall uses the predicted count", S, "        rec = tp / tt\n", "        rec = tp / pp if pp else 0.0\n", [SPLIT, ZERO]),
    ("G05 a regime nobody predicts is left out of the average", S, "        prec = tp / pp if pp else 0.0", "        if pp == 0:\n            continue\n        prec = tp / pp", [ZERO]),
    ("G06 unknown mode falls back to lenient", S, "    else:\n        raise ValueError(mode)\n    for lab, r in mp.items():", "    else:\n        mp = {labels[i]: REGIMES[int(np.argmax(C[i]))] for i in range(len(labels))}\n    for lab, r in mp.items():", [MODE]),
    ("G07 the tolerance is ignored", S, "if any(abs(t - s) <= tol for s in pl)", "if any(abs(t - s) <= 2 for s in pl)", [TOL]),
    ("G08 tolerance is strict inequality", S, "if any(abs(t - s) <= tol for s in pl)", "if any(abs(t - s) < tol for s in pl)", [TPERF, TOL]),
    ("G09 recall counts predicted, not planted", S, "hit_planted = sum(1 for s in pl if any(abs(t - s) <= tol for t in pr))", "hit_planted = true_pred", [TOL, NOPRED, INTER]),
    ("G10 absent rows are not skipped", S, "        if not (present[t] and present[t - 1]):\n            continue\n", "", [ABSENT]),
    ("G11 false transitions per row, not per present day", S, "/ n_present * 100.0", "/ T * 100.0", [PER100]),
    ("G12 precision with nothing predicted is zero", S, "precision=(true_pred / len(pr) if pr else float(\"nan\"))", "precision=(true_pred / len(pr) if pr else 0.0)", [NOPRED]),
    ("G13 naive methods label the absent rows", S, "    return out\n\n\ndef oracle_labels", "    out[~present] = 0\n    return out\n\n\ndef oracle_labels", [NABS]),
    ("G14 the number of clusters is fixed at 3", S, "kind, K = method[:2], int(method[2:])", "kind, K = method[:2], 3", [K4]),
    ("G15 diag GMM uses full covariance", S, "covariance_type=\"diag\" if kind == \"GD\" else \"full\"", "covariance_type=\"full\"", [GMMCOV]),
    ("G16 the oracle is fitted in-sample", S, "lab = cross_val_predict(est, Xp, yp, cv=StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RS))", "lab = est.fit(Xp, yp).predict(Xp)", [OOS, CV]),
    ("G17 QDA without shrinkage (the amendment)", S, "QuadraticDiscriminantAnalysis(solver=\"eigen\", shrinkage=\"auto\", reg_param=QDA_REG)", "QuadraticDiscriminantAnalysis(reg_param=QDA_REG)", [QSMALL]),
    ("G18 F1 scored on all rows", S, "    p, r = np.asarray(pred_full)[present], np.asarray(reg)[present]\n    out = dict(n_labels=int(len(set(p.tolist()))))", "    p, r = np.asarray(pred_full), np.asarray(reg)\n    out = dict(n_labels=int(len(set(p.tolist()))))", [SABS]),
    ("G19 the bootstrap is unseeded", S, "rng = np.random.default_rng(seed)", "rng = np.random.default_rng()", [BOOT]),
    ("G20 R-K ignores the lower bound", S, "if mean >= K_COST_MEAN and lo > 0:", "if mean >= K_COST_MEAN:", [RD]),
    ("G21 R-K no-cost band is inclusive", S, "    if abs(mean) < K_COST_ABS:\n        return none", "    if abs(mean) <= K_COST_ABS:\n        return none", [RD]),
    ("G22 the thresholds are compared without rounding", S, "    mean, lo = round(mean, ROUND), round(lo, ROUND)", "    pass", [REP]),
    ("G23 R-M behind-naive threshold halved", S, "    if d <= -M_VALUE:", "    if d <= -M_VALUE / 2:", [RM]),
    ("G24 R-C gap level 0.15", S, "C_GAP, C_AT = 0.10, 0.05", "C_GAP, C_AT = 0.15, 0.05", [CONST, RC]),
    ("G25 R-C ceiling compares unrounded", S, "    gap = round(ceiling - h3_median, ROUND)", "    gap = ceiling - h3_median", [RC]),
    ("G26 R-O needs only one tier", S, "<= OPA_WITHIN and round(abs(hard_mean - OPA_HARD), ROUND) <= OPA_WITHIN", "<= OPA_WITHIN or round(abs(hard_mean - OPA_HARD), ROUND) <= OPA_WITHIN", [RO]),
    ("G27 stored states ignore the arm", S, "and j[\"mode\"] == \"FULL\" and j.get(\"arm\", \"N\") == arm:", "and j[\"mode\"] == \"FULL\":", [STORED]),
    ("G28 stored states accept SPLIT records", S, "and j[\"mode\"] == \"FULL\" and j.get(\"arm\", \"N\") == arm:", "and j.get(\"arm\", \"N\") == arm:", [STORED]),
    ("G29 the tolerance main is 1", S, "TOL_MAIN, TOL_EXACT = 2, 0", "TOL_MAIN, TOL_EXACT = 1, 0", [CONST]),
    ("G30 R-D compares H3R instead of H3Q", S, "d = [U[u][\"H3Q\"][\"f1_strict\"] - U[u][\"H3\"][\"f1_strict\"] for u in uids]", "d = [U[u][\"H3R\"][\"f1_strict\"] - U[u][\"H3\"][\"f1_strict\"] for u in uids]", [REP]),
    ("G31 R-K compares H3 with itself", S, "d = [U[u][\"H3\"][\"f1_\" + mode] - U[u][\"H4\"][\"f1_\" + mode] for u in uids]", "d = [U[u][\"H3\"][\"f1_\" + mode] - U[u][\"H3\"][\"f1_\" + mode] for u in uids]", [REP]),
    ("G32 the run scores H3 from the K = 4 fit", S, "H3=(\"N\", 3), H3Q", "H3=(\"N\", 4), H3Q", [RUN]),
]
# G22 note: removing the rounding in R-K makes the report fixture's 0.95 - 0.90 a hair below 0.05 (the REDUNDANCY reading), so the report test names it.

if __name__ == "__main__":
    only = os.environ.get("MUT_ONLY")
    chosen = [m for m in MUT if m[0].split()[0] in only.split(",")] if only else MUT
    sys.exit(R.run(chosen, sys.argv[1] if len(sys.argv) > 1 else None, workers=int(sys.argv[2]) if len(sys.argv) > 2 else 2))
