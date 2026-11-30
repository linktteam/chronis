"""WP11 F5 Part 3a/3b prototypes: mutation control of f5_dw.py (DW1), f5_b1.py (B1), the opa transition definition in f5_forced_k.py, the dwell-diagnosis helpers,
the P2 reading and the own-generator cell parsing, against tests/test_wp11_f5_dw.py and tests/test_wp11_f5_forced.py.
Caught only if the NAMED test fails by its own assertion (runner: mutation_runner10b.py); the unmutated control runs first in the same invocation.
usage: PYTHONPATH=. python3.12 integration_report/wp11/scripts/mutation_wp11_f5_proto.py [out.txt] [workers]"""
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "wp10b" / "scripts"))
import mutation_runner10b as R

R._BASE_IGNORE = shutil.ignore_patterns(".git", "__pycache__", ".pytest_cache", "wp7r_evidence", "wp8_evidence", "wp9_evidence", "wp10a_evidence", "wp10b_evidence", "wp11_evidence")

DWS = "integration_report/wp11/scripts/f5_dw.py"
B1S = "integration_report/wp11/scripts/f5_b1.py"
FK = "integration_report/wp11/scripts/f5_forced_k.py"
DWL = "integration_report/wp11/scripts/f5_dwell.py"
P3 = "integration_report/wp11/scripts/f5_p3a.py"
KR = "integration_report/wp11/scripts/f5_k_range.py"
PK = "integration_report/wp11/scripts/f5_pack.py"
T = "tests/test_wp11_f5_dw.py::"
TF = "tests/test_wp11_f5_forced.py::"
DIFF = T + "test_differences_use_only_consecutive_present_fitting_rows"
DECOR = T + "test_dw1_decorrelates_the_within_regime_noise_without_labels"
ABS = T + "test_dw1_keeps_absent_rows_absent_and_is_deterministic"
ROWS = T + "test_dw1_uses_only_the_fitting_rows_for_the_estimate"
ROB = T + "test_dw1_is_robust_to_the_differences_that_cross_a_regime_change"
FLOOR = T + "test_dw1_refuses_too_few_pairs_and_floors_eigenvalues"
ARM = T + "test_the_pack_arm_dw_ignores_the_planted_labels"
CELLS = T + "test_own_generator_cells_with_a_transform_or_stored_states"
DWELL = T + "test_dwell_planted_start_and_reading"
TAU = T + "test_b1_time_scale_grows_with_the_planted_dwell"
WHITE = T + "test_b1_needs_persistence_and_returns_none_on_white_noise"
FORM = T + "test_b1_mean_dwell_formula_and_clip"
FIXED = T + "test_b1_model_keeps_its_dwell_fixed_and_counts_fewer_parameters"
SUBST = T + "test_b1_class_substitution_is_undone_after_the_call"
HURT = T + "test_the_p2_reading_helps_not_hurt_hurts"
OH = TF + "test_opa_transitions_count_a_change_when_the_new_label_holds_three_observed_days"
OOBS = TF + "test_opa_transitions_run_on_observed_days_only_and_ignore_unlabelled_days"
OFIRST = TF + "test_opa_transitions_need_the_full_hold_at_the_end_of_the_record"
OTOL = TF + "test_opa_scores_match_one_to_one_within_three_days"
OPREF = TF + "test_opa_matching_prefers_a_pair_within_the_tolerance"
ACORR = T + "test_b1_autocorrelation_uses_only_pairs_of_present_days"
O121 = TF + "test_opa_matching_is_one_to_one_not_many_to_one"
OUND = TF + "test_opa_scores_without_predictions_and_in_the_method_scores"

MUT = [
    ("P01 differences ignore absent rows", DWS, "    ok = ~np.isnan(X).any(axis=1)\n    if fit_rows", "    ok = np.ones(len(X), dtype=bool)\n    if fit_rows", [DIFF]),
    ("P02 differences ignore the fitting rows", DWS, "        ok = ok & np.asarray(fit_rows, dtype=bool)", "        ok = ok", [DIFF, ROWS]),
    ("P03 differences of non-consecutive rows", DWS, "idx = np.where(ok[1:] & ok[:-1])[0] + 1", "idx = np.where(ok[1:])[0] + 1", [DIFF]),
    ("P04 no robust step", DWS, "        support = D[mcd.support_]", "        support = D", [ROB]),
    ("P05 whitening by the square root, not the inverse", DWS, "return (V / np.sqrt(lam)) @ V.T", "return (V * np.sqrt(lam)) @ V.T", [DECOR, FLOOR]),
    ("P06 no eigenvalue floor", DWS, "    lam = np.maximum(lam, EIG_FLOOR * lam.max())", "    lam = lam", [FLOOR]),
    ("P07 absent rows filled", DWS, "    Y[np.isnan(X).any(axis=1)] = np.nan", "    Y = np.nan_to_num(Y)", [ABS]),
    ("P08 too-few-pairs check disabled", DWS, "    if len(D) <= X.shape[1] + 1:", "    if len(D) < 0:", [FLOOR]),
    ("P09 MCD unseeded", DWS, "MCD_RANDOM_STATE = 0", "MCD_RANDOM_STATE = None", [FLOOR]),
    ("P10 the pack DW arm uses the labels", PK, "        return diff_whiten(X)[0], None", "        return diff_whiten(X + 1e-3 * regimes[:, None])[0], None", [ARM]),
    ("P11 the DW cell suffix is dropped", KR, "extra = {\"tf\": parts[3]} if parts[3] in (\"DW\", \"B1\") else", "extra = {} if parts[3] in (\"DW\", \"B1\") else", [CELLS]),
    ("P12 an unknown suffix is accepted", KR, "        assert extra is not None, parts[3]", "        extra = extra or {}", [CELLS]),
    ("P13 planted start without the transition normaliser", DWL, "    A = A / A.sum(axis=1, keepdims=True)", "    A = A", [DWELL]),
    ("P14 planted start keeps self-transitions", DWL, "    np.fill_diagonal(A, 0.0)\n    r = np.asarray(reg)", "    r = np.asarray(reg)", [DWELL]),
    ("P15 dwell reading at one half", DWL, "SHARE = 2.0 / 3.0", "SHARE = 0.5", [DWELL]),
    ("P16 B1 uses lags from 0", B1S, "LAGS = tuple(range(1, 11))", "LAGS = tuple(range(0, 11))", [FORM]),
    ("P17 B1 accepts a positive slope", B1S, "return float(-1.0 / b) if b < 0 else None", "return float(-1.0 / b) if b != 0 else None", [WHITE]),
    ("P18 B1 needs only one lag", B1S, "MIN_LAGS = 3", "MIN_LAGS = 1", [FORM, WHITE]),
    ("P19 B1 dwell ignores K", B1S, "return float(np.clip(K / ((K - 1) * (1.0 - lam)), D_MIN, dmax))", "return float(np.clip(1.5 / (1.0 - lam), D_MIN, dmax))", [FORM]),
    ("P20 B1 dwell not clipped at Dmax", B1S, "D_MIN, dmax))", "D_MIN, None))", [FORM]),
    ("P21 B1 lets EM update the dwell", B1S, "            super()._m_step(X, regime_post, entry_post, xi_counts)\n            self._set()", "            super()._m_step(X, regime_post, entry_post, xi_counts)", [FIXED]),
    ("P22 B1 counts the duration parameters", B1S, "            return super().n_params() - 2 * self.K", "            return super().n_params()", [FIXED]),
    ("P23 B1 log-mean not corrected for the lognormal mean", B1S, "mu_ln = float(np.log(D) - log_sd ** 2 / 2)", "mu_ln = float(np.log(D))", [FIXED]),
    ("P24 B1 class substitution not undone on error", B1S, "    try:\n        yield\n    finally:\n        fitting.GaussianHSMM = old", "    yield\n    fitting.GaussianHSMM = old", [SUBST]),
    ("P25 B1 autocorrelation without the pairs mask", B1S, "    ok = ~np.isnan(a) & ~np.isnan(b)\n    if ok.sum() < 3:", "    ok = np.ones(len(a), dtype=bool)\n    if ok.sum() < 3:", [TAU, ACORR]),
    ("P26 P2 tolerance 2", P3, "NOT_HURT = 1 ", "NOT_HURT = 2 ", [HURT]),
    ("P27 P2 equal counts are HELPS", P3, "    if n_new > n_base:\n        return \"HELPS\"", "    if n_new >= n_base:\n        return \"HELPS\"", [HURT]),
    ("P28 opa hold of 2", FK, "OPA_HOLD, OPA_TOL = 3, 3", "OPA_HOLD, OPA_TOL = 2, 3", [OH, OUND]),
    ("P29 opa: a change into no label counts", FK, "        if seq[i] != seq[i - 1] and seq[i] >= 0:", "        if seq[i] != seq[i - 1]:", [OOBS]),
    ("P30 opa: a short run at the end of the record counts", FK, "            if len(run) == hold and np.all(run == seq[i]):", "            if np.all(run == seq[i]):", [OFIRST]),
    ("P31 opa: runs over all days, not observed ones", FK, "    days = np.where(np.asarray(present, dtype=bool))[0]\n    seq = lab[days]\n    out = []", "    days = np.arange(len(lab))\n    seq = lab[days]\n    out = []", [OOBS]),
    ("P32 opa: tolerance 4", FK, "abs(a - b) if abs(a - b) <= tol else big", "abs(a - b) if abs(a - b) <= tol + 1 else big", [OTOL]),
    ("P33 opa: matched counted without the distance check", FK, "        matched = int(sum(1 for r, c in zip(rows, cols) if cost[r, c] < big))", "        matched = int(len(rows))", [OTOL, O121]),
    ("P34 opa: many-to-one matching", FK, "        matched = int(sum(1 for r, c in zip(rows, cols) if cost[r, c] < big))", "        matched = int(sum(1 for b in tp if any(abs(a - b) <= tol for a in tr)))", [O121]),
    ("P35 opa: precision undefined when nothing predicted", FK, "precision=(matched / len(tp) if tp else 0.0)", "precision=(matched / len(tp) if tp else float(\"nan\"))", [OUND]),
]

if __name__ == "__main__":
    only = os.environ.get("MUT_ONLY")
    chosen = [m for m in MUT if m[0].split()[0] in only.split(",")] if only else MUT
    sys.exit(R.run(chosen, sys.argv[1] if len(sys.argv) > 1 else None, workers=int(sys.argv[2]) if len(sys.argv) > 2 else 2))
