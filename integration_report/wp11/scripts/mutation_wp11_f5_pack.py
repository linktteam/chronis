"""WP11 F5 on the pack: mutation control of the study script (`f5_pack.py`) against `tests/test_wp11_f5_pack.py` (criteria Part 2 and 2b).
Caught only if the NAMED test fails by its own assertion (runner: `mutation_runner10b.py`); the unmutated control runs first in the same invocation.
usage: PYTHONPATH=. python3.12 integration_report/wp11/scripts/mutation_wp11_f5_pack.py [out.txt] [workers]"""
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "wp10b" / "scripts"))
import mutation_runner10b as R

R._BASE_IGNORE = shutil.ignore_patterns(".git", "__pycache__", ".pytest_cache", "wp7r_evidence", "wp8_evidence", "wp9_evidence", "wp10a_evidence", "wp10b_evidence", "wp11_evidence")

S = "integration_report/wp11/scripts/f5_pack.py"
T = "tests/test_wp11_f5_pack.py::"
CONST = T + "test_constants_are_the_declared_ones"
LOAD = T + "test_load_user_reads_the_pack_and_refuses_a_non_development_role"
KEY = T + "test_job_key_ignores_the_pack_location_and_nothing_else"
RUNS = T + "test_planted_runs_need_the_minimum_length"
SPLITR = T + "test_contingency_and_the_split_report_name_the_split_regime_and_its_runs"
DESC = T + "test_describe_user_separates_trend_weekly_persistence_shape_and_redundancy"
DESC2 = T + "test_describe_user_ignores_short_runs_and_missing_days"
FULL = T + "test_a_full_job_matches_a_direct_production_fit_per_k"
SPLITJ = T + "test_a_split_job_trains_on_120_rows_and_scores_the_last_30"
IDENT = T + "test_the_identity_check_equals_fit_hssm_exactly"
RESUME = T + "test_run_jobs_is_resumable"
ANA = T + "test_analyze_counts_reproduction_the_widening_and_the_held_out_choice"
CAP = T + "test_the_cap_is_the_reason_when_half_of_the_p_users_select_five_or_six"
REPRO = T + "test_the_reproduction_threshold_is_eighteen_of_twenty"
NUM = T + "test_the_numerical_agreement_is_identical_only_within_one_part_in_a_billion"
REL = T + "test_rel_diff_is_relative_to_the_reference"
COV = T + "test_pooled_within_cov_uses_runs_of_the_minimum_length_and_the_right_degrees_of_freedom"
WHITE = T + "test_the_decorrelating_arm_gives_an_identity_within_run_covariance_and_keeps_missing_days"
INDEP = T + "test_the_independent_subset_keeps_a_feature_only_when_every_kept_correlation_is_small"
APPLY = T + "test_apply_arm_and_the_longest_planted_run"
ARMKEY = T + "test_the_arm_key_is_only_in_the_jobs_of_an_arm"
ARMJOB = T + "test_an_arm_job_fits_the_transformed_matrix_and_records_the_arm"
REDUND = T + "test_the_redundancy_reading_thresholds_are_two_thirds_and_one_third"
PEN = T + "test_the_penalty_reading_on_the_pack_branches"
SECT = T + "test_the_arm_section_reads_the_arms_against_the_baseline_p_users"
SPY = T + "test_fit_pack_k_passes_the_engine_settings_to_the_production_restart_loop"
ORDER = T + "test_fit_pack_k_reads_bic_and_loglik_before_any_forward_pass"
FLOOR = T + "test_the_decorrelating_arm_floors_the_eigenvalues_of_a_nearly_singular_covariance"
NOHELD = T + "test_a_full_job_scores_no_held_out_block_and_a_split_job_scores_one_per_k"
ABS = T + "test_the_absence_rules_follow_the_declared_thresholds"
MUT = [
    ("M01 the train block is 100 rows", S, "N_TRAIN, N_TEST = 120, 30", "N_TRAIN, N_TEST = 100, 30", [CONST, SPLITJ, SPY]),
    ("M02 100 iterations instead of 200", S, "N_INIT, N_ITER, MAX_DURATION, BASE_SEED = 10, 200, 45, 0", "N_INIT, N_ITER, MAX_DURATION, BASE_SEED = 10, 100, 45, 0", [CONST]),
    ("M03 5 initialisations", S, "N_INIT, N_ITER, MAX_DURATION, BASE_SEED = 10, 200, 45, 0", "N_INIT, N_ITER, MAX_DURATION, BASE_SEED = 5, 200, 45, 0", [CONST]),
    ("M04 Dmax 40", S, "N_INIT, N_ITER, MAX_DURATION, BASE_SEED = 10, 200, 45, 0", "N_INIT, N_ITER, MAX_DURATION, BASE_SEED = 10, 200, 40, 0", [CONST]),
    ("M05 base seed 1", S, "N_INIT, N_ITER, MAX_DURATION, BASE_SEED = 10, 200, 45, 0", "N_INIT, N_ITER, MAX_DURATION, BASE_SEED = 10, 200, 45, 1", [CONST]),
    ("M06 the seed step is 100 K", S, "base_seed=int(base_seed) + K * 1000,", "base_seed=int(base_seed) + K * 100,", [SPY, FULL]),
    ("M07 the timestamps are not passed", S, "verbose=False, bypass_init_gate=bypass, timestamps=ts_train)", "verbose=False, bypass_init_gate=bypass, timestamps=None)", [SPY]),
    ("M08 the split passes all timestamps", S, "ts[:N_TRAIN], K, n_init, n_iter, bypass=bypass) for K in K_RANGE}", "ts, K, n_init, n_iter, bypass=bypass) for K in K_RANGE}", [SPY]),
    ("M09 the init gate is bypassed", S, "verbose=False, bypass_init_gate=bypass, timestamps=ts_train)", "verbose=False, bypass_init_gate=True, timestamps=ts_train)", [SPY]),
    ("M10 the held-out block starts at the first row", S, "D.test_mean(D.baseline_increments(model, X_all), t_train, day_missing)", "D.test_mean(D.baseline_increments(model, X_all), 0, day_missing)", [SPLITJ]),
    ("M11 n_obs counts all rows", S, "n_obs = n_present if n_present > 0 else X_train.shape[0]", "n_obs = X_train.shape[0]", [FULL, SPLITJ]),
    ("M12 FULL also scores a held-out block", S, "per_k = {str(K): fit_pack_k(X, X, len(X), dm, ts, K, n_init, n_iter, bypass=bypass, heldout=False) for K in K_RANGE}", "per_k = {str(K): fit_pack_k(X, X, len(X), dm, ts, K, n_init, n_iter, bypass=bypass, heldout=True) for K in K_RANGE}", [FULL, NOHELD]),
    ("M13 the identity ignores the log-likelihood", S, 'row["equal_ll"] = all(row["loglik_by_k"][str(k)] == mine["per_k"][str(k)]["ll"] for k in OLD_RANGE)', 'row["equal_ll"] = True', [IDENT]),
    ("M14 the identity ignores the BIC", S, 'row["equal_bic"] = all(row["bic_by_k"][str(k)] == mine["per_k"][str(k)]["bic"] for k in OLD_RANGE)', 'row["equal_bic"] = True', [IDENT]),
    ("M15 the identity does not compare K", S, 'row["equal_K"] = row["K"] == S.select_offline(mine["per_k"], OLD_RANGE)', 'row["equal_K"] = True', [IDENT]),
    ("M16 the role is not checked", S, 'if truth.get("role") != "development":', "if False:", [LOAD]),
    ("M17 the job key includes the pack location", S, 'for k, v in job.items() if k != "root"}', "for k, v in job.items()}", [KEY, RESUME]),
    ("M18 finished jobs are run again", S, "todo = [j for j in jobs if job_key(j) not in done]", "todo = list(jobs)", [RESUME]),
    ("M19 the minimum run is 11 days", S, "MIN_RUN = 12 ", "MIN_RUN = 11 ", [CONST, RUNS, DESC2]),
    ("M20 the slope level is 2", S, "SLOPE_T, ANOVA_P, SKEW_ABS, KURT_ABS, CORR_ABS = 3.0, 0.01, 0.5, 1.0, 0.7", "SLOPE_T, ANOVA_P, SKEW_ABS, KURT_ABS, CORR_ABS = 2.0, 0.01, 0.5, 1.0, 0.7", [CONST]),
    ("M21 the weekly test counts the non-significant", S, "stats.f_oneway(*groups).pvalue < ANOVA_P", "stats.f_oneway(*groups).pvalue > ANOVA_P", [DESC]),
    ("M22 the persistence is lag 2", S, "ok = ~np.isnan(r[:-1]) & ~np.isnan(r[1:])\n            xs.extend(r[:-1][ok])\n            ys.extend(r[1:][ok])", "ok = ~np.isnan(r[:-2]) & ~np.isnan(r[2:])\n            xs.extend(r[:-2][ok])\n            ys.extend(r[2:][ok])", [DESC]),
    ("M23 the skewness level is 5", S, "np.abs(skew) > SKEW_ABS", "np.abs(skew) > 5.0", [DESC]),
    ("M24 the kurtosis level is 50", S, "np.abs(kurt) > KURT_ABS", "np.abs(kurt) > 50.0", [DESC]),
    ("M25 the correlation level is 0.99", S, "np.abs(corr[iu]) > CORR_ABS", "np.abs(corr[iu]) > 0.99", [DESC]),
    ("M26 the first component is the smallest", S, "pc1_share=float(lam[-1] / F)", "pc1_share=float(lam[0] / F)", [DESC]),
    ("M27 the larger piece is the smaller", S, "larger_piece_share=sizes[0][0] / total", "larger_piece_share=sizes[-1][0] / total", [SPLITR]),
    ("M28 the runs count run ends", S, "seg_runs.append(int(((np.diff(np.concatenate([[0], f])) == 1)).sum()))", "seg_runs.append(int(((np.diff(np.concatenate([[0], f])) == -1)).sum()))", [SPLITR]),
    ("M29 the purity is the largest", S, "purity_min=min(purity.values())", "purity_min=max(purity.values())", [SPLITR]),
    ("M30 K = 4 is reproduced with 17 users", S, "if n_rep >= 18 else 'NO'", "if n_rep >= 17 else 'NO'", [REPRO]),
    ("M31 identical means 1e-6", S, "EXACT = 1e-9 ", "EXACT = 1e-6 ", [CONST, NUM]),
    ("M32 the cap needs more than half", S, "len(cap) >= len(p_users) / 2", "len(cap) > len(p_users) / 2", [CAP]),
    ("M33 the cap counts only K = 6", S, "(S.select_offline(full[uid][\"per_k\"], K_RANGE) or 0) >= 5]", "(S.select_offline(full[uid][\"per_k\"], K_RANGE) or 0) >= 6]", [CAP]),
    ("M34 the relative difference is absolute", S, "return abs(a - b) / max(abs(b), 1e-300)", "return abs(a - b)", [REL]),
    ("M35 the degrees of freedom ignore the runs", S, "dof = n - n_runs", "dof = n", [COV]),
    ("M36 the eigenvalues are not floored", S, "lam = np.maximum(lam, EIG_FLOOR * lam.max())", "lam = lam", [WHITE, FLOOR]),
    ("M37 the axes are multiplied by the sd", S, "return X @ (V / np.sqrt(lam))", "return X @ (V * np.sqrt(lam))", [WHITE]),
    ("M38 partial rows are not refused", S, "    if partial.any():\n        raise ValueError(\"rows with some but not all features missing are not supported by arm Q\")", "    if False:\n        raise ValueError(\"x\")", [WHITE]),
    ("M39 a feature is kept only when strictly below", S, "if all(abs(corr[f, g]) <= r_max for g in kept):", "if all(abs(corr[f, g]) < r_max for g in kept):", [INDEP]),
    ("M40 the subset limit is 0.7", S, "INDEP_R = 0.5 ", "INDEP_R = 0.7 ", [CONST, INDEP, APPLY]),
    ("M41 the longest run is one too long", S, "run = run + 1 if i > 0 and regimes[i] == regimes[i - 1] else 1", "run = run + 1 if i > 0 and regimes[i] == regimes[i - 1] else 2", [APPLY]),
    ("M42 the baseline job has an arm key", S, '**({} if arm == "N" else {"arm": arm})', '**({"arm": arm})', [ARMKEY]),
    ("M43 an arm may run on the split", S, 'if arm != "N" and job["mode"] != "FULL":', 'if False:', [ARMJOB]),
    ("M44 the arm is not recorded", S, "arm=arm, n_features=int(X.shape[1]), kept=kept)", "arm=\"N\", n_features=int(X.shape[1]), kept=kept)", [ARMJOB]),
    ("M45 two thirds is a strict majority", S, "if 3 * n_removed >= 2 * n_p:", "if 3 * n_removed > 2 * n_p:", [REDUND]),
    ("M46 one third is a strict minority", S, "if 3 * n_removed <= n_p:", "if 3 * n_removed < n_p:", [REDUND]),
    ("M47 the penalty remedy allows two fifths", S, "if min(3 * over[\"bic_cells\"], 3 * over[\"bic_legacy\"]) <= n:", "if min(5 * over[\"bic_cells\"], 5 * over[\"bic_legacy\"]) <= 2 * n:", [PEN]),
    ("M48 the penalty remedy needs both criteria", S, "if min(3 * over[\"bic_cells\"], 3 * over[\"bic_legacy\"]) <= n:", "if max(3 * over[\"bic_cells\"], 3 * over[\"bic_legacy\"]) <= n:", [PEN]),
    ("M49 the penalty limit is a multiplier of 8", S, "elif med > 4.0:", "elif med > 8.0:", [PEN]),
    ("M50 no multiplier counts as zero", S, "needed = sorted(math.inf if m is None else m for m in (S.multiplier_needed(r[\"per_k\"], r[\"planted_k\"], exact=True) for r in p_recs))", "needed = sorted(0.0 if m is None else m for m in (S.multiplier_needed(r[\"per_k\"], r[\"planted_k\"], exact=True) for r in p_recs))", [PEN]),
    ("M51 a user at the planted K is not counted as removed", S, "(S.select_offline(ar[u][\"per_k\"], K_RANGE) or 99) <= ar[u][\"planted_k\"]]", "(S.select_offline(ar[u][\"per_k\"], K_RANGE) or 99) < ar[u][\"planted_k\"]]", [SECT]),
    ("M52 trend and weekly absent at 0.5", S, 'med("trend_share") <= 0.10 and med("weekly_share") <= 0.10', 'med("trend_share") <= 0.50 and med("weekly_share") <= 0.50', [ABS]),
    ("M53 shape absent at 0.5", S, 'med("skew_share") <= 0.10 and med("kurt_share") <= 0.10', 'med("skew_share") <= 0.50 and med("kurt_share") <= 0.50', [ABS]),
    ("M54 Dmax is 50", S, "DMAX = 45 ", "DMAX = 50 ", [CONST, SECT, APPLY]),
    ("M55 the baseline filter admits the arms", S, 'base = [r for r in recs if r["job"].get("arm", "N") == "N"]', "base = list(recs)", [SECT]),
    ("M56 BIC and loglik read after the forward pass (the Part 2d defect)", S, "rec.update(ok=True, bic=bic_prod, ll=ll_prod, n_params=", "rec.update(ok=True, bic=float(model.bic(n_observations=n_obs)), ll=float(model.log_likelihood_), n_params=", [ORDER]),
]
if __name__ == "__main__":
    only = os.environ.get("MUT_ONLY")                          # e.g. MUT_ONLY=M12,M15: re-run only these mutants (the control still runs first, on their named tests)
    chosen = [m for m in MUT if m[0].split()[0] in only.split(",")] if only else MUT
    sys.exit(R.run(chosen, sys.argv[1] if len(sys.argv) > 1 else None, workers=int(sys.argv[2]) if len(sys.argv) > 2 else 2))
