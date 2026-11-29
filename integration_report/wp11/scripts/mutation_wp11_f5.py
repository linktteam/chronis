"""WP11 F5: mutation control of the study script (`f5_k_range.py`) against `tests/test_wp11_f5.py` (criteria Part 1).
Caught only if the NAMED test fails by its own assertion (runner: `mutation_runner10b.py`); the unmutated control runs first in the same invocation.
usage: PYTHONPATH=. python3.12 integration_report/wp11/scripts/mutation_wp11_f5.py [out.txt] [workers]"""
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "wp10b" / "scripts"))
import mutation_runner10b as R

R._BASE_IGNORE = shutil.ignore_patterns(".git", "__pycache__", ".pytest_cache", "wp7r_evidence", "wp8_evidence", "wp9_evidence", "wp10a_evidence", "wp10b_evidence", "wp11_evidence")

S = "integration_report/wp11/scripts/f5_k_range.py"
T = "tests/test_wp11_f5.py::"
CONST = T + "test_constants_are_the_declared_ones"
SEL = T + "test_the_selection_rule_is_lowest_bic_among_healthy_candidates"
DEM = T + "test_an_unconverged_candidate_is_skipped_and_a_collapsed_one_is_demoted"
PAT = T + "test_pattern_p_needs_a_strict_fall_to_four_and_four_selected"
HELD = T + "test_heldout_best_ignores_non_finite_and_unconverged"
CELL = T + "test_cell_summary_counts_the_declared_quantities"
CELLC = T + "test_cell_summary_counts_the_criteria_columns"
TABLE = T + "test_per_k_table_uses_per_user_differences_to_k2"
CAUSE = T + "test_cause_verdicts_follow_the_declared_two_thirds_and_three_users_rules"
LDL = T + "test_the_dmax_pair_ld_against_l_follows_the_two_thirds_rule"
ARMS = T + "test_the_arms_change_only_what_they_declare"
NOISE = T + "test_the_noise_arms_keep_labels_and_missingness_and_change_only_the_noise"
TRANS = T + "test_the_residual_transforms_have_unit_variance_and_the_declared_shape"
CRIT = T + "test_the_alternative_criteria_and_the_multiplier_scan"
OFFL = T + "test_the_offline_rule_equals_select_k_by_bic_on_small_fits"
RD = T + "test_arm_reading_follows_the_declared_thresholds"
EX = T + "test_explanation_reading_aggregates_its_arms"
PEN = T + "test_penalty_cell_reading_branches"
ANA = T + "test_analyze_reports_the_four_explanations"
MUT = [
    ("F01 K range stops at 5", S, "K_RANGE = (2, 3, 4, 5, 6)", "K_RANGE = (2, 3, 4, 5)", [CONST]),
    ("F02 the old range includes 5", S, "OLD_RANGE = (2, 3, 4)", "OLD_RANGE = (2, 3, 4, 5)", [CONST]),
    ("F03 the test block is 20 days", S, "N_TEST = 30", "N_TEST = 20", [CONST]),
    ("F04 P needs two users", S, "P_MIN_USERS = 3 ", "P_MIN_USERS = 2 ", [CONST, CAUSE]),
    ("F05 a cause needs half removed", S, "REMOVE_SHARE = 2.0 / 3.0 ", "REMOVE_SHARE = 1.0 / 2.0 ", [CONST, CAUSE]),
    ("F06 healthy and degraded swapped", S, '(degraded if r["collapsed"] else healthy).append((crit_value(r, crit, mult), k))', '(healthy if r["collapsed"] else degraded).append((crit_value(r, crit, mult), k))', [DEM]),
    ("F07 degraded preferred to healthy", S, "pool = healthy or degraded", "pool = degraded or healthy", [DEM]),
    ("F08 the highest value wins", S, "return min(pool)[1] if pool else None", "return max(pool)[1] if pool else None", [SEL]),
    ("F09 P accepts a tie", S, "return bool(b[0] > b[1] > b[2] and select_offline(per_k, OLD_RANGE) == 4)", "return bool(b[0] >= b[1] >= b[2] and select_offline(per_k, OLD_RANGE) == 4)", [PAT]),
    ("F10 P ignores the selection", S, "return bool(b[0] > b[1] > b[2] and select_offline(per_k, OLD_RANGE) == 4)", "return bool(b[0] > b[1] > b[2])", [PAT]),
    ("F11 the held-out choice is the lowest score", S, "return max(pool)[1] if pool else None", "return min(pool)[1] if pool else None", [HELD]),
    ("F12 the held-out choice ignores non-finite scores", S, 'and per_k[str(k)].get("heldout_finite")]', "and True]", [HELD]),
    ("F13 Wilson with z 1.64", S, "def wilson(k: int, n: int, z: float = 1.96)", "def wilson(k: int, n: int, z: float = 1.64)", [T + "test_wilson_interval"]),
    ("F14 the multiplier needs a strictly smaller K", S, "(s == planted if exact else s <= planted)", "(s == planted if exact else s < planted)", [CRIT, CELLC]),
    ("F15 the multiplier grid lacks 1.25", S, "MULTIPLIERS = (1.0, 1.25, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0)", "MULTIPLIERS = (1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0)", [CONST]),
    ("F16 bic_cells counts days", S, 'math.log(max(r["n_cells"], 1))', 'math.log(max(r["n_obs"], 1))', [CRIT]),
    ("F17 bic_legacy counts no extra parameters", S, "mult * (npar + k) * math.log", "mult * npar * math.log", [CRIT]),
    ("F18 AIC with a penalty of 1 per parameter", S, "mult * 2.0 * npar", "mult * 1.0 * npar", [CRIT]),
    ("F19 the cap counts a selection of 4", S, 'out["cap_reason"] += int(sn in (5, 6))', 'out["cap_reason"] += int(sn in (4, 5, 6))', [CELL]),
    ("F20 MOVES counts users that do not move", S, "        if so != sn:\n            out[\"moves\"] += 1", "        if so == sn:\n            out[\"moves\"] += 1", [CELL]),
    ("F21 dBIC taken the wrong way round", S, 'd_bic.append(b["bic"] - a["bic"])', 'd_bic.append(a["bic"] - b["bic"])', [TABLE]),
    ("F22 a cause without the three-user floor", S, "removed >= REMOVE_SHARE * len(pa) and len(pa) >= P_MIN_USERS", "removed >= REMOVE_SHARE * len(pa)", [CAUSE]),
    ("F23 sufficiency ignores the reference arm", S, "len(pb) >= P_MIN_USERS and len(pa) <= 2", "len(pb) >= P_MIN_USERS", [CAUSE]),
    ("F24 LD compared with A instead of L", S, 'ref_arm = NECESSITY.get(arm, "A")', 'ref_arm = "A"', [LDL]),
    ("F25 over-selection counts the planted K on the old range", S, 'out["over_old"] += int(so is not None and so > pk)', 'out["over_old"] += int(so is not None and so >= pk)', [CELL]),
    ("F26 over-selection counts the planted K on the new range", S, 'out["over_new"] += int(sn is not None and sn > pk)', 'out["over_new"] += int(sn is not None and sn >= pk)', [CELL]),
    ("F27 under-selection counts the planted K", S, 'out["under_new"] += int(sn is not None and sn < pk)', 'out["under_new"] += int(sn is not None and sn <= pk)', [CELL]),
    ("F28 held-out agreement inverted", S, 'out["agree_heldout"] += int(hb == sn)', 'out["agree_heldout"] += int(hb != sn)', [CELL]),
    ("F29 the heavy-tail rescaling is wrong", S, "return r * np.sqrt(nu / chi2) / np.sqrt(nu / (nu - 2.0))", "return r * np.sqrt(nu / chi2) / np.sqrt(nu)", [TRANS]),
    ("F30 the log-normal is not centred", S, "return (np.exp(s * r) - np.exp(s * s / 2.0)) / np.sqrt(", "return (np.exp(s * r) - 1.0) / np.sqrt(", [TRANS]),
    ("F31 the weekly period is 6 days", S, "2.0 * np.pi * np.arange(n_days)[:, None] / 7.0 + phase", "2.0 * np.pi * np.arange(n_days)[:, None] / 6.0 + phase", [TRANS, T + "test_the_weekly_arm_adds_a_period_seven_component"]),
    ("F32 the scaler uses all days", S, "mean = np.nanmean(raw[:t_train], axis=0)", "mean = np.nanmean(raw, axis=0)", [T + "test_the_scaler_is_the_train_scaler_only"]),
    ("F33 missing cells are always filled", S, 'if not arm["nan_native"]:\n        z = np.where(np.isnan(z), 0.0, z)', 'if True:\n        z = np.where(np.isnan(z), 0.0, z)', [ARMS, NOISE]),
    ("F34 the drift arm has no drift", S, 'drift_sd=arm["drift"])', "drift_sd=0.0)", [NOISE]),
    ("F35 the persistence is always 0.4", S, 'ar=arm["ar"], **(arm["dwell"] or {}))', 'ar=0.4, **(arm["dwell"] or {}))', [ARMS]),
    ("F36 the dwell arms keep the default dwell", S, '**(arm["dwell"] or {}))', "**{})", [NOISE, T + "test_dwell_arms_have_the_declared_dwell_lengths"]),
    ("F37 the fit ignores the arm's Dmax", S, 'dmax = int(ARMS[job["arm"]]["dmax"])', "dmax = MAX_DURATION", [T + "test_fit_job_fits_k_two_to_six_with_the_arms_dmax_and_a_single_gaussian_only_for_filled_arms"]),
    ("F38 the restart seeds are not production's", S, "base_seed=int(user) + K * 1000", "base_seed=int(user) + K * 100", [T + "test_fit_one_k_uses_the_production_seeds_and_settings", OFFL]),
    ("F39 a finished job is run again", S, 'done.add(job_key(rec["job"]))', "pass", [T + "test_run_jobs_is_resumable_and_main_analyze_prints"]),
    ("F40 the easy stratum has seven users", S, '"easy": range(12013, 12019)}', '"easy": range(12013, 12020)}', [T + "test_jobs_cover_the_declared_eighteen_users_and_nothing_else"]),
    ("F41 n_obs is the number of rows", S, "n_obs = count_present_sessions(X_train) if count_present_sessions(X_train) > 0 else X_train.shape[0]", "n_obs = X_train.shape[0]", [OFFL]),
    ("F42 n_cells counts every cell", S, "n_cells=int((~np.isnan(X_train)).sum())", "n_cells=int(X_train.size)", [OFFL]),
    ("F43 an unconverged candidate is recorded as converged", S, 'error=f"{type(exc).__name__}: {exc}"[:160], n_converged=0,', 'error=f"{type(exc).__name__}: {exc}"[:160], n_converged=1,', [T + "test_a_non_converging_candidate_is_recorded_not_raised"]),
    ("F44 the error type is not recorded", S, 'error=f"{type(exc).__name__}: {exc}"[:160], n_converged=0,', 'error=f"{exc}"[:160], n_converged=0,', [T + "test_a_non_converging_candidate_is_recorded_not_raised"]),
    ("F45 arm A may have 3 P users when an arm is SUPPORTED", S, "if pb >= P_MIN_USERS and pa <= 2:", "if pb >= P_MIN_USERS and pa <= 3:", [RD]),
    ("F46 over-selection tolerance 3 for REFUTED", S, "if pb <= 2 and over_b <= over_a + 2:", "if pb <= 2 and over_b <= over_a + 3:", [RD]),
    ("F47 REFUTED allows 3 P users", S, "if pb <= 2 and over_b <= over_a + 2:", "if pb <= 3 and over_b <= over_a + 2:", [RD]),
    ("F48 an explanation is REFUTED when any arm is", S, 'if all(v == "REFUTED" for v in vals):\n        return "REFUTED at the declared strength"', 'if any(v == "REFUTED" for v in vals):\n        return "REFUTED at the declared strength"', [EX]),
    ("F49 an explanation is SUPPORTED only when all arms are", S, 'if "SUPPORTED" in vals:\n        return "SUPPORTED"\n    if all(v == "REFUTED" for v in vals):\n        return "REFUTED at the declared strength"', 'if all(v == "SUPPORTED" for v in vals):\n        return "SUPPORTED"\n    if all(v == "REFUTED" for v in vals):\n        return "REFUTED at the declared strength"', [EX]),
    ("F50 more than a third may stay over-selected", S, "over[c] <= len(p_users) / 3.0", "over[c] <= len(p_users) / 2.0", [PEN]),
    ("F51 three extra under-selected users allowed", S, "under_c <= under_base + 2", "under_c <= under_base + 3", [PEN]),
    ("F52 a multiplier above 8 is needed for REFUTED", S, "if med > 4.0:", "if med > 8.0:", [PEN]),
    ("F53 two P users are enough for a penalty verdict", S, "if len(p_users) < P_MIN_USERS:\n        return \"UNTESTED\"", "if len(p_users) < 2:\n        return \"UNTESTED\"", [PEN]),
    ("F54 no multiplier counts as zero", S, "needed = sorted(math.inf if m is None else m for m in needed)", "needed = sorted(0.0 if m is None else m for m in needed)", [PEN]),
    ("F55 the penalty explanation needs all cells supported", S, 'if "SUPPORTED" in vals:\n        return "SUPPORTED"\n    if all(v == "REFUTED" for v in vals):\n        return "REFUTED"', 'if all(v == "SUPPORTED" for v in vals):\n        return "SUPPORTED"\n    if all(v == "REFUTED" for v in vals):\n        return "REFUTED"', [PEN]),
    ("F56 control cells enter the penalty readings", S, "        if planted == 3:\n            base = cells.get((3, t_train, \"A\"))", "        if planted >= 3:\n            base = cells.get((3, t_train, \"A\"))", [ANA]),
    ("F57 explanation (a) has only the drift arm", S, '"(a) a within-regime drift or weekly cycle": ("E", "W")', '"(a) a within-regime drift or weekly cycle": ("E",)', [ANA]),
    ("F58 the arms are read against the 240-day arm A", S, "cells.get((3, 120, arm)), cells.get((3, 120, \"A\"))", "cells.get((3, 240, arm)), cells.get((3, 120, \"A\"))", [ANA]),
]
if __name__ == "__main__":
    sys.exit(R.run(MUT, sys.argv[1] if len(sys.argv) > 1 else None, workers=int(sys.argv[2]) if len(sys.argv) > 2 else 2))
