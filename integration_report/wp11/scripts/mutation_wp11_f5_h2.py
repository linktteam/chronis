"""WP11 F5 Part 3f: mutation control of the H2 model (f5_h2.py), the H2 study (f5_h2_study.py), its evaluation (f5_h2_eval.py) and the pack helpers (f5_h2_pack.py)
against tests/test_wp11_f5_h2.py and tests/test_wp11_f5_h2_study.py. Caught only if the NAMED test fails by its own assertion; the unmutated control runs first.
usage: PYTHONPATH=. python3.12 integration_report/wp11/scripts/mutation_wp11_f5_h2.py [out.txt] [workers]"""
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "wp10b" / "scripts"))
import mutation_runner10b as R

R._BASE_IGNORE = shutil.ignore_patterns(".git", "__pycache__", ".pytest_cache", "wp7r_evidence", "wp8_evidence", "wp9_evidence", "wp10a_evidence", "wp10b_evidence", "wp11_evidence")

H = "integration_report/wp11/scripts/f5_h2.py"
S = "integration_report/wp11/scripts/f5_h2_study.py"
E = "integration_report/wp11/scripts/f5_h2_eval.py"
P = "integration_report/wp11/scripts/f5_h2_pack.py"
T = "tests/test_wp11_f5_h2.py::"
TS = "tests/test_wp11_f5_h2_study.py::"
DUR = T + "test_duration_law_is_exactly_zero_below_the_minimum_and_normalised"
FIT = T + "test_h2_fits_monotonically_and_recovers_segments"
LL = T + "test_stored_loglik_is_plain_and_n_params_counts_a_tied_covariance"
CAUSAL = T + "test_the_daily_layer_is_causal"
SHORT = T + "test_a_short_stretch_is_in_the_daily_layer_but_not_a_phase"
SPARSE = T + "test_sparsity_prior_changes_the_identity_and_keeps_rows_stochastic"
PULL = T + "test_duration_prior_pulls_toward_the_person_dwell_on_little_evidence"
CENS = T + "test_first_and_last_phases_are_censored_and_may_be_short"
MSTEP0 = T + "test_duration_m_step_ignores_the_censored_first_segment"
MSTEP = T + "test_m_step_covariance_is_the_declared_shrinkage_and_dirichlet_map"
PRIORM = T + "test_prior_mean_of_the_log_dwell"
MPRIOR = T + "test_duration_m_step_includes_the_prior"
PREFIX = T + "test_the_daily_layer_on_day_t_uses_only_days_up_to_t"
CONST = TS + "test_cells_and_constants_are_the_declared_ones"
FIRST = TS + "test_first_phase_is_left_censored"
CYCLE = TS + "test_cell_i_is_an_ordered_cycle_with_unequal_dwells"
RANDOM = TS + "test_cell_ii_order_is_random_not_a_cycle"
STRETCH = TS + "test_cell_iv_inserts_short_stretches_inside_long_phases"
DATA = TS + "test_make_data_uses_the_labels_and_hetero_spec"
MAP = TS + "test_map_strict_is_one_to_one_and_macro_f1_covers_all_planted_regimes"
RATES = TS + "test_stretch_rates_false_phase_and_daily_detection"
SEL = TS + "test_select_k_rules"
RULE = TS + "test_choose_rule_eligibility_and_tie_to_the_simpler"
SUCC = TS + "test_success_rule_conditions"
DELAY = TS + "test_delays_per_planted_change"
KL = TS + "test_planted_kl_with_pooled_covariance"
LAYERS = TS + "test_score_layers_reports_both_layers"

MUT = [
    ("H01 minimum 5 days", H, "D_MIN = 7", "D_MIN = 5", [DUR]),
    ("H02 epsilon instead of -inf below the minimum", H, "    out = np.full((len(mu), dmax), NINF)", "    out = np.full((len(mu), dmax), -1e10)", [DUR]),
    ("H03 law not renormalised on 7..90", H, "        out[k, ok] = lp - logsumexp(lp)", "        out[k, ok] = lp", [DUR]),
    ("H04 first segment with the interior law (forward)", H, "            entry[0] = log_pi[:, None] + res", "            entry[0] = log_pi[:, None] + dlp", [CENS]),
    ("H05 first phase with the interior law (Viterbi)", H, "                                cand_int = log_pi[k] + res[k, dd - 1] + seg", "                                cand_int = log_pi[k] + dlp[k, dd - 1] + seg", [CENS]),
    ("H06 last phase not right-censored (Viterbi)", H, "                                cand_last = base + lsurv[k, dd - 1] + seg", "                                cand_last = base + dlp[k, dd - 1] + seg", [CENS]),
    ("H07 first-segment entries in the duration M-step", H, "                w = entry_post[1:, k, :].sum(axis=0)[ok]", "                w = entry_post[:, k, :].sum(axis=0)[ok]", [MSTEP0]),
    ("H08 duration prior dropped from the M-step", H, "                    return -float((w * lp).sum() + norm.logpdf(m, loc=self._prior_mean(s), scale=PRIOR_SD))", "                    return -float((w * lp).sum())", [PULL, FIT, MPRIOR]),
    ("H09 Dirichlet not applied", H, "                c = np.maximum(c + self.dirichlet_alpha - 1.0, A_FLOOR)", "                c = np.maximum(c, A_FLOOR)", [MSTEP]),
    ("H10 penalty not monitored", H, "            self.log_likelihood_ = ll + self._penalty()", "            self.log_likelihood_ = ll", [LL]),
    ("H11 stored log-likelihood keeps the penalty", H, "                self.log_likelihood_ = float(self.log_likelihood_) - self._penalty()", "                pass", [LL]),
    ("H12 daily layer smoothed (not causal)", H, "                alpha = self._forward(X)[3]\n                return np.argmax(logsumexp(alpha, axis=2), axis=1)", "                return np.argmax(self._forward_backward(X)[0], axis=1)", [CAUSAL, PREFIX]),
    ("H13 covariance counted per state", H, "        return super().n_params() - K * F + F * (F + 1) // 2", "        return super().n_params() - K * F + K * F * (F + 1) // 2", [LL]),
    ("H14 interior phases without the minimum (Viterbi)", H, "                                cand_int = base + dlp[k, dd - 1] + seg", "                                cand_int = base + lsurv[k, dd - 1] + seg", [FIT, SHORT]),
    ("H15 Dmax not forced to 90", H, "max_duration=DMAX_H2, seed=seed, **kw)", "max_duration=max_duration, seed=seed, **kw)", [FIT]),
    ("H16 prior mean without the sigma correction", H, "        return float(np.log(self.dwell_center) - sigma ** 2 / 2)", "        return float(np.log(self.dwell_center))", [PRIORM]),
    ("H17 no covariance shrinkage", H, "            self.nu = self.F + 2.0", "            self.nu = 0.0", [MSTEP]),
    ("H18 identity without the s", H, '    ident = "baseline+dw1+b1+tf+h2" + ("s" if alpha != 1.0 else "")', '    ident = "baseline+dw1+b1+tf+h2"', [SPARSE]),
    ("S01 cycle not ordered", S, "        cur = (cur + 1) % K if cyc else", "        cur = int(rng.choice([k for k in range(K) if k != cur])) if cyc else", [CYCLE]),
    ("S02 first phase not censored", S, "            d = int(rng.integers(1, d + 1))", "            d = d", [FIRST]),
    ("S03 cell ii as a cycle", S, "    cyc = cell == \"i\"", "    cyc = cell in (\"i\", \"ii3\")", [RANDOM]),
    ("S04 host phases of any length", S, "if e0 - s0 >= STRETCH_HOST_MIN", "if e0 - s0 >= 0", [STRETCH]),
    ("S05 stretch at the host's edge", S, "range(max(lo_b, s0 + STRETCH_MARGIN), min(hi_b, e0 - STRETCH_MARGIN) - L + 1)", "range(max(lo_b, s0), min(hi_b, e0) - L + 1)", [STRETCH]),
    ("S06 HETERO spec not used for iii", S, "    if cell == \"iii\":\n        spec", "    if cell == \"iii_\":\n        spec", [DATA]),
    ("S07 scaler from all days", S, "    mean = np.nanmean(raw[:T_TRAIN], axis=0)", "    mean = np.nanmean(raw, axis=0)", [DATA]),
    ("S08 N and B1 on every cell", S, "            if m in (\"N\", \"B1\") and c not in INFO_CELLS:\n                continue\n", "", [CONST]),
    ("E01 held-out K minimised", E, "        return max(c, key=lambda k: (c[k], -k)) if c else None", "        return min(c, key=lambda k: (c[k], k)) if c else None", [SEL]),
    ("E02 ICL reads the BIC", E, "        c = {k: v[\"icl\"] for k, v in ok.items()}", "        c = {k: v[\"bic\"] for k, v in ok.items()}", [SEL]),
    ("E03 eligibility tolerance 2", E, "EASY_F1_TOL, EASY_K_TOL, NONINF_K_TOL = 0.02, 1, 1", "EASY_F1_TOL, EASY_K_TOL, NONINF_K_TOL = 0.02, 1, 2", [RULE, SUCC]),
    ("E04 ties to the more complex rule", E, "    return next(r for r in RULES if r in cands and elig[r][\"total\"] == best), elig", "    return next(r for r in reversed(RULES) if r in cands and elig[r][\"total\"] == best), elig", [RULE]),
    ("E05 no minimum gain", E, "ok=bool(kc_h >= kc_c and mean >= MIN_GAIN and lo > 0))", "ok=bool(kc_h >= kc_c and lo > 0))", [SUCC]),
    ("E06 hard K condition dropped", E, "ok=bool(kc_h >= kc_c and mean >= MIN_GAIN and lo > 0))", "ok=bool(mean >= MIN_GAIN and lo > 0))", [SUCC]),
    ("E07 false phase needs the whole stretch", E, "min(e, s + L) - max(a, s) >= half", "min(e, s + L) - max(a, s) >= L", [RATES]),
    ("E08 stretches after the fitted rows counted", E, "        if s + L > t_max:\n            continue\n", "", [RATES]),
    ("E09 macro-F1 ignores the mask", E, "    m = np.ones(len(reg), bool) if mask is None else np.asarray(mask, bool)", "    m = np.ones(len(reg), bool)", [MAP]),
    ("E10 mapping many-to-one", E, "    rows, cols = linear_sum_assignment(-C)\n    mp = {labs[i]", "    rows, cols = np.arange(len(labs)), C.argmax(axis=1)\n    mp = {labs[i]", [MAP]),
    ("E11 easy F1 tolerance 0.05", E, "ok=bool(f_h >= f_c - EASY_F1_TOL and", "ok=bool(f_h >= f_c - 0.05 and", [SUCC]),
    ("E12 false-phase maximum 0.40", E, "FALSE_PHASE_MAX, DAILY_DET_MIN = 0.20, 0.50", "FALSE_PHASE_MAX, DAILY_DET_MIN = 0.40, 0.50", [SUCC]),
    ("E13 daily detection minimum 0.25", E, "FALSE_PHASE_MAX, DAILY_DET_MIN = 0.20, 0.50", "FALSE_PHASE_MAX, DAILY_DET_MIN = 0.20, 0.25", [SUCC]),
    ("P01 delay looks for the old regime", P, "        hit = np.flatnonzero(m[s:e] == r[s])", "        hit = np.flatnonzero(m[s:e] == r[s - 1])", [DELAY]),
    ("P02 delay in rows not days", P, "        out.append(int(idx[s + hit[0]] - idx[s]) if len(hit) else None)", "        out.append(int(hit[0]) if len(hit) else None)", [DELAY]),
    ("P03 KL takes the largest pair", P, "    return min(0.5 * float((mus[a] - mus[b]) @ Si @ (mus[a] - mus[b]))", "    return max(0.5 * float((mus[a] - mus[b]) @ Si @ (mus[a] - mus[b]))", [KL]),
    ("P04 daily layer not mapped", P, "        dm = mapped(fit[\"daily\"])", "        dm = np.asarray(fit[\"daily\"])", [LAYERS]),
]

if __name__ == "__main__":
    only = os.environ.get("MUT_ONLY")
    chosen = [m for m in MUT if m[0].split()[0] in only.split(",")] if only else MUT
    sys.exit(R.run(chosen, sys.argv[1] if len(sys.argv) > 1 else None, workers=int(sys.argv[2]) if len(sys.argv) > 2 else 2))
