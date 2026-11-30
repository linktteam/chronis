"""WP11 F5 Part 3d/3e: mutation control of the hard-quality candidates (f5_hq.py), the population prior (f5_prior.py) and the study helpers (f5_pop.py, f5_hq_eval.py)
against tests/test_wp11_f5_dw.py and tests/test_wp11_f5_pop.py. Caught only if the NAMED test fails by its own assertion; the unmutated control runs first.
usage: PYTHONPATH=. python3.12 integration_report/wp11/scripts/mutation_wp11_f5_b.py [out.txt] [workers]"""
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "wp10b" / "scripts"))
import mutation_runner10b as R

R._BASE_IGNORE = shutil.ignore_patterns(".git", "__pycache__", ".pytest_cache", "wp7r_evidence", "wp8_evidence", "wp9_evidence", "wp10a_evidence", "wp10b_evidence", "wp11_evidence")

HQ = "integration_report/wp11/scripts/f5_hq.py"
PR = "integration_report/wp11/scripts/f5_prior.py"
PO = "integration_report/wp11/scripts/f5_pop.py"
T = "tests/test_wp11_f5_dw.py::"
TP = "tests/test_wp11_f5_pop.py::"
FC = T + "test_full_covariance_candidates_fit_keep_the_dwell_and_count_parameters"
FLL = T + "test_full_covariance_loglik_equals_the_gaussian_density_and_ignores_missing_rows"
SHRINK = T + "test_full_covariance_m_step_is_the_declared_shrinkage"
PI = T + "test_persistence_init_uses_smoothed_clusters_and_only_the_special_run"
MONO = TP + "test_prior_em_is_monotone_on_short_windows_and_reports_the_plain_loglik"
PULL = TP + "test_prior_pulls_the_means_toward_the_population_on_few_days"
BLEND = TP + "test_blend_uses_the_population_covariance_when_the_user_has_too_few_pairs"
LOO = TP + "test_population_summary_and_leave_one_out"
ENTRY = TP + "test_population_entry_returns_means_in_z_units"
SEL = TP + "test_selected_k_skips_collapsed_and_unconverged"
KL = TP + "test_kl_and_the_information_measure"
SETS = TP + "test_own_settings_share_or_differ_in_regime_shapes"

MUT = [
    ("B01 tied covariance not tied", HQ, "                self.cov = np.stack([C] * self.K)", "                self.cov = np.stack([_floor((s + self.nu * self.target) / (n + self.nu)) for n, s in zip(n_k, S_k)])", [FC]),
    ("B02 covariance parameters counted per state for TF", HQ, "            cov = F * (F + 1) // 2 * (1 if self.cov_mode == \"TF\" else K)", "            cov = F * (F + 1) // 2 * K", [FC]),
    ("B03 no shrinkage pseudo-count", HQ, "            self.nu = self.F + 2.0", "            self.nu = 0.0", [FC, FLL, SHRINK]),
    ("B04 penalty not added to the monitored objective", HQ, "            self.log_likelihood_ = float(self.log_likelihood_) + self._penalty()     # EM monitors the penalised objective", "            pass", [FC]),
    ("B05 variances not synced to the covariance", HQ, "            self.var = np.stack([np.diag(c).copy() for c in self.cov])\n            self._cov_by_mu", "            self._cov_by_mu", [FC]),
    ("B06 missing rows get a density", HQ, "            full = ~is_nan.any(axis=1)\n            partial", "            full = ~is_nan.all(axis=1)\n            partial", [FLL]),
    ("B07 log-determinant dropped", HQ, "                ll[full, k] = -0.5 * ((D * sol).sum(axis=1) + logdet + self.F * np.log(2 * np.pi))", "                ll[full, k] = -0.5 * ((D * sol).sum(axis=1) + self.F * np.log(2 * np.pi))", [FLL]),
    ("B08 persistence window not halved", HQ, "    w = max(1, int(round(mean_dwell / 2)))", "    w = max(1, int(round(mean_dwell)))", [PI]),
    ("B09 every run uses the persistence start", HQ, "            if self.run_seed == special_seed:", "            if True:", [PI]),
    ("B10 prior component chosen after the update", PR, "            js = [int(np.argmax(self._log_prior_k(k))) for k in range(self.K)]     # the prior component chosen at the CURRENT parameters (monotonicity)\n            super()._m_step(X, regime_post, entry_post, xi_counts)", "            super()._m_step(X, regime_post, entry_post, xi_counts)\n            js = [int(np.argmax(self._log_prior_k(k))) for k in range(self.K)]", [MONO]),
    ("B11 prior not in the monitored objective", PR, "            self.log_likelihood_ = float(self.log_likelihood_) + self._penalty()\n            return out", "            return out", [MONO]),
    ("B12 stored log-likelihood keeps the penalty", PR, "                self.log_likelihood_ = float(self.log_likelihood_) - self._penalty()", "                pass", [MONO]),
    ("B13 means not shrunk", PR, "                    mu = (float((w * x).sum()) + n0 * P[j, f]) / (n + n0)", "                    mu = float((w * x).sum()) / (n + 1e-12)", [PULL]),
    ("B14 user covariance ignored", PR, "    C = pop[\"C_pop\"] if C_u is None else (m * C_u + M0 * pop[\"C_pop\"]) / (m + M0)", "    C = pop[\"C_pop\"]", [BLEND]),
    ("B15 population ignored when the user has too few pairs", PR, "    C = pop[\"C_pop\"] if C_u is None else", "    C = np.eye(X.shape[1]) if C_u is None else", [BLEND]),
    ("B16 M0 halved", PR, "M0 = 30.0", "M0 = 15.0", [BLEND]),
    ("B17 leave-one-out keeps the user", PO, "    pop = PR.population_summary([e for u, e in entries.items() if u != str(leave_out)])", "    pop = PR.population_summary(list(entries.values()))", [LOO]),
    ("B18 population means left in DW1 units", PO, "    return dict(C=np.asarray(rec[\"C\"]), tau=rec[\"tau\"], means_z=mu_w @ np.linalg.inv(W))", "    return dict(C=np.asarray(rec[\"C\"]), tau=rec[\"tau\"], means_z=mu_w)", [ENTRY]),
    ("B19 collapsed fits selectable", PO, "if v.get(\"ok\") and not v.get(\"collapsed\") and v.get(\"n_converged\", 1) > 0", "if v.get(\"ok\") and v.get(\"n_converged\", 1) > 0", [SEL]),
    ("B20 information uses the largest KL", PO, "    k = min(kls)", "    k = max(kls)", [KL]),
    ("B21 KL without the variance ratio", PO, "    return float(0.5 * np.sum(np.log(v2 / v1) + (v1 + (m1 - m2) ** 2) / v2 - 1.0))", "    return float(0.5 * np.sum((v1 + (m1 - m2) ** 2) / v2 - 1.0))", [KL]),
    ("B22 SHARED setting keeps per-user offsets", PO, "        spec = IdentitySpec(n_regimes=3, sep_lo=mid, sep_hi=mid, sd_log_loading=0.0, sd_log_noise=0.0, offset_sd=0.0, ar=0.0)", "        spec = IdentitySpec(n_regimes=3, sep_lo=mid, sep_hi=mid, sd_log_loading=0.0, sd_log_noise=0.0, offset_sd=0.3, ar=0.0)", [SETS]),
] 
# B06 (all-missing test for the full path) is judged EQUIVALENT: the full path then also takes the partially missing rows and gives them NaN, but the partial-row
# loop that follows overwrites every partially missing row with its marginal density, so the output is identical. Kept and reported as an equivalent survivor.
# B05 (variances not synced inside the M-step) is judged EQUIVALENT: every use of the variances goes through `_emission_loglik`, which calls `_sync_cov` first, and `fit`
# syncs again at the end, so the in-step line only keeps the attribute tidy between steps. Kept and reported as an equivalent survivor.

if __name__ == "__main__":
    only = os.environ.get("MUT_ONLY")
    chosen = [m for m in MUT if m[0].split()[0] in only.split(",")] if only else MUT
    sys.exit(R.run(chosen, sys.argv[1] if len(sys.argv) > 1 else None, workers=int(sys.argv[2]) if len(sys.argv) > 2 else 2))
