"""WP11 step 3a: mutation control of the C1 product class in `backbone/hssm/variants.py` against `tests/test_wp11_variants_tf.py` (runner: mutation_runner10b.py).
usage: PYTHONPATH=. python3.12 integration_report/wp11/scripts/mutation_wp11_variants_tf.py [out.txt] [workers]"""
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "wp10b" / "scripts"))
import mutation_runner10b as R

R._BASE_IGNORE = shutil.ignore_patterns(".git", "__pycache__", ".pytest_cache", "wp7r_evidence", "wp8_evidence", "wp9_evidence", "wp10a_evidence", "wp10b_evidence", "wp11_evidence")

V = "backbone/hssm/variants.py"
T = "tests/test_wp11_variants_tf.py::"
STUDY = T + "test_the_product_class_is_the_study_class_bit_for_bit"
TIED = T + "test_the_covariance_is_tied_full_and_counted"
MSTEP = T + "test_the_m_step_is_the_declared_shrinkage"
PLAIN = T + "test_the_likelihood_is_plain_after_the_fit_and_em_monitors_the_penalised_value"
RESTORE = T + "test_a_restored_mean_brings_back_its_covariance"
RUN = T + "test_fit_hssm_runs_c1_with_identity_metadata_and_plain_bic"
FALL = T + "test_c1_without_a_time_scale_falls_back_to_dw1_and_says_so"
ALONE = T + "test_b1_alone_keeps_its_diagonal_model_and_metadata"

MUT = [
    ("T01 nu changed", V, "TF_NU_EXTRA = 2.0", "TF_NU_EXTRA = 1.0", [MSTEP, STUDY]),
    ("T02 eigenvalue floor changed", V, "TF_EIG_REL = 1e-6", "TF_EIG_REL = 1e-1", [MSTEP, STUDY]),
    ("T03 shrink target is the full covariance", V, "self.target = np.diag(np.diag(np.cov(X[full].T)))", "self.target = np.cov(X[full].T)", [MSTEP, STUDY]),
    ("T04 no shrinkage", V, "(sum(S) + self.nu * self.target) / (sum(n) + self.nu)", "sum(S) / sum(n)", [MSTEP]),
    ("T05 covariance not tied", V, "            self.cov = np.stack([C] * self.K)\n", "            self.cov = np.stack([_floor_eigenvalues((s + self.nu * self.target) / (m + self.nu)) for s, m in zip(S, n)])\n", [TIED, MSTEP]),
    ("T06 covariance stays diagonal", V, "            self.cov = np.stack([C] * self.K)\n", "            self.cov = np.stack([np.diag(np.diag(C))] * self.K)\n", [TIED, MSTEP]),
    ("T07 var not the diagonal of cov", V, "            self.var = np.stack([np.diag(c).copy() for c in self.cov])\n            self._cov_by_mu = (", "            self._cov_by_mu = (", [TIED]),
    ("T08 restore keeps the newest covariance", V, "                    self.cov = c.copy()\n                    break", "                    break", [RESTORE]),
    ("T09 penalty not monitored by EM", V, "            if self._in_em:                                       #", "            if False:                                       #", [PLAIN, STUDY]),
    ("T10 penalty leaks into later passes", V, "            if self._in_em:                                       #", "            if True:                                       #", [PLAIN, RUN]),
    ("T11 the EM flag is never cleared", V, "            finally:\n                self._in_em = False", "            finally:\n                self._in_em = True", [PLAIN, RUN]),
    ("T12 the fitted likelihood stays penalised", V, "self.log_likelihood_ = float(self.log_likelihood_) - self._penalty()", "self.log_likelihood_ = float(self.log_likelihood_)", [PLAIN, STUDY]),
    ("T13 penalty sign", V, "return float(-0.5 * self.nu *", "return float(0.5 * self.nu *", [PLAIN, STUDY]),
    ("T14 parameters counted as diagonal", V, "return super().n_params() - self.K * self.F + self.F * (self.F + 1) // 2", "return super().n_params()", [TIED, STUDY]),
    ("T15 covariance per state counted", V, "self.F * (self.F + 1) // 2\n", "self.K * self.F * (self.F + 1) // 2\n", [TIED]),
    ("T16 emission ignores correlations", V, "                sol = np.linalg.solve(C, D.T).T", "                sol = D / np.diag(C)", [STUDY, PLAIN]),
    ("T17 covariances reported as diagonal", V, "            return [c.copy() for c in self.cov]", "            return [np.diag(np.diag(c)) for c in self.cov]", [TIED, RUN]),
    ("T18 identity string", V, "            return DW1_B1_TF\n\n    return TiedCovHSMM", "            return DW1_B1\n\n    return TiedCovHSMM", [RUN]),
    ("T19 fit_hssm builds the B1 class", V, "return tied_cov_class(d) if model_type == DW1_B1_TF else fixed_dwell_class(d)", "return fixed_dwell_class(d)", [RUN]),
    ("T20 B1 alone gets the full covariance", V, "return tied_cov_class(d) if model_type == DW1_B1_TF else fixed_dwell_class(d)", "return tied_cov_class(d)", [ALONE]),
    ("T21 tf_applied not recorded", V, "        meta[\"tf_applied\"] = tau is not None\n", "        pass\n", [RUN, FALL]),
    ("T22 tf_applied recorded for every variant", V, "    if model_type == DW1_B1_TF:\n        meta[\"tf_applied\"]", "    if True:\n        meta[\"tf_applied\"]", [FALL, ALONE]),
]

if __name__ == "__main__":
    sys.exit(R.run(MUT, sys.argv[1] if len(sys.argv) > 1 else "mutation_wp11_variants_tf.txt", workers=int(sys.argv[2]) if len(sys.argv) > 2 else 2))
