"""WP11 F5: mutation control of the product variants (`backbone/hssm/variants.py` and their wiring in `fitting.py`) against `tests/test_wp11_variants.py`.
Caught only if the NAMED test fails by its own assertion (runner: mutation_runner10b.py); the unmutated control runs first in the same invocation.
usage: PYTHONPATH=. python3.12 integration_report/wp11/scripts/mutation_wp11_variants.py [out.txt] [workers]"""
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "wp10b" / "scripts"))
import mutation_runner10b as R

R._BASE_IGNORE = shutil.ignore_patterns(".git", "__pycache__", ".pytest_cache", "wp7r_evidence", "wp8_evidence", "wp9_evidence", "wp10a_evidence", "wp10b_evidence", "wp11_evidence")

V = "backbone/hssm/variants.py"
FT = "backbone/hssm/fitting.py"
T = "tests/test_wp11_variants.py::"
KNOWN = T + "test_known_model_types_and_refusal_of_an_unknown_name"
REFUSE = T + "test_fit_hssm_refuses_an_unknown_model_type_before_fitting"
STUDY = T + "test_dw1_is_the_study_transform_and_uses_the_calendar_lattice"
MISS = T + "test_dw1_makes_a_row_with_any_missing_feature_missing"
TAU = T + "test_b1_time_scale_fallback_and_dwell_formula"
FIXED = T + "test_fixed_dwell_model_keeps_its_dwell_and_counts_fewer_parameters"
META = T + "test_variant_fits_carry_their_identity_and_metadata_and_the_baseline_does_not"
FALL = T + "test_b1_without_a_time_scale_falls_back_to_dw1_and_says_so"
GAP = T + "test_dw1_with_timestamps_differs_only_where_the_calendar_has_a_gap"
FLOOR = T + "test_whitening_floors_a_near_zero_eigenvalue"
GROW = T + "test_a_growing_autocorrelation_gives_no_time_scale"
CLS = T + "test_the_restart_loop_builds_the_given_model_class"

MUT = [
    ("V01 an unknown name is accepted", V, "    if not isinstance(model_type, str) or model_type not in KNOWN_MODEL_TYPES:\n        raise", "    if not isinstance(model_type, str):\n        raise", [KNOWN]),
    ("V02 fit_hssm does not check the name", FT, "    require_known_model_type(model_type)                      # WP11", "    pass                      # WP11", [REFUSE]),
    ("V03 differences of rows, not calendar days", V, "    D = consecutive_differences(calendar_rows(X, timestamps))", "    D = consecutive_differences(X)", [STUDY, GAP]),
    ("V04 no robust step", V, "        return OAS(assume_centered=False).fit(D[mcd.support_]).covariance_", "        return OAS(assume_centered=False).fit(D).covariance_", [STUDY]),
    ("V05 no shrinkage", V, "        return OAS(assume_centered=False).fit(D[mcd.support_]).covariance_", "        return np.cov(D[mcd.support_].T)", [STUDY]),
    ("V06 partially missing rows kept", V, "    Y[np.isnan(X).any(axis=1)] = np.nan", "    Y[np.isnan(X).all(axis=1)] = np.nan", [MISS]),
    ("V07 eigenvalue floor removed", V, "    lam = np.maximum(lam, EIG_FLOOR * lam.max())", "    lam = lam", [FLOOR]),
    ("V08 dwell formula without K", V, "    return float(np.clip(K / ((K - 1) * (1.0 - np.exp(-1.0 / tau))), B1_D_MIN, dmax))", "    return float(np.clip(1.5 / (1.0 - np.exp(-1.0 / tau)), B1_D_MIN, dmax))", [TAU]),
    ("V09 a positive slope gives a time scale", V, "    return float(-1.0 / b) if b < 0 else None", "    return float(abs(1.0 / b)) if b != 0 else None", [TAU, GROW]),
    ("V10 EM updates the dwell", V, "            super()._m_step(X, regime_post, entry_post, xi_counts)\n            self._set_dwell()", "            super()._m_step(X, regime_post, entry_post, xi_counts)", [FIXED, META]),
    ("V11 BIC counts the dwell parameters", V, "            return super().n_params() - 2 * self.K", "            return super().n_params()", [FIXED]),
    ("V12 the identity string of the fixed-dwell model", V, "        @property\n        def model_identity(self) -> str:\n            return DW1_B1", "        @property\n        def model_identity(self) -> str:\n            return DW1", [FIXED]),
    ("V13 DW1 identity not recorded", FT, "        model_identity=variant_meta[\"name\"] if variant_meta is not None else model.model_identity,", "        model_identity=model.model_identity,", [META]),
    ("V14 metadata recorded for the baseline too", FT, "    if variant_meta is not None:                             # recorded only for an opt-in variant", "    if True:                             # recorded only for an opt-in variant", [META]),
    ("V15 the variant classes are not passed to the restarts", FT, "                model_cls=model_cls_for_k(k) if model_cls_for_k is not None else None,", "                model_cls=None,", [META]),
    ("V16 the restart loop ignores model_cls", FT, "        model = (model_cls or GaussianHSMM)(n_regimes=n_regimes", "        model = GaussianHSMM(n_regimes=n_regimes", [CLS]),
    ("V17 the fallback still fixes a dwell", V, "    if tau is None:\n        meta[\"b1_applied\"] = False\n        return Y, None, meta", "    if tau is None:\n        tau = 5.0\n    if False:\n        return Y, None, meta", [FALL]),
    ("V18 dw1 does not transform", V, "    Y = X @ W\n", "    Y = X.copy()\n", [STUDY]),
    ("V19 the variants are not applied", FT, "    if model_type in BASELINE_VARIANTS:                      # WP11 F5 opt-in variants", "    if False:                      # WP11 F5 opt-in variants", [META]),
] 
# V06 (partially missing rows kept) is judged EQUIVALENT: the whitening matrix is dense (OAS never returns an exactly diagonal covariance), so one missing feature already
# makes every column of that row NaN through X @ W; the explicit line guards the case of a diagonal W only. Kept in the set and reported as an equivalent survivor.

if __name__ == "__main__":
    only = os.environ.get("MUT_ONLY")
    chosen = [m for m in MUT if m[0].split()[0] in only.split(",")] if only else MUT
    sys.exit(R.run(chosen, sys.argv[1] if len(sys.argv) > 1 else None, workers=int(sys.argv[2]) if len(sys.argv) > 2 else 2))
