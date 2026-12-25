# WP11 step 3a: C1 as an opt-in product engine

Labels: **RUN**, **READ**, **REPORTED**, **INFERENCE**, **UNKNOWN**. Criteria: `tests/PREDECLARED_CRITERIA_WP11.md` Part 3g, declared before any product code. Python 3.12.3, repo pins (without the Windows / old-Python packages colorama, exceptiongroup, tomli, which were not in the wheel set). Synthetic data only; no golden, evaluation or reserve data was read. No accuracy claim is made.

## What changed (`backbone/hssm/variants.py` only)
- `fit_hssm(model_type="baseline+dw1+b1+tf")`: DW1, the B1 fixed dwell, one full covariance tied across states, shrunk toward the diagonal of the fitted rows' covariance with nu = F + 2.
- Opt-in. The default `baseline`, `baseline+dw1` and `baseline+dw1+b1` are unchanged.
- One difference from the study class, on purpose: the penalty is added to the log-likelihood only inside EM. `fit_hssm` runs a further forward pass before it reads the BIC, and the study class would have reported the penalised value there.
- Without a persistence time scale the fit falls back to DW1 (diagonal) and records `tf_applied: false`.

## Limits
- Regime means and covariance are in DW1 units; scoring new days needs the recorded whitening matrix (the same limit as DW1 and B1).
- `model.var` is only the diagonal of the covariance. Code that rebuilds a model from `mu` and `var` alone would drop the correlations; `model.cov` / `emission_covariances` hold the full matrix.
- DW1 needs more than F + 1 pairs of consecutive present days (more than 13 pairs at F = 12).

## Checks (RUN)
- Product equals study bit for bit (means, covariance, transitions, log-likelihood, BIC), 3 seeds, K = 2 and 3.
- Baseline batteries against `aebcf71`: fast PASS, full PASS, 12 of 12 each (`wp11_evidence/battery_step3a_{fast,full}.txt`).
- Mutation (`mutation_wp11_variants_tf.py`, 22 mutants): run 1 20 of 22; run 2 21 of 22 after T21 was made to fail by assertion. T07 (var not refreshed in the M-step) is equivalent: `_sync_cov` rebuilds `var` from `cov` before every emission evaluation and at the end of the fit. Control passed in both runs.
- Full suite: **2014 passed, 1 failed, 1 skipped, 5 xfailed** (31 min 31 s; `wp11_evidence/full_suite_step3a.txt`). The failure is `test_wp10b_f4_generator_kernels.py::test_the_wp8_norm_is_the_one_of_the_skylakex_kernel...`: this container's OpenBLAS picks the Haswell kernel, and the test asks whether the machine reproduces the WP8 machine's last bit. It fails the same way on the pre-change tree `aebcf71`, and the file passes 22 of 22 with `OPENBLAS_CORETYPE=SkylakeX`. So acceptance (4) of Part 3g is **not met as worded on this machine**; the cause is the machine, not this change.
- The batteries compare the two trees on this same machine, so they are not affected.
- Not pushed: an automatic safety check refused a commit-and-push to the public remote, so the step 3a commits are local and in the export only.
