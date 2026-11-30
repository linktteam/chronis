# WP11 F5 checkpoint: the hard K rule, DW1 + B1 in `fit_hssm`, the scorer against opa's metrics (STOP before any evaluation seed)

Labels: **RUN**, **READ**, **REPORTED**, **INFERENCE**, **UNKNOWN**. Criteria `tests/PREDECLARED_CRITERIA_WP11.md` Part 3c with the owner's note (dated; the note arrived after the computation, as the criteria file states). Python 3.12.3 with the repo pins. Development data only: **evaluation users 12101..12136 and reserve 12901..12999 untouched**. Nothing here is an acceptance result; the bars are frozen (easy 0.95, hard 0.788; aspiration 0.95 and hard stretch 0.90 reported separately, never a pass or fail).

## 1. The hard K rule (owner ruling 2)

**Candidates** (on the B1 fits, K = 2..6): H1 = held-out one-step predictive likelihood with the dwell fixed (train 120 days, score the last 30); S(s0) = the largest K whose smallest pairwise separation is at least s0, each of s0 = 1.0, 1.25, 1.5, 2.0, 2.5, 3.0 its own candidate. **Chosen on my own generator only** (development users 12001..12018, 18 per cell; correct = selected K equals planted K; `wp11_evidence/f5_krule_own.txt`):

| rule | K=2 AR 0.4 | K=2 indep. | K=3 AR 0.4 | K=3 indep. | K=4 AR 0.4 | K=4 indep. | total | non-inferior to BIC |
|---|---|---|---|---|---|---|---|---|
| BIC (reference) | 16 | 17 | 10 | 9 | 5 | 5 | 62 | |
| H1 held-out | 12 | 9 | 11 | 8 | 4 | 3 | 47 | no |
| S1.0 | 11 | 15 | 10 | 10 | 7 | 6 | 59 | no |
| **S1.25** | 16 | 17 | 10 | 10 | 5 | 6 | **64** | **yes** |
| S1.5 | 18 | 17 | 10 | 10 | 2 | 3 | 60 | no |
| S2.0 / S2.5 / S3.0 | 18/18/18 | 17/17/17 | 7/6/5 | 6/5/4 | 2/1/0 | 2/1/0 | 52/48/44 | no |

Winner (my rule and the owner's rule give the same answer; no tie): **S1.25**, which improves on BIC in two cells (+1 each).
**One pack check** (`f5_krule_pack.txt`; B1 fits, metric = opa's code, see section 3):

| tier | K = 3 selected | macro-F1 at the chosen K, mean (95% bootstrap) | transitions P / R / FP per 100 days |
|---|---|---|---|
| easy | 8 of 10 (Wilson 0.49 to 0.94); 2 users K = 4 | 0.997 (0.993 to 1.000) | 1.00 / 1.00 / 0.0 |
| hard | **0 of 10** (Wilson 0.00 to 0.28); all K = 2 | 0.502 (0.479 to 0.525) | 0.44 / 0.60 / 2.8 |

For comparison, B1 with BIC (Part 3b): easy 10 of 10, macro-F1 1.000; hard 0 of 10, 0.502.
**Reading.** No label-free K rule found here recovers K = 3 on hard. The reason is in the fits (RUN, descriptive, after the check): under B1 the hard users' smallest separation is 0.52 to 0.86 at K = 3 and already 0.67 to 1.06 at K = 2, and BIC prefers K = 2 by 31 to 91 points. The third hard regime is not resolvable from 150 days of these features by any of the rules tried; S1.25's small gain on my generator (+2 of 108) did not carry to the pack and cost two easy users. **INFERENCE / recommendation:** keep BIC as B1's K rule; the hard tier with a label-free K stays at about 0.50 macro-F1, and at the planted K at 0.707 mean (0.765 median). **The label-free fit does not reach the hard bar of 0.788; I do not claim it.** No other rule was tried on the pack.

## 2. DW1 + B1 in `fit_hssm` (owner ruling 4a)

- `backbone/hssm/variants.py` (new) and `fitting.py`: `fit_hssm(model_type="baseline+dw1")` and `fit_hssm(model_type="baseline+dw1+b1")`; the result's `model_identity` is that string and `convergence_metadata["engine_variant"]` records the whitening matrix, the time scale and the mean dwell by K (regime parameters are in DW1 units). DW1 differences and the persistence time scale use the calendar lattice when timestamps are given (a gap is not a pair of consecutive days). A row with any missing feature becomes a missing row under DW1.
- **An unknown `model_type` is refused** (`ValueError` before any fit; `variants.require_known_model_type` is the one-line startup check a service runs). Before WP11 an unknown name silently fell through to the baseline; known names are unchanged.
- `fit_with_random_restarts(model_cls=None)` and `select_k_by_bic(model_cls_for_k=None)`: defaults build `GaussianHSMM` exactly as before.
- **Bit-identity (RUN):** the 12 + 12 baseline batteries (`integration_report/wp9/scripts/a1_battery.py`, reference = clean export of the WP10B code head `36b39ee`, new = clean export of `aebcf71`): **fast PASS, full PASS**, 12 of 12 each, every fitted output, BIC, status field and restart_summary key identical (`wp11_evidence/battery_f5_variants_fast.txt`, `..._full.txt`).
- **Product = study (RUN):** for easy seed 002, `fit_hssm(model_type="baseline+dw1+b1")` gives the study's time scale, `bic_by_k` equal for every K and identical day states (checked once; the batteries are the default-path proof).
- **Full suite (RUN, 3.12, pins, at `5024de6`):** **1960 passed, 1 skipped (the F1 skip, unchanged), 5 xfailed (the five approved, unchanged)**, 33 min 15 s (`wp11_evidence/full_suite_f5_checkpoint.txt`).
- **Tests:** `tests/test_wp11_variants.py`, 12 tests. **Mutation** (`mutation_wp11_variants.py`, 19 mutants): run 1 15 of 19 (3 missing tests added: timestamps gap, eigenvalue floor, growing autocorrelation); run 2 **18 of 19**, the survivor V06 judged **equivalent** (the whitening matrix is dense, so one missing feature already makes the whole row missing through the product; the explicit line only matters for a diagonal matrix). Control passed in each run.

## 3. My scorer against opa's `eval/metrics.py` (owner ruling 5)

The file (sha256 b905419..., verified) is kept outside the repository and passed by path (`integration_report/wp11/scripts/f5_opa_check.py` refuses a file with another hash). **Macro-F1: identical** on every pack record and method (largest difference 0). **Transitions: mine differed** (my earlier reading of the description kept a "confirmed label" and matched greedily); opa's code counts any change into a real label that holds 3 observed days and matches one-to-one minimising timing error, with precision 0 when nothing is predicted. I changed my scorer to behave as opa's code; it is now **identical on every pack record** (`wp11_evidence/f5_opa_check.txt`). With opa's code the current production fits (K = 4) give transition precision easy 0.54, hard 0.23 and 3.5 and 5.6 false transitions per 100 days, matching opa's REPORTED 0.23 to 0.56 and 3.4 to 5.4. All reports that use transitions were regenerated (`f5_forced_k_report_v2.txt`, `f5_p3a_pack.txt`, `f5_krule_pack.txt`). Mutation sets touching the scorer rerun: prototype set **35 of 35**.

## 4. Still to do before the evaluation (not started; owner rulings 3 and 4b)

1. Model quality on hard (planted-K mean 0.707 < 0.788) and then the pre-declared population-prior inspection (prior on versus off; kept only if it helps the early days without hurting day 150).
2. Part 3 success measure (K accuracy per cell with Wilson intervals, macro-F1, transitions, accuracy-by-days at 14, 21, 30, 60 and 150 days, and how the persistence estimate behaves at 14 and 21 days), declared before one evaluation on 12101..12136.

## 5. Owner decisions

1. K rule for B1: keep BIC (my recommendation; section 1) or adopt S1.25.
2. Go-ahead for item 4.1 (hard model quality) before or after declaring Part 3; my suggestion: the hard model-quality work first, on development data, then Part 3 and the single evaluation.
