# WP11 F5 on the golden development pack (seeds 1..10): results of steps 1 to 3 (diagnosis; no model change; no acceptance result)

Labels: **RUN**, **READ**, **REPORTED**, **INFERENCE**, **UNKNOWN**. Criteria: `tests/PREDECLARED_CRITERIA_WP11.md` Part 2, 2b, 2c, 2d (all dated 2026-11-29; each written before the analysis it governs). Environment: Python 3.12.3 with the repo pins, code head `36b39ee` (no product code changed in WP11 so far), 2 cores, `OPENBLAS_NUM_THREADS=1`.
Script `integration_report/wp11/scripts/f5_pack.py`, tests `tests/test_wp11_f5_pack.py`, mutation `integration_report/wp11/scripts/mutation_wp11_f5_pack.py`. Fits `wp11_evidence/f5_pack_fits.jsonl` (20 FULL baseline, 20 SPLIT, 20 arm Q, 20 arm R), analysis `wp11_evidence/f5_pack_analysis.txt`, descriptive diagnostics `f5_pack_describe.txt`, split-pair geometry `f5_pack_pieces.txt`, identity `f5_pack_identity.json`.

## 0. What this is, and what it is not

- **RUN:** the 20 development users of `golden_dev_seeds_1_10_for_soa` (easy and hard x Kolkata x seeds 1..10; 150 days, 144 to 150 present; 12 features; planted K = 3), with opa's engine settings from `fit.json` (`fit_hssm` call: candidate K, 10 initialisations, 200 iterations, seed 0, baseline model; Dmax 45), through the repository's own restart loop, K = 2..6.
- **Not done (UNKNOWN):** the seed-0 pack `golden_dev_for_soa_36b39ee.zip` has **not reached me**; step 1 is therefore done for development seeds 1..10 only. Nothing here is a statement about seed 0, the holdout or any real user. The 20 users are ten seeds of two plants, so intervals are on users and the users are not independent.
- No model change was made. No evaluation seed (12101..12136) and no reserve seed was used. No golden score is an acceptance result; the bars are untouched.

## 1. Step 1: is K = 4 reproduced? (R1)

**RUN:** yes. The selected K on {2, 3, 4} by the production rule equals the pack's K (4) in **20 of 20** users (Wilson 95% 84 to 100%). `bic_by_k` and `loglik_by_k` agree with `fit.json` to at most **4.8e-10 and 5.6e-10 relative** (below the declared 1e-9: "identical"), on this CPU. BIC falls strictly from K = 2 to 3 to 4 in all 20 (pattern P), as opa reported.
**Identity with the public entry point (Part 2 R1, after the repair in section 6):** `fit_hssm` called exactly as the pack's `engine_call` on easy 001, easy 002, hard 001, hard 002 gives K, `bic_by_k` and `loglik_by_k` **bit-identical** to my per-K harness for K = 2, 3, 4 (`f5_pack_identity.json`: 4 of 4 equal; the first run failed at the last digit and is kept in `f5_pack_identity_v1_failed.json`).

## 2. Step 2: widening to K = 6, BIC and held-out prediction by K (R2)

| | selected K on {2,3,4} | selected K on {2..6} | choice moves | BIC(5) < BIC(4) | BIC(6) < BIC(5) |
|---|---|---|---|---|---|
| easy (10) | 4 in 10 | 5 in 3, 6 in 7 | **10 of 10** | 10 | 7 |
| hard (10) | 4 in 10 | 4 in 3, 5 in 7 | 7 of 10 | 7 | 1 |
| all (20) | 4 in 20 | 4 in 3, 5 in 10, 6 in 7 | **17 of 20** | 17 | 8 |

- **RUN:** BIC does not stop at 4. Median BIC change from K = 2: -881 at K = 3, -1049 at K = 4, -1100 at K = 5, -1110 at K = 6. K = 3 (the planted K) is **never** the selected K, on any range. Every restart set converged (no K lost its fit).
- **Is the candidate cap the reason?** By the rule declared in Part 1 ("the cap is the reason for a P user when the selected K on {2..6} is 5 or 6") the answer is **yes for 17 of 20 users**: K = 4 is where the search range ends and BIC is still falling. **That is not the same as K = 4 being wrong because of the cap:** with the cap removed the choice goes to 5 or 6, further from the planted 3. The cap hides how far BIC runs; it does not cause the over-selection. (My first message on these results said the cap was "not the reason"; under the declared definition that wording was wrong, the substance above is the correction.)
- **Held-out one-step prediction (SPLIT: train 120 days, test the last 30; nats per day, higher is better).** It does **not** agree with BIC and does not favour K = 3 either. The BIC choice on {2..6} equals the held-out best K in **5 of 20** users (mean held-out loss of the BIC choice against the best K 3.5 nats/day, median 0.37). Median held-out score by K = 2..6: -13.90, -13.18, -12.56, -12.18, -12.85; held-out is best at K = 5 in 7 users, at K = 4 in 4, at K = 2 in 4 (easy users 003, 006, 007, 010), at K = 6 in 3, at K = 3 in 2. Easy users have wildly varying held-out scores (differences of 20 to 40 nats per day between neighbouring K for some), so held-out prediction is a noisy K rule here and the table by user is in the analysis file. **INFERENCE:** held-out prediction would not rescue the choice; unlike on my own generator (where held-out fell from K = 3 on), on the pack it improves in the median up to K = 5.

## 3. What the fourth state is (R3, R3b; planted labels used, development users only)

- **Easy users (10 of 10):** the fitted K = 4 states match the planted regimes (minimum purity 0.95 to 1.00) except that **exactly one planted regime is cut into two fitted states** (the larger piece takes 52 to 66% of that regime's days). The two pieces **alternate from day to day inside the same planted segments** (up to 4 to 8 runs per segment): they are not two periods of a drift.
- **R3b (exploratory, Part 2c; median of 10 easy users):** the two pieces differ by 6.7 in the engine's own metric (diagonal, fitted variances) but only **2.5 in the covariance-aware metric** (pooled within-regime covariance); 93% of the mean difference lies in the 4 leading within-regime axes (a random direction: 33%), 0.93 cosine with the first axis. Cutting a single Gaussian direction into two halves gives 1.6. **Reading:** the extra state is a cut through a correlated within-regime cloud.
- **Hard users (10 of 10):** fitted states do **not** follow the planted regimes (minimum purity 0.35 to 0.58). Consistent with "not servable by design" (WP10B C2).

## 4. Step 3: the four explanations (readings declared in Part 2b; computed in `f5_pack_analysis.txt`)

| explanation | reading | basis (RUN) |
|---|---|---|
| (a) within-regime drift or weekly cycle | **REFUTED on the pack, by absence** | inside planted runs of at least 12 days: median trend share 0.000 (|t| > 3), weekly-cycle share 0.000 (ANOVA p < 0.01), lag-1 autocorrelation median -0.06 |
| (b1) non-Gaussian marginals | **REFUTED on the pack, by absence** | median skewness share 0.000, excess-kurtosis share 0.000 |
| (b2) 12 redundant features under diagonal emissions (the extension of (b) I added in Part 2b) | **SUPPORTED as a cause of the over-selection, for the easy users; not a recovery for the hard users** | see below |
| (c) minimum dwell / duration structure | Dmax truncation **not refuted for 3 hard users** (planted runs of 46, 47 and 54 days exceed Dmax 45; a fourth has exactly 45); easy users' longest planted run is below Dmax. A minimum-dwell effect is **untested** by refit; R3 shows the extra state is interleaved, not a duration artefact | |
| (d) BIC penalty | **INCONCLUSIVE** | BIC, `bic_cells`, `bic_legacy` and AIC all leave all 20 users above the planted K; the smallest multiplier on the penalty that gives the planted K is 2 for 11 users, 3 for 6 and none (up to 8) for 3. A full-covariance parameter count is UNTESTED as written; the cost side (more under-selection) is not measurable on the pack |

**(b2) in numbers:** the 12 features are strongly redundant (the generator has 4 latent day-level variables): inside planted runs 27% of the 66 feature pairs have |r| > 0.7 and one axis carries 48% of the residual variance (1/12 = 8% if independent). Arms (FULL fits, K = 2..6, the same restart loop; **both arms use the planted regime labels to build the transform, so they are diagnoses, not a K rule**):
- **Arm Q** (rotate to the principal axes of the pooled within-run covariance and scale to unit variance): selected K on {2,3,4} and on {2..6} is **3 in all 10 easy users** (the planted K) and **2 in all 10 hard users**.
- **Arm R** (keep a greedy subset of features with |r| <= 0.5; 4 of the 12): the same result, 3 in 10 easy, 2 in 10 hard.
- Under the declared reading (at most the planted K in at least two thirds of the baseline P users) both arms read **CAUSE** (20 of 20 at most the planted K; exactly the planted K in 10). **Care:** for the hard users that is under-selection (K = 2), not recovery; I do not read it as "fixed". Hard users stay not servable.
- **INFERENCE:** with correlated features and diagonal emissions the model can only cover the within-regime cloud with more states; BIC charges 115 parameters at K = 4 (83 at K = 3) and still prefers it (the median log-likelihood gain from K = 3 to 4 is about 163 nats, difference of the two median changes in the table above). A model that represents the correlation (full or low-rank covariance), or features that are not redundant, should select K = 3 on easy users. This is **not tested** by a model change yet.

## 5. What is and is not established

- **Established (RUN, development users):** the K = 4 of opa's golden fits is reproduced on 20 of 20 development users; BIC keeps falling to K = 5 and 6 (so 4 is the edge of the range, not a minimum); the extra state in easy users is a split of one planted regime along the correlated feature axes; removing the redundancy (with planted labels) gives the planted K in 10 of 10 easy users; trend, weekly cycle and skew are absent.
- **Not established:** that the same holds for seed 0 (pack not received) or for any real user (UNKNOWN); that a label-free version of the transform works (not built); anything about hard users beyond "the arms do not recover K"; whether full or low-rank covariance, rather than feature reduction, is the right repair; the cost side of any penalty change.

## 6. A defect of my harness found by the identity check (Part 2d)

The first identity check failed at the last digit for 3 of 4 users (largest relative difference 3.0e-16; K equal). Cause (RUN): my harness read `bic` and `log_likelihood_` after a forward pass for the state posterior, and `_forward_backward` re-evaluates and overwrites `log_likelihood_` (`backbone/hssm/model.py`); `select_k_by_bic` and so `fit_hssm` read them right after the fit. Product code is not implicated. Repair: read them in production order; the 20 FULL baseline fits were re-run (records kept as `f5_pack_fits_v1_full_N_superseded.jsonl`); the identity check then passes 4 of 4.
Effect on everything else (RUN): old against repaired FULL baseline records, over 20 users and K = 2..6: the largest relative difference of `bic` is 2.2e-15 and of `ll` 2.0e-15; **no other stored field differs** (parameters, states, effective days, held-out nan, all identical; only the timing differs); the selected K differs for **0 of 20** users on {2,3,4} and on {2..6}. SPLIT, arm Q and arm R records were not re-run: over all 160 (record, range) selections the smallest relative gap between the best and the second best BIC is 5.4e-4, six orders of magnitude above the last-digit difference, so no selection can differ. A test (`test_fit_pack_k_reads_bic_and_loglik_before_any_forward_pass`) and a mutant (M56) now cover the order.
Side observation for F6 (one fit, not a result): the pack matrix is Fortran-ordered after `pandas.to_numpy`; a C-ordered copy changed the re-evaluated log-likelihood of one K = 3 fit by one unit in the last place in my harness but not the value `fit_hssm` returns.

## 7. Looked at first, dated changes, discarded work

- Looked at first (Part 2): README, SUMMARY.json, BUILD.json, the file list; for easy seed 001 only the truth keys, the first 3500 characters of `fit.json` (K = 4, BIC 2474.97 / 599.23 / 402.45) and the first three rows of the matrices.
- Dated changes after declaring: Part 2b (before any arm fit; no level moved after the diagnostics D1 had been read), Part 2c (exploratory R3b after reading R1 to R3; no level moved), Part 2d (the harness repair, before the rerun and the analysis).
- **Tests:** MUTATION_PLACEHOLDER

## 8. What the owner must decide

1. **Send `golden_dev_for_soa_36b39ee.zip` (seed 0, six users, README first)** so that step 1 is complete; I will declare a dated part before any fit of it.
2. **The K-rule direction for step 4 (the model is the cause of the over-selection on easy users).** Options, all to be developed opt-in on development seeds 12001..12018 and kept bit-identical for healthy fits: (a) a label-free decorrelating transform before fitting (for example whitening from the pooled within-segment covariance estimated without labels), (b) full or low-rank covariance emissions (a new parameter count and a new penalty), (c) a merge test for two fitted states whose difference lies in the leading correlated axes. My recommendation is to start with (c) as the least invasive and (a) as the cleanest test of the cause, and to report both on the same development users before choosing; the success measure (Part 3) is declared before the evaluation on fresh seeds.
3. Whether to start the A items while F5 is open (the brief's order puts F5 first; F6 second).
