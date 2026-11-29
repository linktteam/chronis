# WP11 F5: K selection at the top of the search range. Results of the own-generator diagnosis

> **Update 2026-11-29:** the 20-user development pack arrived; its results (reproduction, widening, held-out, the four explanations, arms) are in `tests/WP11_F5_PACK_RESULTS.md`. The note below is the own-generator study as written before the pack; its statements about the golden users ("UNKNOWN") are superseded by the pack note for development seeds 1..10 (the seed-0 pack has still not arrived). On the pack, widening the range DOES move the choice (17 of 20 users), unlike on my own generator (0 of 198).

Labels: **RUN**, **READ**, **REPORTED**, **INFERENCE**, **UNKNOWN**. Criteria: `tests/PREDECLARED_CRITERIA_WP11.md` Part 1, 1b, 1c (all dated 2026-11-29, committed before the analysis in this note).
Script: `integration_report/wp11/scripts/f5_k_range.py` (tests `tests/test_wp11_f5.py`, 30 tests; mutation set `mutation_wp11_f5.py`). Raw fits: `wp11_evidence/f5_own_fits.jsonl` (198 fits, 0 failed). Analysis: `wp11_evidence/f5_own_analysis.txt` / `.json`.

## 0. What this is and what it is not

- **RUN:** 198 production restart-loop fits (`fit_with_random_restarts`, 10 inits x 100 iterations, Dmax 45, the repository's own `GaussianHSMM`) on development users **12001..12018** of the repository's identity-stream generator (F = 7, pipeline stand-in with per-window z-scoring), K = 2..6, BIC exactly as production (`n_obs` = days with at least half the features present), plus a 30-day held-out block per user (one-step predictive log density, nats per day).
- **Not done (UNKNOWN):** the **golden pack `golden_dev_for_soa` has not arrived**. Step 1 of the brief (reproduce on seed 0 and development seeds 1..10 with opa's engine settings) is therefore **not run**. Nothing below is a statement about the golden user. The cause for the golden users is **UNKNOWN**.
- No evaluation seeds (12101..12136) and no reserve seeds (12901..12999) were used. No model change was made. No golden score is quoted. The bars are untouched.

## 1. The three questions asked

**Does the choice move when the range is widened from 4 to 6?** No. **RUN:** 0 of 198 selections change (0 of 18 users in each of the 11 cells). **Is a candidate range cap the reason?** No. **RUN:** among the 28 fits with the pattern "BIC strictly falls 2 to 3 to 4 and 4 is selected" (P; 16 at planted K = 3, 12 in the planted-K = 4 and 5 controls), 0 selected K = 5 or 6 when allowed; once K = 4 is selected, K = 5 and 6 have worse BIC for every one of them. Widening the range only costs fits.

**What do BIC and held-out prediction do by K?** (medians over a cell; the per-user tables for all 198 fits are in the analysis file)

| cell (planted K = 3, 120 days) | P users | selected K on {2,3,4} | BIC min share K=2/3/4 | held-out best share K=2/3/4 | BIC choice = held-out best |
|---|---|---|---|---|---|
| A baseline (ar 0.4) | 0 of 18 (0-18%) | 2:7, 3:11 | 39/61/0 % | 28/28/33 % | 4 of 18 |
| G strong persistence (ar 0.8) | **8 of 18 (25-66%)** | 2:2, 3:8, **4:8** | 11/44/44 % | 56/33/6 % | 6 of 18 |
| S skewed noise | **5 of 18 (12-51%)** | 2:2, 3:11, **4:5** | 11/61/28 % | 17/28/33 % | 6 of 18 |
| H heavy tails | 1 of 18 (1-26%) | 2:3, 3:14, 4:1 | 17/78/6 % | 28/33/6 % | 5 of 18 |
| E within-regime drift | 0 of 18 | 2:7, 3:11 | 39/61/0 % | 39/56/6 % | 10 of 18 |
| W weekly cycle | 0 of 18 | 2:8, 3:10 | - | - | 10 of 18 |
| L long dwell (10..70 days) | 0 of 18 | 2:7, 3:11 | - | - | 3 of 18 |
| X short dwell (2..10 days) | 0 of 18 | 2:6, 3:12 | - | - | 11 of 18 |
| A at 240 days | 2 of 18 (3-33%) | 2:2, 3:14, 4:2 | - | - | 7 of 18 |

Controls (planted K = 4 and 5, baseline noise): BIC **under**-selects (planted 4: 12 of 18 under, 0 over; planted 5: 18 of 18 under, 0 over). Pattern P at planted K = 4/5 (6 of 18 each) is just "BIC still falling at K = 4" and is not over-selection there.

Median BIC and held-out change from K = 2 (arm G, the cell with the most P users): BIC -78 at K = 3, -80 at K = 4, -63 at K = 5, -4 at K = 6 (so BIC does keep falling to K = 4 for the typical user, and flattens at 5-6); median held-out change +0.00, -0.25, -0.65, -0.90, -1.28 nats per day for K = 2..6, that is **held-out prediction gets worse from K = 3 on and never agrees with the BIC drop to K = 4** (held-out is best at K = 2 for 56% of arm-G users). In the baseline cell BIC and held-out agree for only 4 of 18 users; across the 11 cells agreement is 3 to 11 of 18. **INFERENCE:** the extra regime is fitting structure that does not carry over to the next 30 days (it is absorbing within-regime serial dependence or skew), not a regime that predicts better. Held-out prediction alone is a poor K rule here (mean loss of the BIC choice vs the held-out best is 0.1 to 4.3 nats per day with a median of 0 to 1.1; held-out choices over-select in 9 to 10 of 18 users in some cells), so it should not simply replace BIC.

## 2. The four declared explanations (readings from `f5_own_analysis.txt`, planted-K = 3 cells only)

| explanation | arms run | reading | basis |
|---|---|---|---|
| (a) within-regime drift or weekly cycle | E, W | **REFUTED at the declared strength** | P is 0 of 18 in the baseline and in both arms; no over-selection arises |
| (b) feature scaling / non-Gaussian emissions | H, S | **SUPPORTED** (via S) | skewed noise gives P in 5 of 18 users; heavy tails alone 1 of 18 (refuted) |
| (c) minimum-dwell / duration structure | L, X | **REFUTED at the declared strength** | P 0 of 18 in both arms |
| (d) the BIC penalty itself | via criteria on arms G and S | **SUPPORTED** (cells G and S) | `bic_cells` (penalty on the number of cells instead of days) leaves 1 of 8 (G) and 1 of 5 (S) P users over-selected; a ×1.5 multiplier removes the over-selection for 8 of 8 G users and ×1.25 for 4 of 5 S users (the fifth needs ×2); cost: 2 extra under-selected users (9 vs 7) in the baseline cell, **exactly at the declared +2 limit** |

An explanation that makes P appear is a *cause that can produce the pattern*, not proof that it is the cause for the golden user. **Mechanism found on development seeds:** strong within-regime persistence (AR 0.8, 8 of 18) and skewed within-regime noise (5 of 18) each make BIC prefer a fourth state, and a modest penalty increase undoes it. **Not found:** drift, weekly cycle, long or short dwell (all 0 of 18) and, at the declared strength, heavy tails (1 of 18). The unchanged baseline does not produce K = 4 for a planted K = 3 user (0 of 18 at 120 days, 2 of 18 at 240 days).

The reading of (d) as "BIC penalty" needs care: it says that a heavier penalty repairs the over-selection in those two cells, not that the existing penalty is wrong in general. The same heavier penalty also under-selects more users in the baseline cell (the +2 users at the limit), and BIC already under-selects at planted K = 4 and 5 (12 and 18 of 18 under-selected). **INFERENCE:** a heavier penalty trades one error for the other and is not a clear improvement; a better target is to detect the situation rather than to move the penalty.

## 3. The existing unsure-K signal against the P users (RUN, offline from stored fits)

The repository's `regimes_overlap` tag (`K_ADEQUACY_MIN_SEPARATION = 1.5` pooled sd at the selected K) would fire for 5 of 8 P users in arm G, 5 of 5 in arm S, 1 of 1 in H, 2 of 2 in the 240-day cell. It also fires for other users: 4 of 10 non-P users in G, 6 of 13 in S, 5 of 17 in H, 8 of 16 in the 240-day cell. So the signal already catches most P users **as a flag, not as a corrected K**, and it is not specific.

## 4. What is not known

- **UNKNOWN:** the cause for the golden users. The pack is needed for: the 12-feature set (explanation (b) was tested only with F = 7 features and independent per-feature noise), the full-covariance penalty (explanation (d) was tested only as `bic_cells` and `bic_legacy` offline on diagonal-covariance fits), opa's engine settings, the golden plant's persistence and skew, and whether K = 4 appears at all with seed 0 and development seeds 1..10 (the six golden fits are one planted path seen six ways: one independent case).
- **UNKNOWN:** whether the golden plant has serial correlation or skew of the strength used in arms G and S (ar 0.8 and skew 0.6 are mechanism probes, not claims about the plant).
- Not run: the model-improvement step (4) and the success-measure evaluation (5). Part 3 (success measure) is not yet declared; evaluation seeds 12101..12136 are unused.

## 5. Looked at first, dated changes, discarded work

- **Discarded:** a first run started on WP10B seeds 11261..11278 before the WP11 brief arrived; killed after 3 fits, the file moved unread to a scratch folder; the design was redone under WP11 seeds (disclosed in Part 1).
- **Dated changes after declaring:** Part 1b (after an interim read of cells A, E, H, L, S, W and part of X, before the final analysis): readings apply to planted K = 3 cells; K = 4 and 5 are controls. Part 1c (before the final analysis): aggregation rule per explanation and the computed penalty verdict. No level and no reading threshold moved.
- **Tests:** 30 tests pass on Python 3.12.3 with the repo pins. **Mutation:** the study script and its reading rules have 58 mutants (F01..F58). Run 1 of the 14 reading-rule mutants (F45..F58) caught 11 and **three survived**, `wp11_evidence/mutation_wp11_f5_v2_run1_55of58.txt`: F47 (REFUTED allowed 3 P users: no test had 3 P users in both the arm and arm A), F52 (REFUTED limit 8 instead of 4: no test had a median multiplier between 4 and 8), F56 (control cells entered the penalty readings: the control fixture shared its key with a real cell). Each was a missing test, not an equivalent mutant; the tests were added (`P_SIX`, a 3-against-3 arm case, a control cell with its own key) and **run 2 caught 58 of 58 with the unmutated control passing in the same run**, `wp11_evidence/mutation_wp11_f5_v2.txt`. Earlier set for F01..F44: `wp11_evidence/mutation_wp11_f5.txt` (44 of 44).

## 6. What the owner must decide

1. Send `golden_dev_for_soa` (README first) so that step 1 can be run. Until then F5 stays interim and the cause for the golden users stays UNKNOWN.
2. Whether to build an opt-in K rule on development seeds before the pack arrives. **Recommendation:** wait; the own-generator study shows two mechanisms, and which one the plant uses decides which K rule is worth building (penalty change, merge test for near-duplicate regimes, or an unsure-K tag).
