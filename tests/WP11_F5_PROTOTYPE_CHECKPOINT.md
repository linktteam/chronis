# WP11 F5 prototype checkpoint: label-free decorrelation (DW1) and dwell from persistence (B1), development data only (STOP before any evaluation seed)

Labels: **RUN**, **READ**, **REPORTED**, **INFERENCE**, **UNKNOWN**. Criteria: `tests/PREDECLARED_CRITERIA_WP11.md` Part 3a (declared before any prototype fit) and Part 3b (B1, declared after reading the DW1 pack result and the dwell diagnosis, before any B1 fit). Python 3.12.3, repo pins. **No product code changed** (`git diff cdb5dff..HEAD -- backbone scripts docs` is empty): both prototypes are opt-in study code, so the default path and every healthy baseline fit are untouched; the 12 + 12 batteries are needed only when a prototype moves into product code.
**Evaluation users 12101..12136 and reserve 12901..12999: untouched.** Nothing here is an acceptance result; the bars are frozen (easy 0.95, hard 0.788; aspiration 0.95 and hard stretch 0.90, reported separately, never a pass or fail).

## 0. What was built (label-free; planted labels are used only in the diagnosis D1)

- **DW1** (`f5_dw.py`, identity `baseline+dw1`): decorrelate the input with the robust (MinCovDet) and shrunk (OAS) covariance of day-to-day differences; a difference inside a regime removes the regime mean, so no label is needed; estimated on the fitting rows only. K rule: BIC over K = 2..6 on the decorrelated input, production restarts and rules unchanged.
- **B1** (`f5_b1.py`, identity `baseline+dw1+b1`): on the DW1 input, the dwell law is fixed before EM from a label-free time scale (autocorrelation of the leading decorrelated axis, lags 1..10), lognormal with log-sd 0.5; EM estimates emissions and transitions; BIC counts 2K fewer parameters. Constants fixed in Part 3b before the first fit; no second parameter set was tried.
- **Metric:** opa's definitions as the owner described them (Hungarian one-to-one macro-F1; a transition counts when the new label holds at least 3 observed days; one-to-one matching within 3 days). `src/chronis/eval/metrics.py` is not available to me: this is **my implementation of the description**. Re-reported for the earlier methods in `wp11_evidence/f5_forced_k_report_v2.txt`; at K = 4 my transition precision is easy 0.72, hard 0.25, false transitions 1.7 and 3.8 per 100 observed days (opa REPORTED 0.23 to 0.56 and 3.4 to 5.4).

## 1. The pack: 20 development users (P1; `wp11_evidence/f5_p3a_pack.txt`)

| | baseline | DW1 | B1 |
|---|---|---|---|
| easy: selected K on 2..6 | 5: 3, 6: 7 | 3: 6, 4: 4 | **3: 10** |
| easy: macro-F1 at the selected K, median / mean | 0.768 / 0.784 (0.914 on 2..4) | 1.000 / 0.971 | **1.000 / 1.000** |
| easy: transitions precision / recall / false per 100 d | 0.52 / 0.75 / 2.8 | 1.00 / 1.00 / 0.0 | 1.00 / 1.00 / 0.0 |
| hard: selected K on 2..6 | 4: 3, 5: 7 | 2: 10 | 2: 10 |
| hard: macro-F1 at the selected K, median / mean | 0.454 / 0.462 | 0.483 / 0.471 | 0.506 / 0.502 |
| hard: macro-F1 at K = 3, median / mean | 0.511 / 0.490 | 0.567 / 0.573 | **0.765 / 0.707** (0.48 to 0.89) |
| hard: fitted dwell at K = 3 (planted mean run 23 d) | 1.5 d | 2.4 d | 13.8 d |

- **Easy: fixed.** B1 selects the planted K = 3 in 10 of 10 development users with macro-F1 1.000 and perfect transitions (DW1 alone: 6 of 10).
- **Hard: model quality much better, K choice now the bottleneck.** At K = 3, B1 lifts macro-F1 from 0.511 to 0.765 (median) without labels, but BIC selects K = 2 for all 10 hard users, so the served score stays at about 0.5. **By the evidence so far a label-free fit does not reach the hard bar 0.788** (even at the planted K the mean is 0.707; median 0.765). I do not claim it.
- **Not tried, on purpose:** another K rule or another B1 constant on the pack. That would tune to the golden plant; it is the owner's decision (section 4).

## 2. Dwell diagnosis D1 (planted labels used: diagnosis only; `wp11_evidence/f5_dwell.txt`)

On hard, EM started from the planted solution converges to a **lower** log-likelihood than the production restarts for 9 of 10 users on both inputs: **MODEL PREFERS SWITCHING** (not an optimisation failure; more restarts would not help). On the DW1 input that planted-start optimum keeps dwell 19.6 days and scores macro-F1 0.886, against 2.4 days and 0.567 for the switching optimum. **INFERENCE:** with a free dwell law, maximum likelihood prefers a fast-switching partition of the overlapping hard clouds; constraining the dwell (B1) is what recovers most of the gap. Easy: both starts reach the same solution.

## 3. My own WP10A-style generator: development users 12001..12018 (P2/P3; `wp11_evidence/f5_p3a_own.txt`, `f5_p3a_own_f1.txt`)

Selected K on 2..6 equal to the planted K, of 18 users (declared rule: a prototype does not hurt if it is correct for at least the baseline count minus 1):

| planted K | noise | baseline | DW1 | B1 |
|---|---|---|---|---|
| 2 | AR 0.4 | 16 | 16 | 16 |
| 2 | independent | 16 | 16 | 17 |
| 3 | AR 0.4 | 11 | 10 | 10 |
| 3 | independent | 9 | 9 | 9 |
| 3 | strong persistence (AR 0.8) | 8 | 10 | not run |
| 3 | skewed | 11 | 12 | not run |
| 4 | AR 0.4 | 6 | 5 | 5 |
| 4 | independent | 6 | 6 | 5 |

**Neither prototype hurts in any cell** (both satisfy the declared rule everywhere; no "always K = 3": K = 2 and K = 4 are selected where planted as often as before). Macro-F1 at the selected K is unchanged within about 0.02 in every cell (exploratory). The baseline itself under-selects at planted K = 4 on this generator (6 of 18); the prototypes neither cause nor cure that. **INFERENCE:** the prototypes help where the golden plant's problems are (redundant features, short-dwell collapse) and are neutral on a generator that has neither, which is the "helps only the golden plant?" question answered as far as development data can: they do not hurt elsewhere, and their gain is specific to correlated features and persistent regimes.

## 4. What the owner and the reviewer decide (I stop here)

1. **Accept B1 (DW1 input, dwell fixed from persistence) as the candidate for Part 3?** If yes, I declare the Part 3 success measure with intervals before touching 12101..12136. My proposal: easy-tier-like users (own generator easy stratum and a redundancy-matched variant): selected K = planted K at least 15 of 18 with the Wilson interval; no cell of my own generator loses more than 1 correct selection; healthy baseline fits bit-identical (12 + 12 batteries) once the opt-in moves into `fit_hssm` under a new identity string.
2. **The hard K rule.** With B1, model quality at K = 3 on hard is 0.765 median, but BIC picks 2. Options: (a) accept and report (the hard tier stays below the bar, label-free); (b) a K rule that is not BIC (for example held-out predictive likelihood with the dwell fixed, or a minimum-separation merge test), developed on my own generators first, then checked once on the pack. I do not try (b) on the pack without your go-ahead.
3. **Productising:** DW1 and B1 are study code today. Moving them into `fit_hssm` (opt-in flag, new identity strings `baseline+dw1` and `baseline+dw1+b1`, startup refusal on an unknown flag) is a product change and gets the bit-identity batteries.
4. **From opa:** `src/chronis/eval/metrics.py`, so my transition numbers can be checked against the judge's exact code.

## 5. Tests, mutation, dated changes

- **Tests (RUN, 3.12, pins):** the four F5 test files, 123 tests: 122 passed and 1 failed in the first run (a stale constant assertion `P.ARMS == ("N", "Q", "R")` after DW and B1 were added; updated, the test passes). Prototype tests `tests/test_wp11_f5_dw.py`.
- **Mutation (caught only by the named test's own assertion; control passing in the same run):** prototype set (`mutation_wp11_f5_proto.py`, 35 mutants over DW1, B1, the opa transition definition, the dwell helpers, the P2 reading and the cell parsing): run 1 29 of 35 (5 survivors and 1 crash, all missing tests: positive-slope time scale, K in the dwell formula, the pairs mask of the autocorrelation, a return to the confirmed label, the matching tolerance, the cell suffix), tests added, **run 2 35 of 35 in one run**. Forced-K set rerun after the scorer gained the opa functions: **32 of 32**.
- **Dated changes after declaring:** Part 3b (after reading P1 and D1). A bug fixed during the run: in the own-generator B1 path the dwell variable shadowed the scorer module (`D`), so the first B1 job failed; the failed record was removed and the cells rerun; no result was affected. The P2 reading compares cells on their common users (a running cell had been compared on 4 users once; that interim line was not used).
- **Disclosure:** commit `a3c5472` carries an extra `Claude-Session:` trailer line added by the harness, against the brief's "Co-Authored-By only"; history is not rewritten; later commits carry only `Co-Authored-By`.
