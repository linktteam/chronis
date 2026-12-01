# WP11 F5 checkpoint: the H2 step (segment-aware explicit duration, two layers) — STOP before productising and before Part 3

Labels: **RUN**, **READ**, **REPORTED**, **INFERENCE**, **UNKNOWN**. Governing message: the reviewer's message of 1 Dec 2026 (export 6 accepted; C1 is the base and is not productised; the prior is dropped; ONE declared, time-boxed H2 step; stop and export after H2). Criteria `tests/PREDECLARED_CRITERIA_WP11.md` **Part 3f**, declared in `28ee276` before any H2 code or fit. Python 3.12.3, repo pins. Development data only; **evaluation users 12101..12136 and reserve 12901..12999 untouched**; no golden number is an acceptance result; bars frozen (easy 0.95, hard 0.788; aspiration 0.95 and hard stretch 0.90 reported separately, never a pass or fail). Pack metric: macro-F1 and transitions computed as opa's `eval/metrics.py` (the file itself is kept out of the repository). **No product code changed** since export 5 (code head `aebcf71`): H2 is study code; the only non-study change is the generator's additive `labels=` option (section 5).

## 1. Decision (RUN)

**Neither H2 nor H2s passes Part 3f; both fail all four parts. By the declared stop rule: "no improvement", C1 (`baseline+dw1+b1+tf`) stays the base, and the hard tier is closed as risk H1.** The pack was checked once with H2 for the record (section 3); nothing is adopted.

## 2. Validation on my own generator (RUN; 396 of 396 fits ok; `wp11_evidence/f5_h2_own_report.txt`, `f5_h2_own_eval.json`)

Users 12001..12018 per cell (hard 12001-6, medium 12007-12, easy 12013-18), 150 days, first 120 fitted, last 30 held out. Cells: (i) K = 3 cyclic, (ii2/ii3/ii4) K = 2/3/4, (iii) heterogeneous loadings and noise, (iv) (ii) at K = 3 plus one 3-6-day stretch per 30 days inside phases of at least 20 days.

**K-rule (Part 3f: at most 3 candidates, chosen on my generators).** Eligible = loses at most 1 correct K in any cell against C1-BIC. No candidate is eligible for either variant:

| variant | K1 BIC: total correct K / worst cell loss | K2 ICL | K3 held-out density | winner |
|---|---|---|---|---|
| H2 | 71 / 7 | 70 / 7 | 31 / 15 | none (reported with K1) |
| H2s | 68 / 7 | 63 / 8 | 39 / 12 | none (reported with K1) |
| C1 BIC (reference) | 92 | | | |

**Success rule, H2 with K1 (H2s in brackets):**
1. Hard users, all six cells: K correct **17 [15] vs C1 30**; phase-layer macro-F1 minus C1 **-0.083 (95% -0.123 to -0.046) [-0.101 (-0.143 to -0.061)]**, n 36 -> FAIL (needed >= +0.02 with lower bound > 0).
2. Non-inferiority of K correct: ii2 17 vs 18, **ii3 10 vs 17, ii4 2 vs 6**, iii 18 vs 18 [ii2 17, ii3 11, ii4 1, iii 17] -> FAIL.
3. Easy stratum: F1 drops of 0.006 (i), 0.016 (ii3), **0.033 (iv)**; K correct within 1 [H2s: ii4 F1 0.697 vs 0.777 and K 1 vs 3; iv 0.949 vs 0.996] -> FAIL.
4. Cell iv (18 inserted stretches in the fitted days): **false-phase 13 of 18 = 0.72 (Wilson 0.49 to 0.88; max 0.20)**; daily detection 16 of 18 = 0.89 (Wilson 0.67 to 0.97; min 0.50) -> FAIL on the false-phase part. C1 (posterior argmax, no daily layer) makes a phase of 17 of 18 stretches.

The other K rules (K2, K3) fail all four parts too (reported for the record in the report file).

**Readings (INFERENCE).**
- The duration model costs K accuracy: with the hard d_min = 7 and shrunk duration laws, BIC (and ICL) under H2 prefer fewer regimes where regimes are close (ii3 hard 1 of 5 correct vs C1 6 of 6; ii4 0 of 2 vs 2 of 3). The phase constraint removes the short excursions that let C1 separate close regimes, and the likelihood gain of a third state no longer pays its parameters.
- The daily layer does what it was built for (it shows 16 of 18 short stretches), but the phase layer turns 13 of 18 into a phase anyway: a strongly separated 3-6-day excursion is worth more likelihood than the cost of a 7-day phase, so the decoder stretches it to 7 days. The false-phase measure was checked against its declared definition (Part 3f (iv)) before acting on it.
- Fitted phase lengths at the planted K (median over users of the sorted mean lengths of the fitted laws on 7..90 days): i [15.4, 12.8, 7.6], ii2 [15.0, 11.9], ii3 [15.8, 13.9, 11.6], ii4 [14.3, 13.2, 12.0, 8.8], iii [15.3, 14.3, 11.7], iv [13.7, 12.7, 10.3]. Planted means are drawn on 7..45 days. In cell i the learned transitions put a median 1.00 of the mass on the planted cycle successor (n 18).

## 3. Pack check, for the record (RUN; 20 development users; `wp11_evidence/f5_h2_pack_report.txt`)

H2 with K1 (BIC; no candidate was eligible, K1 has the most correct K), FULL fits (200 iterations, all 150 days), against C1 FULL with BIC from the earlier records. **Diagnosis only.** Phase layer scored with opa's code; daily layer = filtered states under the phase layer's mapping.

| pack, 20 development users | C1 (BIC) | **H2 (K1)**: phase layer | H2: daily layer |
|---|---|---|---|
| easy: K = 3 selected | 10 of 10 | 10 of 10 (Wilson 0.72 to 1.00) | |
| easy: macro-F1, transitions P / R / false per 100 d | 1.000, 1.00 / 1.00 / 0.0 | 1.000, 1.00 / 1.00 / 0.0 | per-day accuracy 1.000, macro-F1 1.000 |
| easy: detection delay median, share of changes never shown | 0.0 d, 0.00 of 79 | 0.0 d, 0.00 of 79 | 0.0 d, 0.00 |
| hard: K selected | 2 for all 10 | 2 for all 10 (K = 3: Wilson 0.00 to 0.28) | |
| hard: macro-F1 at the selected K, mean (95%) | 0.524 (0.497 to 0.546) | 0.533 (0.501 to 0.562) | per-day accuracy 0.736, macro-F1 0.529 |
| hard: transitions P / R / false per 100 d, selected K | 0.55 / 0.68 / 2.4 | 0.70 / 0.60 / 1.0 | |
| hard: macro-F1 at K = 3, mean / median | **0.768 / 0.825** | 0.704 (0.590 to 0.814) / 0.679 | per-day accuracy 0.739, macro-F1 0.694 |
| hard: transitions P / R / false per 100 d, K = 3 | 0.49 / 0.80 / 3.1 | 0.55 / 0.80 / 2.8 | |
| hard: delay median, never shown (selected K / K = 3) | 0.0 d, 0.31 / 0.0 d, 0.07 of 54 | 0.0 d, 0.31 / 0.0 d, 0.07 of 54 | 0.0 d, 0.30 / 0.0 d, 0.07 |

**Readings.**
- At the selected K, H2's phase layer has fewer false transitions on hard (1.0 against 2.4 per 100 days; precision 0.70 against 0.55), at a lower recall (0.60 against 0.68). Macro-F1 is unchanged within noise (0.533 against 0.524).
- At the planted K = 3, H2 is **worse** than C1 (0.704 against 0.768 mean).
- BIC still chooses K = 2 for every hard user, under H2 as under every model before it.
- The bar of 0.788 is not reached, and I do not claim it.

**Information on the pack.**
- (a) Planted-label means with the pooled within-regime covariance (z units): easy smallest KL 40.8 nats per day (delay 0.07 d); **hard 0.95 nats per day, delay 3.15 d (worst user 6.15 d)**. INFERENCE: the hard tier's closest regime pair needs about 3 days of evidence for a 20:1 likelihood ratio, about half the 7-day minimum phase. The hard regimes are close in the data, not only in the models.
- (b) SPLIT (rows 1..120 fitted, 121..150 held out), at K = 3, H2 minus C1: -1.40 (95% -3.16 to -0.04), n 20. H2 minus B1: -0.58 (-2.65 to +1.13). The hard tier by itself is level: C1 -3.00, H2 -3.02.

## 4. Information measures (RUN)

**(a) KL between planted regimes, true parameters, method-free** (smallest pair, nats per day; implied delay log(20)/KL in days; medians hard / medium / easy): i, ii3, iv 1.94 (1.54 d) / 4.12 (0.78 d) / 26.2 (0.11 d); ii2 17.0 (0.18 d) / 25.6 / 108.5; ii4 **0.87 (3.45 d)** / 1.81 (1.73 d) / 8.95 (0.34 d); iii 11.0 (0.27 d) / 10.4 / 87.2. The pack figure is in section 3.

**(b) Held-out one-step predictive log density per day** (days 121..150, z units, so DW1 models carry + log|det W|; mean hard / medium / easy, at the planted K):

| | N | B1 | C1 | H2 | H2s |
|---|---|---|---|---|---|
| ii3 | -9.45 / -8.31 / -13.01 | -8.95 / -8.21 / -8.10 | **-8.67 / -8.20 / -7.67** | -9.19 / -8.53 / -8.92 | -8.79 / -8.26 / -7.72 |
| iii | -8.19 / -8.23 / -11.98 | -7.57 / -7.28 / -6.88 | -7.50 / -7.29 / -6.71 | -7.69 / -7.73 / -9.15 | **-7.45 / -7.25 / -6.46** |

H2 minus C1 at the planted K: ii3 **-0.70 (95% -1.15 to -0.32)**, iii **-1.03 (-1.76 to -0.38)**; H2 minus B1: ii3 -0.46 (-0.79 to -0.14), iii -0.95 (-1.65 to -0.35); H2 minus N: ii3 +1.38 (-0.04 to +3.16), iii +1.28 (-0.21 to +3.29). INFERENCE: the hard duration floor costs predictive density on held-out days, consistent with the K and F1 results. H2s, with the Dirichlet-sparse transitions, is close to C1 (better on iii, worse on ii3), but its phase-layer K and F1 still fail.

## 5. Tests, mutation, generator (RUN)

- **Tests:** `test_wp11_f5_h2.py` (13) and `test_wp11_f5_h2_study.py` (20): **33 passed** on this head.
- **Mutation** (`mutation_wp11_f5_h2.py`, **43 mutants**: H01-H18 model, S01-S08 study, E01-E13 evaluation, P01-P04 pack; caught only by the named test's own assertion; the control passed in each run): run 1 **39 of 43** (`mutation_wp11_f5_h2_run1_39of43.txt`). The survivors H08 (duration prior dropped from the M-step), H10 (penalty not monitored), H12 (daily layer smoothed, not causal) and E10 (many-to-one mapping) got new or strengthened tests. Run 2 of the survivors: **4 of 4** (`mutation_wp11_f5_h2_run2_survivors.txt`). (An earlier commit message said 45 mutants; the set has 43.)
- **Generator `labels=` option:** the default output is bit-identical to the base version `cdb5dff` on 63 streams (seeds 12001..12018 and 1..3, K = 2, 3, 4; whole `IdentityStream` compared). The control works: two different seeds compare as different.
- **Eval fix:** the eval JSON writer stringifies tuple keys. The report text is unchanged.

## 6. Caveats

- **Cell iv sample is thin:** 18 stretches inside the fitted days over 18 users, so the rates carry Wilson intervals. The false-phase failure holds at the upper end of its interval (0.49 > 0.20).
- **Daily layer:** causal (filtered posterior: each day uses only days up to it), but its parameters were fitted on the whole 120-day window. It is not a production online detector.
- **Pack SPLIT:** one H2 K = 2 fit (easy/seed001) had no converged restart. It is skipped, as production does.
- The own-generator run reached the 2-hour background limit at 366 of 396 jobs. It was resumed: 30 more jobs, 396 of 396 ok, no job was run twice.

## 7. Owner decisions

1. Confirm the stop-rule outcome: no improvement, C1 stays the base, hard tier closed as risk H1.
2. Next steps, as the reviewer set them: productise C1 (`baseline+dw1+b1+tf` into `fit_hssm` with the 12 + 12 batteries), then Part 3, then WP11b. Not started.
