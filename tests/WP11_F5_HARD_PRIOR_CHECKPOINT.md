# WP11 F5 checkpoint: (a) hard-tier model quality and (b) the population prior (STOP before declaring Part 3)

Labels: **RUN**, **READ**, **REPORTED**, **INFERENCE**, **UNKNOWN**. Criteria `tests/PREDECLARED_CRITERIA_WP11.md` Part 3d (with a dated amendment before any fit) and Part 3e (declared before any prior fit). Python 3.12.3, repo pins. Development data only; **evaluation users 12101..12136 and reserve 12901..12999 untouched**; no golden number is an acceptance result; bars frozen (easy 0.95, hard 0.788; aspiration 0.95 and hard stretch 0.90 reported separately, never a pass or fail). Metric: macro-F1 and transitions computed as opa's `eval/metrics.py` (identical on every pack record; the file itself is kept out of the repository). No product code changed since export 5 (code head `aebcf71`): (a) and (b) are study code.

## 1. (a) Hard-tier model quality (owner ruling 3; time-boxed, 3 declared candidates, stop rule)

Candidates on the DW1 input with the B1 fixed dwell and BIC (K = 2..6), each judged against B1 on my own generator (development users 12001..12018, planted K = 2, 3, 4 with AR 0.4 and independent noise, 108 users; `wp11_evidence/f5_hq_{tf,rs,pi}.txt`):

| candidate | hard macro-F1 at selected K, mean paired difference vs B1 (95% bootstrap) | medium / easy (B1 -> candidate) | K correct per cell (B1 -> candidate) | qualifies |
|---|---|---|---|---|
| **C1 TF, tied full covariance** (shrunk toward a fixed diagonal target, nu = F + 2) | **+0.045 (+0.015 to +0.081)**, better 13, worse 4 | 0.811 -> 0.811 / 0.968 -> 0.978 | 2A 16->18, 2B 17->18, 3A 10->13, 3B 9->9, 4A 5->6, 4B 5->5 | **yes** |
| C2 RS, regime-specific full covariances | -0.075 (-0.129 to -0.029) | 0.811 -> 0.673 / 0.968 -> 0.663 | K = 2 everywhere (3- and 4-regime cells 0 correct) | no |
| C3 PI, persistence-aware extra restart | +0.000 (identical fits) | unchanged | unchanged | no |

**Readings.** C2's honest parameter count (one full covariance per regime) makes BIC never pay for a third regime. C3 changes nothing: with the dwell fixed, the production random restarts already reach the best optimum, so **the remaining hard gap is a model limit, not a search problem** (diagnosis D2, planted labels, `f5_d2.txt`: under B1 at K = 3, EM started from the planted solution ends at a higher log-likelihood than the restarts for only 4 of 12 hard users of my generator and lower for 8, MODEL PREFERS SWITCHING by the D1 reading; median macro-F1 0.933 for the restarts against 0.937 from the planted start). By the stop rule C1 is the only qualifier and got the single pack check (`f5_hq_pack_tf.txt`):

| pack, 20 development users | B1 | **C1 (TF)** |
|---|---|---|
| easy: K = 3 selected | 10 of 10 | 10 of 10 (Wilson 0.72 to 1.00) |
| easy: macro-F1 at the selected K | 1.000 | 1.000 |
| hard: K selected | 2 for all 10 | 2 for all 10 (K = 3: Wilson 0.00 to 0.28) |
| hard: macro-F1 at the selected K, mean | 0.502 | 0.524 (0.497 to 0.546) |
| hard: macro-F1 at K = 3, mean / median | 0.707 / 0.765 | **0.768 / 0.825** (0.662 to 0.861) |
| hard: transitions precision / recall / false per 100 days | 0.44 / 0.60 / 2.8 | 0.55 / 0.68 / 2.4 |

**The label-free fit still does not reach the hard bar of 0.788**: with the BIC K the hard tier stays at about 0.52; even at the planted K the mean is 0.768 (the median, 0.825, is above the bar). I do not claim the bar. INFERENCE: what is left on hard is the K choice (BIC prefers 2 regimes there under every model tried) and, at K = 3, a model limit; neither is a search problem.

## 2. (b) The population prior (owner ruling 4)

Label-free, leave-one-user-out: the noise covariance, the persistence time scale and the regime means are pooled from the other users' own B1 fits (fixed pseudo-counts 30 pairs and 5 days). Settings: SHARED (users share regime shapes), HETERO (shapes differ), PACK (the 20 development users, who share the golden plant). Prefixes 14, 21, 30, 60, 150 days. Full table: `wp11_evidence/f5_pop_report.txt`.

PACK_TABLE_PLACEHOLDER

**Keep rule (Part 3e): the prior is DROPPED.** It does not help the early days significantly in SHARED (best: +0.028 at 21 days, 95% -0.028 to +0.104) and it hurts the heterogeneous population's easy users at 14 days (-0.087) and 21 days (-0.032); at 150 days it changes nothing in any setting. PACK_DEPENDENCE_PLACEHOLDER **Real-user benefit: UNKNOWN until real data exist.** Part 3 will therefore run without the prior.

## 3. Per-day information measure (owner ruling 5)

The smallest KL divergence (nats per day) between two states of the K = 3 fit matched to planted regimes, as the fitted model sees them, and the implied detection delay log(20) / KL (days). Medians per prefix are in `f5_pop_report.txt` for N, B1 and B1P in every setting. INFO_PLACEHOLDER
**Caveat (INFERENCE):** on short windows the fitted states are over-separated (they fit the few days they have), so the measure is large at 14 to 21 days and falls with more data; it describes the fitted model, not the truth, and is comparable between methods at the same prefix, not across prefixes as an information gain.

## 4. Persistence estimate at 14 and 21 days (for Part 3)

PERSIST_PLACEHOLDER

## 5. Tests and mutation

MUTATION_PLACEHOLDER

## 6. Owner decisions

1. Adopt **C1 (TF)** as the model for Part 3 (`baseline+dw1+b1+tf`), opt-in? It would then move into `fit_hssm` with its identity string, with the 12 + 12 batteries, before Part 3 is declared.
2. Part 3 runs without the population prior (dropped by the keep rule).
3. The hard tier: with every label-free model tried, BIC chooses K = 2 on the golden hard users; the bar is not reached at the selected K and, by the mean, not at the planted K either. Accept and report, or a further, separately declared step (WP11b or WP8b)?
