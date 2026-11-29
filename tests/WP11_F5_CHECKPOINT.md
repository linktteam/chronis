# WP11 F5 checkpoint: forced K = 3, naive baselines, truth-access reference, diagnosis (STOP here for the owner and the reviewer)

Labels: **RUN**, **READ**, **REPORTED**, **INFERENCE**, **UNKNOWN**. Criteria `tests/PREDECLARED_CRITERIA_WP11.md` Part 2e (declared before any number, with one dated amendment before any number) and Part 2f (exploratory, written after reading 2e). Python 3.12.3, repo pins, code head `36b39ee` (no product code changed in WP11).
Scripts `integration_report/wp11/scripts/f5_forced_k.py` (tests `tests/test_wp11_f5_forced.py`, 38 tests; mutation `mutation_wp11_f5_forced.py`, **32 of 32 caught in one run**, control passing), `f5_temporal_explore.py` (exploratory). The three F5 test files (forced 38, pack 32, own generator 30): **100 passed** (RUN, 4 min 29 s). Evidence `wp11_evidence/f5_forced_k_report.txt`, `f5_forced_k.json` (per user, per method), `f5_temporal_explore.txt`. Earlier F5 steps: `tests/WP11_F5_PACK_RESULTS.md`.
**Scope:** the 20 development users of `golden_dev_seeds_1_10_for_soa` (10 easy, 10 hard). Seed 0 not included (pack not received; optional per the owner). No new HSSM fit (the K = 3 and K = 4 fits are the stored production restart-loop fits). **No number here is an acceptance result; nothing was tuned; the bars are untouched.**

## 1. Is my metric the judge's? (R-O)

The judge's definitions are not available to me. Mine (declared beforehand): macro-F1 over the 3 planted regimes on present days, with fitted states mapped to regimes one-to-one (STRICT) or many-to-one (LENIENT). **RUN:** my STRICT macro-F1 of the production fits (K = 4) is **easy 0.914, hard 0.477**, the same three digits as opa's REPORTED figures (on 26 users, which include seed 0); LENIENT gives easy 1.000. **INFERENCE:** the judge maps one-to-one. My transition statistics do **not** match opa's (mine at K = 4: precision 0.39 easy, 0.17 hard; false transitions 14.6 and 53.8 per 100 days with +-2 days; opa REPORTED 0.23 to 0.56 and 3.4 to 5.4), so the judge's transition definition differs from mine: **UNKNOWN**, please send it.

## 2. The table (STRICT macro-F1, median over 10 users; mean in brackets)

| method | easy | hard | note |
|---|---|---|---|
| H4: HSSM, production K (= 4) | 0.916 (0.914) | 0.463 (0.477) | what is served today |
| **H3: HSSM forced to K = 3** | **1.000 (1.000)** | **0.511 (0.490)** | same fits, K fixed |
| KM3 / GD3 / GF3: k-means, diagonal GMM, full GMM, K = 3 | 1.000 / 1.000 / 1.000 | 0.526 / 0.496 / 0.496 | no time model |
| KM4 / GD4 / GF4, K = 4 | 0.912 / 0.917 / 0.931 | 0.512 / 0.446 / 0.482 | no time model |
| H3Q / H3R: HSSM K = 3 after decorrelation / 4 independent features (**planted labels used for the transform**) | 1.000 / 1.000 | 0.600 (0.657) / 0.670 (0.684) | diagnosis, not a method |
| QDA / LDA with the planted labels, 5-fold cross-validated (**truth access**, day by day) | 1.000 / 1.000 | 0.494 / 0.591 | information on a single day |
| Part 2f, exploratory: truth-access LDA smoothed with the planted mean run length (**truth used twice**) | 1.000 | 0.711 (0.687; 0.51 to 0.89) | what time structure adds |

Frozen bars for context only: easy 0.95, hard 0.788 (aspiration 0.95; hard stretch 0.90, reported separately, never a pass or fail).

## 3. Readings (declared in Part 2e)

| reading | easy | hard |
|---|---|---|
| R-K: does the K choice cost F1? (H3 minus H4, STRICT) | **K CHOICE COSTS F1**: +0.086 (95% bootstrap +0.078 to +0.094), better in 10 of 10 | **NO MEASURABLE COST**: +0.013 (-0.043 to +0.057), better 7, worse 3 |
| R-M: HSSM against naive at K = 3 | NO ADVANTAGE (1.000 vs 1.000) | NO ADVANTAGE (0.511 vs k-means 0.526) |
| R-M at K = 4 | NO ADVANTAGE (0.916 vs full GMM 0.931) | **BEHIND NAIVE** (0.463 vs k-means 0.512) |
| R-C: distance to the day-level truth-access ceiling | AT THE CEILING (1.000) | PARTIAL GAP (LDA 0.591 vs 0.511, gap 0.080) |
| R-D: does removing redundancy (with labels) explain the gap? | NO (already 1.000) | **REDUNDANCY EXPLAINS THE GAP**: +0.167 (+0.082 to +0.262), better in 9 of 10 |

## 4. Diagnosis

- **Easy: the whole loss is the K choice.** At K = 3 the HSSM is perfect on all 10 users (and so is every naive method: the easy plant is separable day by day). The 0.914 comes only from BIC choosing K = 4, which splits one regime into two interleaved states (`WP11_F5_PACK_RESULTS.md`: caused by 12 redundant features under diagonal emissions). **INFERENCE:** a K rule that picks 3 here would move easy from 0.914 to about 1.0 on these users; it would not show that the HSSM adds anything over k-means on this tier.
- **Hard: the K choice is not the problem; the time model is.** At K = 3 the HSSM scores about what a naive clustering does (0.51 vs 0.50 to 0.53). The information on a single day is limited (a truth-access day classifier reaches 0.59), so **the points above 0.6 must come from time structure**, and with truth access time structure lifts the ceiling to a median of 0.71 (exploratory). The HSSM is not using it: **RUN**, its fitted mean dwell on hard is **1.5 days against a planted mean run of 23 days** (easy: 18.6 against 16.7), and it makes 44 false transitions per 100 days, as many as k-means. With the redundancy removed (labels used) the fitted dwell rises to 8 days and F1 to 0.60 to 0.66. **INFERENCE:** two model defects compound on hard: the diagonal emissions on redundant features (it cuts the cloud) and a duration model that collapses to day-to-day switching once the states do not follow the regimes. Neither is a data problem.
- **Distance to the owner's goals:** easy 0.914 to 1.000 is reachable through K selection alone. Hard: even my truth-access, time-smoothed reference stays at 0.71 median, below the 0.788 bar. Opa's oracle (0.927, REPORTED) must use more truth than mine (probably the true emission parameters as well), definition **UNKNOWN**. **INFERENCE:** reaching 0.788 on hard needs a model that both represents the correlated features and keeps realistic dwell; whether that is possible without truth is not known.
- **Not tuned to the golden plant:** nothing was changed or fitted to these users. **UNKNOWN:** whether the same two defects appear on my own WP10A generators; the redundant-feature mechanism was absent there (independent noise), so an improvement would have to be shown on both, as the owner's rule 3 requires.

## 5. What the owner and the reviewer decide (I stop here)

1. **Continue F5 or move on to F6.** If F5 continues, my proposal (nothing started; all opt-in, developed on development seeds only, healthy fits bit-identical, then one evaluation on WP10A-style generators and fresh seeds from 12001..12999 with a Part 3 success measure declared beforehand): (a) covariance-aware emissions or a label-free decorrelation, for the K choice and the hard cloud; (b) a diagnosis of the dwell collapse (why the lognormal duration fit goes to 1 to 2 days when states cut the cloud), then a duration fix if one is justified.
2. **The hard-stratum ruling.** WP10B said "not servable by design" and the brief said do not rescue it (WP8b); the owner's goal now includes a hard-tier score. Is the earlier ruling lifted for F5?
3. **From opa:** the judge's transition-precision and false-transition definitions, and what the 0.927 oracle has access to.
4. Seed 0 remains optional (`golden_dev_for_soa_36b39ee.zip`).
