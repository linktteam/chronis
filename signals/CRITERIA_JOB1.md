# Job 1, forecast_council: criteria (25-27 December 2026)

Written by soa BEFORE the first line of the module. After results, only dated amendments at the end. A level never moves after a number has been seen.

## 0. Seen before this file was written (disclosure)
- RUN: the reviewer's scripts from the pack repeat his four-model errors: NetHealth conf 0.3047, Norway 0.210, LifeSnaps 0.342, California 0.287. These runs use confirmation people. They are a repeat of published numbers, asked for by the handoff, and are not the confirmation of Parts B to D. No range, no speaking rule and no new member has been computed on anybody.
- READ: `council.py` and `council4_uni` use the presence mask of the NEXT 7 days (which days will be worn) to weight weekday effects and carry-over. A product cannot know this.

## 1. Terms
- Series: one feature of one person. Cutoff t: the last known day. Target: mean of the present days among t+1..t+7, counted only if at least 3 are present.
- Error: (forecast - target)^2 / sd^2, sd = sd of the series over the present days of its evaluation window (scoring only, as in the reference). Averaged per person, then over people.
- Tuning people: NetHealth `dev_`, Norway buckets 0-2. Confirmation people: NetHealth `conf_`, Norway buckets 3-4, BarKA-MS, LifeSnaps, California.
- Who is evaluated: NetHealth: the 300-day windows of `council.py`. Norway, LifeSnaps, California: series with at least 45 present days (as `external.py`). BarKA-MS: series with at least 30 present days (records are 42 to 97 days). Features and day filters as in the pack scripts.

## 2. Part A: rebuild (no tuning)
Success: with the reference's start days and its future-presence mask passed in by the harness, the module gives errors within 0.002 of 0.311 (NetHealth dev), 0.305 (NetHealth conf), 0.210 (Norway, all 61), 0.342 (LifeSnaps), 0.287 (California).
Failure: any one outside 0.002. Then stop and report.
Reported without a mark: the same five errors in the product form (all 7 days assumed, no future information).
Parts B, C, D are judged in the product form only.

## 3. Module minimum (answers or Withheld)
NOT_ENOUGH_DAYS below 14 calendar days or 10 present days. BAD_INPUT: wrong shape, wrong types, weekday outside 0..6, infinity anywhere, NaN on a present day. NO_VARIATION: per feature, constant over present days. NaN on an absent day is allowed and ignored.

## 4. Part B: the 80% range
Family (fixed now): half-width = z * s_t, s_t^2 = (n0 * (c*d_t)^2 + sum e^2) / (n0 + n). d_t = sd of the past present values. e = the team's own past errors whose 7 target days have all passed (from day 14 on), n their number.
Grid: c in {0.4, 0.5, 0.6, 0.7, 0.8}, n0 in {7, 14, 28, 56, 112}. For each pair, z = the 80% quantile of |error|/s_t on tuning cases, the two tuning studies weighted equally.
Choice on tuning people: smallest mean half-width/sd among pairs with coverage in [78%, 82%] in both tuning studies; if none, the pair with the smallest largest distance from 80%.
Mark (confirmation, once): share of all cases (person x cutoff x feature, cutoffs from day 14) with the target inside the range is between 75% and 85%, in EACH of the five studies. Failure in one study = mark missed.
Reported too: the same with every person weighted equally, coverage from day 30, mean width.

## 5. Part C: when to speak
"Your usual" = mean of all past present days of the series. Speak "more" if forecast - m*half-width > usual, "less" if forecast + m*half-width < usual, otherwise nothing. Also nothing if fewer than 4 of the last 7 days are present.
m = 1 is the handoff's rule. m may be raised only on tuning people, only if m = 1 is below 87% right in either tuning study: take the smallest of {1, 1.25, 1.5} that reaches 87% in both; if none does, 1.5.
Right: the target is on the stated side of the usual (usual as it was when speaking).
Mark (confirmation, once): right in at least 85% of spoken cases (all features pooled) in EVERY judgeable study, AND at least 85% on the activity features pooled over studies, AND at least three studies judgeable. Judgeable = at least 30 spoken cases from at least 5 people. Activity features: steps, active minutes, activity energy, light activity.
Missed: the sentence stays off. The level is not lowered.
Reported: cases every day; sentences per person and feature per month under a weekly check-in (= spoken share of cutoffs * 30.44/7); share of people ever spoken to; 95% interval across people.

## 6. Part D: new members (at most three; two are declared)
D1: one linear ridge model trained across all tuning people. Inputs, standardised by the series' own past mean and sd, all from past days: team forecast, last 7, last 14, last 28, slow level (each minus own average), and the share of present days in the last 14. Target: standardised (truth - own average). Ridge strength from {1, 10, 100, 1000}, chosen inside the training folds.
D2: the same with all squares and pairwise products of those inputs added.
A member joins as a fifth equal-weight member. Tuning gate: 5-fold by person (trained on the other folds), error falls by at least 2% with the 95% person-bootstrap interval above zero in BOTH tuning studies.
Confirmation (once, model trained on all tuning people): mean over the five studies of the relative error fall at least 2%, the 95% interval of the per-person gain (people resampled within study) above zero, and no study more than 2% worse. Otherwise the team stays at four.
If both pass, D1 and D2 are each tried alone; the one with the larger tuning gain is added. No sixth member.

## 7. One confirmation
B, C and D are confirmed in ONE run after everything is frozen and committed. B and C are calibrated on tuning people for both teams (four, and five if a member passes the tuning gate); the Part D result alone decides which one ships. No other choice is made after that run.

## 8. Engineering marks
- Never look ahead: changing every later day leaves the output for today bit-identical.
- Same input, same output. The module is plain Python (with math.fsum), no BLAS, so no processor kernel enters it; checked under two OpenBLAS kernels.
- Every rule of the module has a planted bug; it counts as caught only if the named test fails by its own assertion, after the unchanged code passed in the same run.
- No data and no value of a single person in the repository.

## Amendment 1 (29 December 2026, after Part B and C tuning; no confirmation number of B, C or D exists)
- Range: C = 0.7, N0 = 112, Z = 1.0907 by the rule of section 4. Cutoffs where the series has not varied yet are left out, as the module gives no number there.
- Speaking: m = 1 is right in 85.7% (NetHealth dev) and 92.8% (Norway tuning), so it is below 87% in one study. m = 1.25 gives 86.5% / 95.4%, m = 1.5 gives 82.9% / 96.9%. No factor reaches 87% in both, so section 5 gives m = 1.5. It is applied as written, although the fallback was a poor choice. Marks unchanged.
- The confirmation run also REPORTS m = 1 and m = 1.25 (no mark).

## Amendment 2 (29 December 2026, before any Part D number)
Part D is trained and judged on cutoffs from day 14, the days on which the product answers.

## Amendment 3 (29 December 2026, after the one confirmation)
Mark B missed (BarKA-MS 74.4%; the other four studies inside). Mark C missed (NetHealth conf 84.3%). As declared, the sentence stays off: constants.SENTENCE_ON = False, so direction is always None. No level and no constant was changed.
