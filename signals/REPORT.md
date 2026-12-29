# Job 1, forecast_council: report (soa, 29 December 2026)

## Verdict
**The forecast team is rebuilt and repeats your errors. The sentence "more / less than your usual" stays OFF. The 80% range misses its mark by a little in one study. No new member joins.**

| Part | Mark (declared before code) | Result | Label |
|---|---|---|---|
| A rebuild | five errors within 0.002 | **Met.** 0.3111, 0.3047, 0.2096, 0.3420, 0.2873 | RUN |
| B range | 75% to 85% inside, in EACH study | **Missed.** NetHealth conf 78.5, Norway 3-4 82.5, **BarKA-MS 74.4**, LifeSnaps 78.7, California 80.9 | RUN, once |
| C speak | right at least 85%, in each judgeable study | **Missed.** NetHealth conf **84.3**, Norway 91.8, LifeSnaps 100, California 87.5; BarKA-MS spoke once (not judgeable). Activity features pooled 92.0 | RUN, once |
| D new members | at least 2% less error, interval above zero | **None.** Pooled linear model 0.3% and 0.8%; with products 0.4% and 1.0% (NetHealth dev, Norway 0-2) | RUN |

Consequence: `SENTENCE_ON = False`; `direction` is always None. No level or constant moved after the confirmation.

## How often the sentence would speak
Per person, per feature, per month, under a weekly check-in (confirmation people, RUN; the rule is off, this is for the decision):

| Rule | Right, by study (NH, Norway, BarKA, LifeSnaps, California) | Sentences per month |
|---|---|---|
| Your rule (usual outside the range) | 84.3, 89.7, 99.0, 93.8, 94.8 | 0.06 to 0.17 |
| 1.25 times the range | 84.7, 91.3, 100 (15 cases), 97.7, 92.9 | 0.008 to 0.06 |
| 1.5 times the range (the declared one) | 84.3, 91.8, 100 (1 case), 100, 87.5 | 0.001 to 0.012 |

- Even your rule speaks about **once in 6 to 18 months** for a given feature. That matters more than the 0.7-point miss.
- The NetHealth miss is the same with all three rules. Its 95% interval across people for your rule is 80.7 to 87.7, so 85 is inside it. The mark was on the point value, so it is missed.
- My choice rule for the factor was poor: its fallback (1.5) was worse on the tuning students than 1. I applied it as written (amendment 1). It did not change the verdict.

## What you should know about the frozen definition
- READ, then RUN: `council.py` and `council4_uni` weight the forecast by WHICH of the next 7 days will be worn. A product cannot know that. Without it the errors are 0.3120, 0.3060, 0.2098, 0.3419, 0.2875, so your conclusions stand. Only Part A uses your form; everything else uses the product form.
- RUN (test): the input "weekday of day 0" has no effect on any output. It only names the weekday groups, and the days ahead are renamed with them.

## Checks
| Check | Result | Label |
|---|---|---|
| Tests of `signals/` | 70 passed | RUN |
| Planted bugs, control first | 46 of 47 caught by assertion; 1 equivalent (a harness filter that never removes anything) | RUN |
| Never look ahead; bad input, too few days, constant feature give no number | tested | RUN |
| Same bits under Haswell, SkylakeX and AVX-512 switched off | yes, on this one machine | RUN |
| Restore test (fresh clone, new environment) | `evidence/restore_test.txt` | RUN |
| Sealed people | none in the pack (buckets recounted from the IDs) | RUN |

## Order of events, disclosed
- Before the criteria were written I repeated your error numbers, which uses confirmation people. No range, rule or new member was computed on anybody before the one confirmation run (code `263dcef`, result `42303c4`).
- The sentence switch and some tests were added after that run. The arithmetic of the run did not change.
- Commit messages carry only the co-author line, without a session link, as the repository's earlier owner rule asks.

## Not checked
- A second processor model, or another machine.
- The sealed people: maq's exam decides.
- The phase engine's test suite: not re-run. Outside `signals/`, only one line of `integration_report/RESUME.md` changed.
- Why BarKA-MS misses. From day 30 its coverage is 78.9%, so short records in their first weeks are a likely cause (INFERENCE, seen after the run; not a result).
- Coverage for single features; only the pooled share per study was judged.

## Questions for the owner, with my default
1. **The sentence.** Default: leave it off. A different rule would need its own declared job, and the confirmation people have now been used once, so only a sealed exam would give a clean answer.
2. **The range.** Default: keep it in the package as internal, and show no "80%" to anyone, because one study missed.
3. **Product form.** Default: ship the form without the future mask, and ask the reviewer to quote those errors from now on.
