# Results

Every figure is about places where hail was reported, so it answers "if hail fell here, how big was it?". It says nothing about places with no report. A false alarm here is a report smaller than the size in question. Ranges are 95%, from resampling whole storm days. No 2026 record has been compared with these methods.

## Stage 1: how good NOAA already is on 2025

Correction trained on 13,250 reports from 79 storm days (2021 to 2024), scored on 4,873 reports from 51 days in 2025: the 21 of the 100 busiest days that fall in 2025, plus 30 later days that have ProbSevere version 3.

**NOAA's MESH, read directly.** Largest value within about 2 km during the storm's passage:

| Size or larger | Reports that reached it | MESH caught | MESH alarms that were too big |
| --- | --- | --- | --- |
| 1 in | 86% | 54% | 7% |
| 1.5 in | 34% | 36% | 46% |
| 2 in | 12% | 19% | 72% |

**MESH corrected with the training records.** One smooth curve per size on the largest MESH within about 5 km, a distance chosen inside the training years. Error is the mean squared error of the stated chance, lower is better:

| Size or larger | Error, guessing the usual rate | Error, corrected MESH | Improvement (range) |
| --- | --- | --- | --- |
| 1 in | 0.122 | 0.111 | 0.011 (0.007 to 0.015) |
| 1.5 in | 0.227 | 0.203 | 0.024 (0.018 to 0.030) |
| 2 in | 0.104 | 0.098 | 0.006 (0.003 to 0.009) |

The correction is a real but modest gain, about 6% to 10% less error than a constant guess. For Dallas-Fort Worth alone there are only 110 reports on 14 days. It helped there at 1 in; at 1.5 in and 2 in the range includes zero.

**ProbHail, at 1 in.** The figure is the chance that a method ranks a larger report above a smaller one (0.5 is a coin toss):

| Days | Reports | ProbHail | Corrected MESH | Difference (range) |
| --- | --- | --- | --- | --- |
| Before version 3 | 3,991 | 0.677 | 0.731 | 0.054 (0.019 to 0.092) |
| Version 3 | 882 | 0.745 | 0.755 | 0.010 (-0.026 to 0.043) |

Corrected MESH beats the older ProbHail. Against version 3 it is a tie. ProbHail rates whole storms, so the highest value of any storm within 2 km during the passage was used.

**Check on the radar features.** For 210 Dallas-Fort Worth reports, the square's own peak MESH equalled NOAA's separate daily maximum for 94%, and never exceeded it.

## Stage 2: go or stop

**Stop.** [docs/test_plan.md](test_plan.md) asked for less error than corrected MESH at both 1 in and 2 in, with the whole 95% range above zero. The model did that at 1.5 in and 2 in, but not at 1 in. So nothing was frozen, and the 2026 test is still unopened.

Trained on 22,577 reports from 279 storm days (2020 to 2024) and scored on the same 4,873 reports from 2025:

| Size or larger | Error, corrected MESH | Error, model | Improvement (range) | Clear win? |
| --- | --- | --- | --- | --- |
| 1 in | 0.1110 | 0.1101 | 0.0009 (-0.0009 to 0.0029) | No |
| 1.5 in | 0.2027 | 0.1967 | 0.0060 (0.0016 to 0.0106) | Yes |
| 2 in | 0.0977 | 0.0921 | 0.0056 (0.0019 to 0.0103) | Yes |

- **The model** is an even blend of small boosted trees and a logistic model, on radar plus weather-model inputs. It won among five candidates on held-out days from 2020 to 2024.
- **Third look at 2025.** Two earlier versions had been scored on 2025 first: radar only (improvement 0.0002, 0.0028, 0.0040) and radar plus weather model (0.0003, 0.0050, 0.0053). That can flatter the last one slightly.
- **Honest chances:** the worst gap in a group of 50 or more reports was 6 points at 1 in, 5 at 1.5 in and 2 at 2 in.
- **ProbHail at 1 in:** a clear win over the versions before 3. Against version 3 the ranking lead is clear (0.784 against 0.745), but the error gain just misses: 0.0057 (-0.0001 to 0.0113).
- **Regions:** clear wins at 1.5 in and 2 in in the south central and north central states. East of 90 W the model is no better than corrected MESH.
- **Dallas-Fort Worth:** better at all three sizes, none proven, on 110 reports.
- **More days** help less each time: average log loss 0.4232, 0.4204, 0.4191 and 0.4184 with 56, 112, 167 and 223 training days.
- **Control:** the first version, trained on sizes shuffled within each day, did clearly worse than corrected MESH at every size.
