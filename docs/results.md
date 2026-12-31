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
