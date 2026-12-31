# Plan for the 2026 test, written before it is run

The test set is every hail report on the 174 storm days from January to August 2026. It is scored once, by `scripts/final.py test`, which needs the hash of the frozen model and refuses to run a second time.

## Before the test opens

1. **Choose** one of the five candidates in `scripts/choose.py`, using storm days from 2020 to 2024 only. Lowest log loss on held-out days wins.
2. **Go or stop.** Train the winner on 2020 to 2024 and score it on 2025. Go only if its squared error is lower than corrected MESH's at both 1 in and 2 in, with the whole 95% range above zero. If not, stop: 2026 stays closed and the answer is to use corrected MESH.
3. **Freeze.** Both the model and corrected MESH learn from 2020 to 2024, then both have their chances calibrated on 2025 in the same way. The model file's hash is committed before any 2026 radar is fetched.

## How it is judged

All gains are differences in the mean squared error of the stated chance. Ranges are 95%, from resampling whole storm days. Headline numbers leave out April 25, 2026, which was studied while the plan was drawn up.

| Mark | Pass if |
| --- | --- |
| 1. Beats corrected MESH | Gain at 1 in and at 2 in, both with the whole range above zero |
| 2. No worse in the Dallas-Fort Worth box | Gain of zero or more at 1 in and at 2 in. With about 31 reports of 2 in or more, 20 of them from one day, this is weak evidence either way, so its range is reported beside it |
| 3. Honest chances | In every tenth of the scale with at least 50 reports, the stated chance is within 10 points of what happened, at all three sizes |
| Also: beats published MESH | Gain over reading MESH as yes or no, in the report's square and within 2 km, at all three sizes, ranges above zero |
| Also: beats ProbHail | At 1 in, gain over ProbHail even after ProbHail is recalibrated on other 2026 days, range above zero |

Marks 1 to 3 are the handoff's. The model must also beat all three comparisons, so a miss on either "also" line is reported as a miss.

**Controls.** The same model trained on sizes shuffled within each day, and 800 reports moved to a different storm day. It must do much worse on both.

**Also reported:** results by day, by region, for Dallas-Fort Worth alone, and with April 25 put back.

## What this cannot show

- Whether hail fell at a place with no report. Every score is among places where hail was reported.
- Quiet storm days. Only two 2026 days in the Dallas-Fort Worth box had 20 or more squares of 1 in MESH and no hail report within about 0.1 degrees, and without confirmed "no hail" records they cannot be scored.
