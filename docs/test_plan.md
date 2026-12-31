# Plan for the 2026 test, written before it is run

**Changed on December 31, 2026, before any 2026 radar was fetched.** The first version of this plan asked for a clear win over corrected MESH on 2025 at both 1 in and 2 in. The model won at 1.5 in and 2 in but not at 1 in, so that rule said stop ([results.md](results.md)). The project owner then chose to aim the test at 1.5 in and larger. **That focus was picked after seeing 2025**, so 2025 can no longer count as proof of it. Only 2026 can. The change affects which sizes are judged. It also stops ProbHail from being a pass mark, because ProbHail only rates 1 in hail. The model, its settings, the training days, the ranges and the 10 point limit are the same. Any write-up of the result must say this.

The test set is every hail report on the 174 storm days from January to August 2026. It is scored once, by `scripts/final.py test`, which needs the hash of the frozen model and refuses to run a second time.

## Before the test opens

1. **Choose** one of the five candidates in `scripts/choose.py`, using storm days from 2020 to 2024 only. Lowest log loss on held-out days wins.
2. **Go or stop.** Done: stop under the first rule, then reopened by the owner for 1.5 in and 2 in, as said above.
3. **Freeze.** Both the model and corrected MESH learn from 2020 to 2024, then both have their chances calibrated on 2025 in the same way. The model file's hash is committed before any 2026 radar is fetched.

### The frozen model

Frozen on December 31, 2026, before any 2026 radar was fetched.

- SHA-256: `e0b4ba4a96084cdbcec6415dafbdb61404b23788d7e7fa85fe6537b020a18298`
- Winner `blend_trees_smooth`, with 300 trees of 4 leaves and at least 100 reports per leaf
- Trained on 22,577 reports from 279 storm days, 2020 to 2024. Calibrated on 4,873 reports from 51 days of 2025
- Made with Python 3.15.3, lightgbm 4.7.0, scikit-learn 1.10.0, numpy 2.6.0 and joblib 1.6.0

## How it is judged

All gains are differences in the mean squared error of the stated chance. Ranges are 95%, from resampling whole storm days. Headline numbers leave out April 25, 2026, which was studied while the plan was drawn up.

| Mark | Pass if |
| --- | --- |
| 1. Beats corrected MESH | Gain at 1.5 in and at 2 in, both with the whole range above zero |
| 2. No worse in the Dallas-Fort Worth box | Gain of zero or more at 1.5 in and at 2 in. With about 31 reports of 2 in or more, 20 of them from one day, this is weak evidence either way, so its range is reported beside it |
| 3. Honest chances | In every tenth of the scale with at least 50 reports, the stated chance is within 10 points of what happened, at 1.5 in and 2 in |
| 4. Beats published MESH | Gain over reading MESH as yes or no, in the report's square and within 2 km, at 1.5 in and 2 in, ranges above zero |

All four must pass. A miss on any one is reported as a miss.

**Reported but not judged:** every number at 1 in, and the comparison with ProbHail, which only gives a chance of 1 in hail.

**Controls.** The same model trained on sizes shuffled within each day, and 800 reports moved to a different storm day, with that day's radar and weather. It must do much worse on both.

**Also reported:** results by day, by region, for Dallas-Fort Worth alone, and with April 25 put back.

## What this cannot show

- Whether hail fell at a place with no report. Every score is among places where hail was reported.
- Quiet storm days. Only two 2026 days in the Dallas-Fort Worth box had 20 or more squares of 1 in MESH and no hail report within about 0.1 degrees, and without confirmed "no hail" records they cannot be scored.
