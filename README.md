# Hailmary

Open source estimates of hail size from free NOAA radar data, for storms that have already happened. The aim is to beat NOAA's own estimate (MESH) on storms the model has never seen. So far it does that for hail of 1.5 in and larger, but not at 1 in, so no model has been released. See [docs/results.md](docs/results.md).

Results are **estimated hail exposure**, never confirmed damage. A missing hail report is not proof of no hail.

## Run it

```sh
pip install -r requirements.txt
python -m pytest                                          # synthetic data, no downloads
python scripts/first_look.py --kit path/to/hail-model-kit --kit-squares
python scripts/fetch_features.py --help
```

The hail records and the starter kit are not in this repository. [docs/sources.md](docs/sources.md) says why, and lists every data source with its terms.

## Stage 0 results

The first look compares 252 hail reports from four hand-picked Dallas-Fort Worth storm days with NOAA's daily MESH grid. The starter kit sometimes picked the neighboring square for a report on a square's corner. Fixing that barely moves the numbers:

| Check | Starter kit | Square fixed |
| --- | --- | --- |
| Radar showed 0.75 in or more in the report's own square | 216 of 252 | 215 of 252 |
| Same, within about 1.3 miles | 237 of 252 | 237 of 252 |
| Same, but against the wrong storm day | 155 of 756 | 156 of 756 |
| Reports of 1 in or more where radar also showed 1 in or more, own square | 159 of 220 | 159 of 220 |
| Radar size within half an inch of the report, own square | 54% | 56% |
| Correlation of reported size with the largest radar value within 1.3 miles | 0.36 | 0.37 |

## Stage 1 download

`configs/stage1_days.txt` lists the 100 busiest storm days through 2025. No 2026 day is in it.

```sh
python scripts/fetch_features.py --labels path/to/hail_labels_2020_2026.csv --days configs/stage1_days.txt \
    --start 2020-10-14 --end 2026-01-01 --out out/stage1
```

It saves radar from 120 minutes before to 90 minutes after each report. In a sample of 266 reports from 20 training days, that held the storm's complete passage within about 2 km of the reported square, start to finish, for 99.6% of reports. A window of 60 minutes before to 30 after held it for only 88%.

## What `fetch_features.py` does

- Saves one file per storm day and radar field. Running it again skips finished pieces and retries only failed downloads.
- Keeps every 2-minute value, so later steps can work out how long a level was held, and can use only the radar available at a given moment.
- On a 9-report window from May 28, 2024, its patches match the starter kit's exactly for all ten fields.

Its window is still centred on each report. Before training, that has to be replaced with a window built from the storm's own passage over the square.
