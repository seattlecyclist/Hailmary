"""Write a control set: each sampled 2026 report keeps its place, clock time and size, but moves to another 2026 storm day.
A model that reads the storm must do much worse on it. The rows are SYNTHETIC controls, not hail records.

Usage: python scripts/wrong_day.py --labels <csv> --out out/SYNTHETIC_wrong_day.csv
"""
import argparse, csv, datetime as dt
import numpy as np
from fetch_features import read_reports, storm_day


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); p.add_argument("--labels", required=True); p.add_argument("--out", required=True)
    p.add_argument("--reports", type=int, default=800); p.add_argument("--days", type=int, default=12); a = p.parse_args(); rng = np.random.default_rng(20261231)
    reps = read_reports(a.labels, dt.datetime(2026, 1, 1, 12), dt.datetime(2027, 1, 1), (-130, 20, -60, 55)); days = sorted({storm_day(x["t"]) for x in reps}); to = [days[i] for i in sorted(rng.choice(len(days), a.days, replace=False))]
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["event_id", "begin_utc", "size_in", "lat", "lon"])
        for i in sorted(rng.choice(len(reps), min(a.reports, len(reps)), replace=False)):
            x = reps[i]; d = rng.choice([k for k in to if k != storm_day(x["t"])]); w.writerow([x["id"], (x["t"] + (d - storm_day(x["t"]))).strftime("%Y-%m-%dT%H:%M:%SZ"), x["size"], x["lat"], x["lon"]])
    print(f"{min(a.reports, len(reps))} reports moved to {', '.join(map(str, to))}")


if __name__ == "__main__": main()
