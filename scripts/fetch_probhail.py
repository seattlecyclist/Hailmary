"""NOAA's ProbHail over each hail report, from the 2-minute ProbSevere files. ProbHail is the third thing the model must beat.

ProbHail rates a whole storm. For each report and file this keeps the highest ProbHail (percent) of any storm whose outline
is within --km of the report, or NaN when no storm is that close. Lightning is not read: only the published probability.

Usage: python scripts/fetch_probhail.py --labels <csv> --days configs/stage1_days.txt --start 2025-01-01 --end 2026-01-01 --out out/probhail
"""
import argparse, concurrent.futures as cf, datetime as dt, json, os, re, sys
import cv2, numpy as np
from fetch_features import BUCKET, get, minutes, read_reports, save, storm_day


def listing(day):
    x = get(f"{BUCKET}?list-type=2&prefix=ProbSevere/{day:%Y%m%d}/&max-keys=1000").decode()
    if "<IsTruncated>true" in x: raise RuntimeError(f"more than 1000 files listed for {day}")
    return {dt.datetime.strptime(m[1], "%Y%m%d_%H%M%S"): m[0] for m in re.finditer(r"ProbSevere/\d{8}/MRMS_PROBSEVERE_(\d{8}_\d{6})\.json", x)}


def storms(doc):
    """[(outline as lon, lat; ProbHail)]"""
    out = []
    for f in doc["features"]:
        g = f["geometry"]; p = float(f["models"]["probhail"]["PROB"])
        for rings in ([g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]): out.append((np.array(rings[0], float)[:, :2], p))
    return out


def highest(outlines, lat, lon, km):
    """Highest ProbHail among outlines within km of the point."""
    best = np.nan; kx, ky = 111.2 * np.cos(np.radians(lat)), 111.2
    for xy, p in outlines:
        q = (xy - (lon, lat)) * (kx, ky)
        if (q.min(0) > km).any() or (q.max(0) < -km).any(): continue
        if cv2.pointPolygonTest(q.astype("float32").reshape(-1, 1, 2), (0.0, 0.0), True) >= -km: best = np.fmax(best, p)
    return best


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--labels", required=True); p.add_argument("--days", required=True); p.add_argument("--start", required=True); p.add_argument("--end", required=True)
    p.add_argument("--out", required=True); p.add_argument("--km", type=float, default=2); p.add_argument("--before", type=int, default=60); p.add_argument("--after", type=int, default=30)
    p.add_argument("--workers", type=int, default=16); a = p.parse_args()
    keep = {dt.date.fromisoformat(x.strip()) for x in open(a.days) if x.strip()}; days = {}
    for x in read_reports(a.labels, dt.datetime.fromisoformat(a.start), dt.datetime.fromisoformat(a.end), (-130, 20, -60, 55)):
        if storm_day(x["t"]) in keep: days.setdefault(storm_day(x["t"]), []).append(x)
    os.makedirs(a.out, exist_ok=True); bad = 0
    for day, reps in sorted(days.items()):
        path = os.path.join(a.out, f"{day}.npz")
        if os.path.exists(path): continue
        ks = {}
        for d in range(-1, 3): ks.update(listing(day + dt.timedelta(days=d)))
        near = lambda t, x: x["t"] - minutes(a.before) <= t <= x["t"] + minutes(a.after)
        ts = [t for t in sorted(ks) if any(near(t, x) for x in reps)]; v = np.full((len(reps), len(ts)), np.nan, "float32"); product = set()

        def one(j):
            try: doc = json.loads(get(BUCKET + ks[ts[j]])); s = storms(doc)
            except Exception as err: return f"{ks[ts[j]]}: {err}"
            product.add(doc.get("product", "?"))
            for i, x in enumerate(reps):
                if near(ts[j], x): v[i, j] = highest(s, x["lat"], x["lon"], a.km)
        with cf.ThreadPoolExecutor(a.workers) as ex: errs = [e for e in ex.map(one, range(len(ts))) if e]
        if len(errs) > 0.02 * len(ts): bad += 1; print(f"{day}: not saved, {len(errs)} of {len(ts)} files failed, first: {errs[0]}", file=sys.stderr); continue
        save(path, event_id=np.array([x["id"] for x in reps]), begin_utc=np.array([x["t"].isoformat() for x in reps]), times=np.array([t.isoformat() for t in ts], "U26"),
             probhail=v, product=np.array(sorted(product)))
        print(f"{day}: {len(reps)} reports, {len(ts)} files, {len(errs)} failed, {sorted(product)}", flush=True)
    return 1 if bad else 0


if __name__ == "__main__": sys.exit(main())
