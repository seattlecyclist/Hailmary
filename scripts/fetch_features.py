"""Pull NOAA MRMS radar fields around hail reports, in pieces that can be stopped and resumed.

For each report, and each 2-minute radar file from --before to --after minutes around it, this keeps the value in the
report's square and the largest value within 1, 2 and 5 squares (about 1, 2 and 5 km). Keeping every time step, not only
the window maximum, is what lets summarise() work out how long a level was held, and what was known at a given moment.
It also keeps the 21 by 21 square patch of largest values from 30 minutes before to 10 minutes after the report.

One output file is written per storm day (12Z to 12Z) and field. Run the same command again to resume: finished pieces are
skipped and only failed downloads are retried. The exit code is 1 if anything is still missing.

Usage: python scripts/fetch_features.py --labels data/hail_labels_2020_2026.csv --out out/dfw \
           --start 2026-04-26T03:00 --end 2026-04-26T04:00 --box=-98.2,31.9,-95.9,33.7
"""
import argparse, concurrent.futures as cf, csv, datetime as dt, gzip, os, re, sys, time, urllib.request
import numpy as np
from grid import D, LAT0, NX, NY, cell

BUCKET = "https://noaa-mrms-pds.s3.amazonaws.com/"
UA = {"User-Agent": "hail-model-research/0.2"}
CORE = ["MESH_00.50", "POSH_00.50", "VIL_00.50", "VIL_Density_00.50", "EchoTop_50_00.50", "EchoTop_60_00.50",
        "H50_Above_-20C_00.50", "H60_Above_-20C_00.50", "H50_Above_0C_00.50", "H60_Above_0C_00.50"]
HALF = 10                          # patch is 21 by 21 squares
RADII = (0, 1, 2, 5)               # squares; 0 is the report's own square
PATCH_WINDOW = (-30, 10)           # minutes around the report, as in the starter kit
_y, _x = np.mgrid[-HALF:HALF + 1, -HALF:HALF + 1]
FOOT = [_y ** 2 + _x ** 2 <= k * k for k in RADII]
minutes = lambda m: dt.timedelta(minutes=m)


def get(url, tries=4):
    for i in range(tries):
        try: return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60).read()
        except Exception:
            if i == tries - 1: raise
            time.sleep(2 ** i)


def keys(product, day):
    x = get(f"{BUCKET}?list-type=2&prefix=CONUS/{product}/{day:%Y%m%d}/&max-keys=1000").decode()
    if "<IsTruncated>true" in x: raise RuntimeError(f"more than 1000 files listed for {product} {day}")
    out = {}
    for k in re.findall(r"<Key>([^<]+)</Key>", x):
        m = re.search(r"_(\d{8}-\d{6})\.grib2", k)
        if m: out[dt.datetime.strptime(m[1], "%Y%m%d-%H%M%S")] = k
    return out


def clean(a):
    """-3 or -999 means radar cannot see there (missing). -1 or -99 means it looked and found nothing (a real zero).
    Only for the fields in CORE: reflectivity, Zdr and RhoHV can be truly negative."""
    nocov = (a == -3) | (a <= -999); a[a < 0] = 0; a[nocov] = np.nan
    return a


def grid(key):
    """The national grid as stored, plus (reference, scale) that turn it into real values. Only small patches are needed,
    so the 24.5 million squares are left packed. OpenCV unpacks the image over twice as fast as eccodes, with equal values."""
    import cv2, eccodes as ec
    msg = gzip.decompress(get(BUCKET + key)); h = ec.codes_new_from_message(msg)
    try:
        ec.codes_set(h, "missingValue", -999.0)
        ref, two, ten = (ec.codes_get(h, k) for k in ("referenceValue", "binaryScaleFactor", "decimalScaleFactor")); at = msg.find(b"\x89PNG")
        plain = ec.codes_get(h, "packingType") == "grid_png" and not ec.codes_get(h, "bitmapPresent") and at > 0
        a = cv2.imdecode(np.frombuffer(msg, "u1")[at:], cv2.IMREAD_UNCHANGED) if plain else None
        scale = (ref / 10 ** ten, 2.0 ** two / 10 ** ten)
        if a is not None and a.ndim == 3 and a.shape[2] != 3: a = None
        if a is None: a, scale = ec.codes_get_values(h).reshape(ec.codes_get(h, "Nj"), ec.codes_get(h, "Ni")), (0.0, 1.0)
        if a.shape[:2] != (NY, NX): raise ValueError(f"unexpected grid {a.shape}")
        lat = ec.codes_get(h, "latitudeOfFirstGridPointInDegrees")
        if abs(lat - (LAT0 - D / 2)) > 1e-3: raise ValueError(f"unexpected first latitude {lat}")
    finally: ec.codes_release(h)
    return a, scale


def crop(packed, r, c):
    """The patch around a square, in real values. Fields stored in 24 bits arrive as three bytes per square, lowest first."""
    a, (base, unit) = packed; q = a[r - HALF:r + HALF + 1, c - HALF:c + HALF + 1]
    if q.ndim == 3: q = q.astype("int64") @ np.array([1, 256, 65536])
    return clean((base + q * unit).astype("float32"))


def patch_stats(patch):
    """Largest value within each radius. NaN only where radar saw none of those squares."""
    v = np.array([np.where(np.isnan(patch[f]), -np.inf, patch[f]).max() for f in FOOT], "float32")
    v[np.isneginf(v)] = np.nan
    return v


def summarise(times, series, as_of=None, levels=(), delay_s=120, max_gap_s=300):
    """One report's features from its time series, using only radar available at as_of (None: use everything).

    times: seconds, ascending. series: (time, radius). A file reaches NOAA's public bucket after its time stamp, so a file
    counts as available delay_s later (the slowest of three fields checked on 2026-12-30 took 110 s).
    Returns the largest value per radius, and the minutes at or above each level per radius. Each file stands for the time
    until the next one, capped at max_gap_s so an outage is not counted as hail; the last file counts as 2 minutes, cut
    off at as_of. Missing values never count as time above a level."""
    times = np.asarray(times, float); series = np.asarray(series, float); step = np.diff(times, append=times[-1:] + 120)
    if as_of is not None:
        ok = times + delay_s <= as_of; times, series, step = times[ok], series[ok], step[ok]
        if len(times): step[-1] = min(120, as_of - times[-1])
    if not len(times): return np.full(len(RADII), np.nan), np.full((len(levels), len(RADII)), np.nan)
    step = np.minimum(step, max_gap_s); seen = ~np.isnan(series)
    top = np.where(seen, series, -np.inf).max(0); top[~seen.any(0)] = np.nan
    held = np.array([((series >= lv) * step[:, None]).sum(0) / 60 for lv in levels]).reshape(len(levels), len(RADII))
    held[:, ~seen.any(0)] = np.nan
    return top, held


def storm_day(t): return (t - dt.timedelta(hours=12)).date()


def read_reports(path, t0, t1, box):
    w, s, e, n = box; reps = []; outside = 0
    for r in csv.DictReader(open(path, newline="")):
        b = dt.datetime.fromisoformat(r["begin_utc"].rstrip("Z")); la, lo = float(r["lat"]), float(r["lon"])
        if not (t0 <= b < t1 and w <= lo < e and s < la <= n): continue
        rc = cell(la, lo)
        if rc is None or not (HALF <= rc[0] < NY - HALF and HALF <= rc[1] < NX - HALF): outside += 1; continue
        reps.append(dict(id=r["event_id"], t=b, size=float(r["size_in"]), lat=la, lon=lo, rc=rc))
    if outside: print(f"left out {outside} reports outside the radar grid")
    return reps


def save(path, **arrays):
    tmp = path + ".part"                        # rename at the end, so a killed run never leaves half a file
    with open(tmp, "wb") as f: np.savez_compressed(f, **arrays)
    os.replace(tmp, path)


def fetch_piece(path, product, reps, before, after, workers):
    """Fetch one storm day of one field. Returns (files read, files still failing)."""
    ids = np.array([x["id"] for x in reps]); offsets = np.array([before, after])
    old = None
    if os.path.exists(path):
        with np.load(path) as z: old = {k: z[k] for k in z.files}
        if not np.array_equal(old["event_id"], ids) or not np.array_equal(old["window_min"], offsets):
            raise SystemExit(f"{path} was made with other reports or another window; use a new --out folder")
        if not old["failed"].any(): return 0, 0
    if old is None:
        lo, hi = min(x["t"] for x in reps) - minutes(before), max(x["t"] for x in reps) + minutes(after)
        ks = {}; d = lo.date()
        while d <= hi.date(): ks.update(keys(product, d)); d += dt.timedelta(days=1)
        ts = [t for t in sorted(ks) if any(x["t"] - minutes(before) <= t <= x["t"] + minutes(after) for x in reps)]
        names = [ks[t] for t in ts]; failed = np.ones(len(ts), bool)
        series = np.full((len(reps), len(ts), len(RADII)), np.nan, "float32")
        patches = np.full((len(reps), 2 * HALF + 1, 2 * HALF + 1), np.nan, "float32")
    else:
        names, failed, series, patches = list(old["keys"]), old["failed"], old["series"], old["patches"]
        ts = [dt.datetime.fromisoformat(t) for t in old["times"]]
    todo = np.flatnonzero(failed); errors = []

    def one(j):
        try: g = grid(names[j])
        except Exception as err: return j, None, f"{names[j]}: {err}"
        got = []
        for i, x in enumerate(reps):
            m = (ts[j] - x["t"]).total_seconds() / 60
            if not -before <= m <= after: continue
            r, c = x["rc"]; q = crop(g, r, c)
            got.append((i, patch_stats(q), q if PATCH_WINDOW[0] <= m <= PATCH_WINDOW[1] else None))
        return j, got, None
    with cf.ThreadPoolExecutor(workers) as ex:
        for j, got, err in ex.map(one, todo):
            if err: errors.append(err); continue
            failed[j] = False
            for i, v, q in got:
                series[i, j] = v
                if q is not None: patches[i] = np.fmax(patches[i], q)
    if errors: print(f"  {len(errors)} failed, first: {errors[0]}", file=sys.stderr)
    save(path, event_id=ids, begin_utc=np.array([x["t"].isoformat() for x in reps]), size_in=np.array([x["size"] for x in reps], "float32"),
         lat=np.array([x["lat"] for x in reps]), lon=np.array([x["lon"] for x in reps]), window_min=offsets, radii=np.array(RADII),
         times=np.array([t.isoformat() for t in ts], "U26"), keys=np.array(names, "U160"), failed=failed, series=series, patches=patches)
    return len(todo) - int(failed.sum()), int(failed.sum())


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--labels", required=True); p.add_argument("--out", required=True, help="folder")
    p.add_argument("--start", required=True); p.add_argument("--end", required=True)
    p.add_argument("--box", default="-130,20,-60,55", help="west,south,east,north")
    p.add_argument("--days", help="text file of storm days to keep, one YYYY-MM-DD per line")
    p.add_argument("--before", type=int, default=120); p.add_argument("--after", type=int, default=90)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--fields", default=",".join(CORE), help="comma-separated, default all ten")
    a = p.parse_args(argv)
    if a.before < -PATCH_WINDOW[0] or a.after < PATCH_WINDOW[1]: p.error("the window must cover 30 minutes before to 10 after")
    reps = read_reports(a.labels, *(dt.datetime.fromisoformat(x) for x in (a.start, a.end)), tuple(map(float, a.box.split(","))))
    if a.days:
        keep = {dt.date.fromisoformat(x.strip()) for x in open(a.days) if x.strip()}; reps = [x for x in reps if storm_day(x["t"]) in keep]
    if not reps: raise SystemExit("no reports match")
    days = {}
    for x in sorted(reps, key=lambda x: (x["t"], x["id"])): days.setdefault(storm_day(x["t"]), []).append(x)
    os.makedirs(a.out, exist_ok=True); began = time.time(); files = missing = broken = 0
    for day, rs in days.items():
        for product in a.fields.split(","):
            path = os.path.join(a.out, f"{day}_{product}.npz")
            try: n, bad = fetch_piece(path, product, rs, a.before, a.after, a.workers)
            except Exception as err: broken += 1; print(f"  {day} {product} not saved: {err}", file=sys.stderr); continue
            files += n; missing += bad
        print(f"{day}: {len(rs)} reports; so far {files} files in {time.time() - began:.0f} s, {missing} failed", flush=True)
    print(f"{len(reps)} reports, {len(days)} storm days, {files} files read, {missing} files failed, {broken} pieces not saved")
    return 1 if missing or broken else 0


if __name__ == "__main__": sys.exit(main())
