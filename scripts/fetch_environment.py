"""Storm surroundings for each report from NOAA's HRRR weather model: instability, wind shear, freezing height, moisture.

Uses the hourly analysis that starts 1 to 2 hours before the report, so nothing later than the report leaks in. Single fields
are fetched by byte range through the .idx file. Values are the mean over about 40 km around the report; instability is the
largest there, since a storm feeds on air beside it, and rain already falling can wipe it out at the point itself.

Usage: python scripts/fetch_environment.py --labels <csv> --days <file> --start 2020-10-14 --end 2026-01-01 --out out/environment.npz
"""
import argparse, concurrent.futures as cf, datetime as dt, sys, time, urllib.request
import numpy as np
from fetch_features import UA, get, read_reports, save, storm_day

BUCKET = "https://noaa-hrrr-bdp-pds.s3.amazonaws.com/"
WANT = {"mucape": ":CAPE:255-0 mb above ground:", "mlcape": ":CAPE:90-0 mb above ground:", "ushear": ":VUCSH:0-6000 m above ground:", "vshear": ":VVCSH:0-6000 m above ground:",
        "freezing": ":HGT:0C isotherm:", "pwat": ":PWAT:entire atmosphere", "t700": ":TMP:700 mb:", "t500": ":TMP:500 mb:"}
NAMES = ("mucape", "mlcape", "shear06", "freezing_m", "pwat", "cooling_700_500")
BOX = 6                             # grid points each way; HRRR points are 3 km apart


def index(lat, lon):
    """Column and row of the nearest HRRR point (Lambert conformal, 38.5 N, 97.5 W, sphere of 6371229 m)."""
    n = np.sin(np.radians(38.5)); R = 6371229.0; rho = lambda p: R * np.cos(np.radians(38.5)) / n * (np.tan(np.pi / 4 + np.radians(38.5) / 2) / np.tan(np.pi / 4 + np.radians(p) / 2)) ** n
    xy = lambda p, l: (rho(p) * np.sin(n * np.radians(l + 97.5)), rho(38.5) - rho(p) * np.cos(n * np.radians(l + 97.5)))
    x0, y0 = xy(21.138123, -122.719528); x, y = xy(lat, lon); return int(round((x - x0) / 3000)), int(round((y - y0) / 3000))


def ranged(url, a, b, tries=4):
    for i in range(tries):
        try: return urllib.request.urlopen(urllib.request.Request(url, headers={**UA, "Range": f"bytes={a}-{b}"}), timeout=60).read()
        except Exception:
            if i == tries - 1: raise
            time.sleep(2 ** i)


def field(msg):
    import eccodes as ec
    h = ec.codes_new_from_message(msg)
    try: ec.codes_set(h, "missingValue", 1e20); v = ec.codes_get_values(h).reshape(1059, 1799); v[v > 1e19] = np.nan; return v
    finally: ec.codes_release(h)


def hour(t, reps):
    url = f"{BUCKET}hrrr.{t:%Y%m%d}/conus/hrrr.t{t:%H}z.wrfsfcf00.grib2"; lines = get(url + ".idx").decode().splitlines(); at = [int(l.split(":")[1]) for l in lines]; g = {}
    for name, key in WANT.items():
        i = next(i for i, l in enumerate(lines) if key in l); g[name] = field(ranged(url, at[i], at[i + 1] - 1))
    out = []
    for x in reps:
        c, r = index(x["lat"], x["lon"]); s = np.s_[max(0, r - BOX):r + BOX + 1, max(0, c - BOX):c + BOX + 1]; m = {k: np.nanmean(v[s]) for k, v in g.items()}
        out.append((np.nanmax(g["mucape"][s]), np.nanmax(g["mlcape"][s]), np.hypot(m["ushear"], m["vshear"]), m["freezing"], m["pwat"], m["t700"] - m["t500"]))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("labels", "days", "start", "end", "out"): p.add_argument("--" + k, required=True)
    p.add_argument("--workers", type=int, default=8); a = p.parse_args(); keep = {dt.date.fromisoformat(x.strip()) for x in open(a.days) if x.strip()}
    reps = [x for x in read_reports(a.labels, dt.datetime.fromisoformat(a.start), dt.datetime.fromisoformat(a.end), (-130, 20, -60, 55)) if storm_day(x["t"]) in keep]
    hours = {}
    for i, x in enumerate(reps): hours.setdefault((x["t"] - dt.timedelta(hours=1)).replace(minute=0, second=0), []).append(i)
    v = np.full((len(reps), len(NAMES)), np.nan, "float32"); bad = 0

    def one(t):
        try: return t, hour(t, [reps[i] for i in hours[t]]), None
        except Exception as err: return t, None, err
    with cf.ThreadPoolExecutor(a.workers) as ex:
        for n, (t, got, err) in enumerate(ex.map(one, sorted(hours))):
            if err: bad += 1; print(f"{t} failed: {err}", file=sys.stderr); continue
            v[hours[t]] = got
            if n % 100 == 0: print(n, "of", len(hours), "hours", flush=True)
    save(a.out, event_id=np.array([x["id"] for x in reps]), names=np.array(NAMES), values=v); print(f"{len(reps)} reports, {len(hours)} hours, {bad} failed"); return 1 if bad else 0


if __name__ == "__main__": sys.exit(main())
