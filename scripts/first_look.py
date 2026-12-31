"""First look at ground truth: hail reports against the stored MRMS swaths for the demo storm days.

Inputs (all real, pulled live on 2026-12-30 into data/live/):
  spc_<yymmdd>_hail.csv      SPC daily hail reports, 12Z to 12Z, sizes in hundredths of an inch
  iem_lsr_<yymmdd>.geojson   NWS Local Storm Reports for the Fort Worth office, from the Iowa Environmental Mesonet
  data/dfw_daily_mesh.npz    NOAA's own largest-MESH grid for each convective day (MESH_Max_1440min at 12Z,
                             uint16 tenths of a mm, 0.01 degree cells). This is the day-level test.
  data/event_final_grids.npz the stored event grids the prototype shows (uint8 mm). An event is one storm's time
                             window, so one day can hold more than one event. This is the event-level test.
  site/data/storms.json      the stored events' first and last frame times

This is NOT the backtest. It covers five days and only says how the reports that exist line up with the swaths.
A missing report never proves there was no hail, so no false alarm rate is computed here.

Usage: python scripts/first_look.py --kit <unzipped starter kit>. Nothing is written into the kit. Add --kit-squares to pick
squares the way the starter kit did, rounding error included, which reproduces the table in the handoff exactly.
"""
import argparse, csv, json, os
import numpy as np
import grid

BOX = (-98.2, 31.9, -95.9, 33.7); D = 0.01; NY, NX = 180, 230
DAYS = [("2026-04-25", "260425"), ("2021-04-28", "210428"), ("2024-05-27", "240527"), ("2024-03-14", "240314"), ("2022-05-12", "220512")]
_p = argparse.ArgumentParser(); _p.add_argument("--kit", required=True); _p.add_argument("--kit-squares", action="store_true")
_p.add_argument("--out", help="also write the result to this JSON file"); ARGS = _p.parse_args()
KIT = lambda path: os.path.join(ARGS.kit, path)
LIVE = KIT("data/live/")
daily = np.load(KIT("data/dfw_daily_mesh.npz"))
events = np.load(KIT("data/event_final_grids.npz"))
import datetime as dt
STORMS = {x["day"]: x for x in json.load(open(KIT("site/data/storms.json")))["storms"]}


def cell(lon, lat):
    if not ARGS.kit_squares: return grid.cell(lat, lon, BOX[3], BOX[0], NY, NX)
    c = int(np.floor((lon - BOX[0]) / D)); r = int(np.floor((BOX[3] - lat) / D))
    return (r, c) if 0 <= r < NY and 0 <= c < NX else None


def near_max(g, r, c, k, per_inch=25.4):
    """Largest value within k cells (k=0 is the cell itself), in inches. Uses a round footprint, not a square."""
    best = 0
    for dr in range(-k, k + 1):
        for dc in range(-k, k + 1):
            if dr * dr + dc * dc > k * k: continue
            rr, cc = r + dr, c + dc
            if 0 <= rr < NY and 0 <= cc < NX: best = max(best, int(g[rr, cc]))
    return best / per_inch


def spc_reports(tag):
    out = []
    with open(f"{LIVE}spc_{tag}_hail.csv", newline="", encoding="utf-8", errors="replace") as f:
        for row in csv.DictReader(f):
            try: size = int(row["Size"]) / 100.0; lat = float(row["Lat"]); lon = float(row["Lon"])
            except (ValueError, KeyError, TypeError): continue
            out.append({"src": "SPC", "size": size, "lat": lat, "lon": lon, "time": spc_time(tag, row.get("Time", "")), "place": row.get("Location", "")})
    return out


def spc_time(tag, hhmm):
    """SPC files run 12Z to 1159Z the next day. Times before 1200 belong to the next calendar date."""
    try: h, m = int(hhmm[:-2] or 0), int(hhmm[-2:])
    except ValueError: return ""
    d = dt.datetime(2000 + int(tag[:2]), int(tag[2:4]), int(tag[4:6]), tzinfo=dt.timezone.utc)
    if h < 12: d += dt.timedelta(days=1)
    return d.replace(hour=h, minute=m).strftime("%Y-%m-%dT%H:%M:00Z")


def lsr_reports(tag):
    out = []
    g = json.load(open(f"{LIVE}iem_lsr_{tag}.geojson", encoding="utf-8"))
    for f in g.get("features", []):
        p = f["properties"]
        if p.get("typetext") != "HAIL": continue
        try: size = float(p.get("magf")); lat = float(p["lat"]); lon = float(p["lon"])
        except (TypeError, ValueError): continue
        out.append({"src": "LSR", "size": size, "lat": lat, "lon": lon, "time": p.get("valid", ""), "place": p.get("city", ""),
                    "county": p.get("county", ""), "phone_app": "mping" in (p.get("remark") or "").lower(), "qualifier": p.get("qualifier")})
    return out


def dedupe(reps):
    """SPC and the office's LSRs describe the same reports. Keep one per (rounded place, size)."""
    seen, out = set(), []
    for r in reps:
        key = (round(r["lat"], 2), round(r["lon"], 2), round(r["size"], 2))
        if key in seen: continue
        seen.add(key); out.append(r)
    return out


def med(v): return float(np.median(v)) if len(v) else None


def score(rows, key2="mesh_2km"):
    sev = [x for x in rows if x["size"] >= 1.0]
    err = [x[key2] - x["size"] for x in rows]
    return {"reports": len(rows), "reports_1in_plus": len(sev),
            "largest_report_in": max([x["size"] for x in rows], default=None),
            "inside_075_swath_point": sum(1 for x in rows if x["mesh_pt"] >= 0.745),
            "inside_075_swath_2km": sum(1 for x in rows if x["mesh_2km"] >= 0.745),
            "sev_with_radar_1in_point": sum(1 for x in sev if x["mesh_pt"] >= 0.995),
            "sev_with_radar_1in_2km": sum(1 for x in sev if x["mesh_2km"] >= 0.995),
            "sev_with_radar_1in_5km": sum(1 for x in sev if x["mesh_5km"] >= 0.995),
            "median_error_in_2km": None if not rows else round(med(err), 2),
            "p25_error_in": None if not rows else round(float(np.percentile(err, 25)), 2),
            "p75_error_in": None if not rows else round(float(np.percentile(err, 75)), 2),
            "share_within_half_inch_2km": None if not rows else round(sum(1 for e in err if abs(e) <= 0.5) / len(err), 3),
            "share_radar_lower_2km": None if not rows else round(sum(1 for e in err if e < -0.005) / len(err), 3),
            "share_radar_higher_2km": None if not rows else round(sum(1 for e in err if e > 0.005) / len(err), 3)}


def lookups(reps, g, per_inch):
    out = []
    for r in reps:
        rc = cell(r["lon"], r["lat"])
        out.append({**r, "mesh_pt": near_max(g, *rc, 0, per_inch), "mesh_2km": near_max(g, *rc, 2, per_inch), "mesh_5km": near_max(g, *rc, 5, per_inch)})
    return out


result = {"method": {"day_grid": "NOAA MESH_Max_1440min at 12Z, 0.01 degree cells, no smoothing",
                     "event_grid": "running largest of every 2-minute MESH frame inside the stored event window",
                     "match": "largest radar value within 2 cells (about 2 km) of the report point, because report points are rounded and often given as an offset from a town. Point and 5 km figures are given beside it.",
                     "reports": "NWS Local Storm Reports for the Fort Worth office (Iowa Environmental Mesonet) plus SPC daily hail reports, 12Z to 12Z, de-duplicated by rounded position and size",
                     "box": BOX, "pulled": "2026-12-30"}, "days": [], "events": []}
pool_day, pool_event, by_day = [], [], {}
for day, tag in DAYS:
    spc = [r for r in spc_reports(tag) if cell(r["lon"], r["lat"])]
    lsr = [r for r in lsr_reports(tag) if cell(r["lon"], r["lat"])]
    reps = dedupe(lsr + spc)
    rows = lookups(reps, daily[day], 254.0)
    d = {"day": day, "spc_in_box": len(spc), "lsr_in_box": len(lsr), "radar_day_max_in": round(float(daily[day].max()) / 254.0, 2), **score(rows)}
    result["days"].append(d)
    if day != "2022-05-12": pool_day += rows; by_day[day] = rows
    # event level: only the reports inside the stored event window, with 15 minutes of slack for estimated report times
    st = STORMS[day]; t = st["times_utc"]
    t0 = dt.datetime.fromisoformat(t[0].replace("Z", "+00:00")) - dt.timedelta(minutes=15)
    t1 = dt.datetime.fromisoformat(t[-1].replace("Z", "+00:00")) + dt.timedelta(minutes=15)
    inwin = []
    for r in reps:
        try: rt = dt.datetime.fromisoformat(r["time"].replace("Z", "+00:00"))
        except ValueError: continue
        if rt.tzinfo is None: rt = rt.replace(tzinfo=dt.timezone.utc)
        if t0 <= rt <= t1: inwin.append(r)
    erows = lookups(inwin, events[day], 25.4)
    result["events"].append({"day": day, "window_utc": [t[0], t[-1]], "reports_that_day": len(reps), "radar_event_max_in": round(float(events[day].max()) / 25.4, 2), **score(erows)})
    if day != "2022-05-12": pool_event += erows


def bands_table(pool):
    out = []
    for name, lo, hi in [("under 1.00", 0, 1.0), ("1.00 to 1.49", 1.0, 1.5), ("1.50 to 1.99", 1.5, 2.0), ("2.00 and larger", 2.0, 99)]:
        xs = [x for x in pool if lo <= x["size"] < hi]
        err = [x["mesh_2km"] - x["size"] for x in xs]
        out.append({"reported_band_in": name, "reports": len(xs),
                    "median_radar_in": None if not xs else round(med([x["mesh_2km"] for x in xs]), 2),
                    "median_error_in": None if not xs else round(med(err), 2),
                    "share_within_half_inch": None if not xs else round(sum(1 for e in err if abs(e) <= 0.5) / len(xs), 3),
                    "share_radar_lower": None if not xs else round(sum(1 for e in err if e < -0.005) / len(xs), 3)})
    return out


def bands_by_radar(pool, key):
    """The same pairs sorted by the radar estimate, which is how a user of the product meets them."""
    out = []
    for name, lo, hi in [("under 1.00", 0, 0.995), ("1.00 to 1.49", 0.995, 1.495), ("1.50 to 1.99", 1.495, 1.995), ("2.00 and larger", 1.995, 99)]:
        xs = [x for x in pool if lo <= x[key] < hi]
        out.append({"radar_band_in": name, "reports": len(xs), "median_report_in": round(med([x["size"] for x in xs]), 2),
                    "median_error_in": round(med([x[key] - x["size"] for x in xs]), 2)})
    return out


def grown(mask, k):
    """Cells within k cells of the mask, with the same round footprint near_max uses."""
    out = np.zeros_like(mask)
    for dr in range(-k, k + 1):
        for dc in range(-k, k + 1):
            if dr * dr + dc * dc > k * k: continue
            r0, r1 = max(0, dr), min(NY, NY + dr); c0, c1 = max(0, dc), min(NX, NX + dc)
            out[r0:r1, c0:c1] |= mask[r0 - dr:r1 - dr, c0 - dc:c1 - dc]
    return out


def corner_counts(pool_by_day):
    """Report points sit on 0.01 degree corners, so four cells touch each one. Count the swath hits for each choice."""
    hits, sev = [], []
    for a in (0, -1):
        for b in (0, -1):
            n = m = 0
            for day, rows in pool_by_day.items():
                g = daily[day] / 254.0
                for x in rows:
                    r = int(round((BOX[3] - x["lat"]) / D)) + a; c = int(round((x["lon"] - BOX[0]) / D)) + b
                    n += g[r, c] >= 0.745; m += x["size"] >= 1.0 and g[r, c] >= 0.995
            hits.append(int(n)); sev.append(int(m))
    return {"in_swath": [min(hits), max(hits)], "sev_1in": [min(sev), max(sev)]}


def controls(pool_by_day, pool):
    rng = np.random.default_rng(20261230)
    # 1. shuffle report sizes inside each day: the size pattern that appears with no real link
    sums = []
    for _ in range(500):
        sh = []
        for rows in pool_by_day.values():
            sizes = rng.permutation([x["size"] for x in rows])
            sh += [{**x, "size": float(z)} for x, z in zip(rows, sizes)]
        sums.append([b["median_error_in"] for b in bands_table(sh)])
    # 2. match each day's reports with the other three days' grids
    hit = n = 0
    for day, rows in pool_by_day.items():
        for other in pool_by_day:
            if other == day: continue
            for x in rows:
                n += 1; hit += near_max(daily[other], *cell(x["lon"], x["lat"]), 2, 254.0) >= 0.745
    err = [x["mesh_pt"] - x["size"] for x in pool]
    return {"shuffled_sizes_median_error_by_band_in": [round(float(v), 2) for v in np.mean(sums, axis=0)],
            "wrong_day_in_swath_2km": {"hits": int(hit), "pairs": n, "share": round(hit / n, 3)},
            "correlation_radar_2km_vs_report": round(float(np.corrcoef([x["mesh_2km"] for x in pool], [x["size"] for x in pool])[0, 1]), 2),
            "median_error_in_point": round(med(err), 2), "share_radar_lower_point": round(sum(1 for e in err if e < -0.005) / len(err), 3),
            "share_within_half_inch_point": round(sum(1 for e in err if abs(e) <= 0.5) / len(err), 3),
            "box_share_in_swath_2km": {d: round(float(grown(daily[d] / 254.0 >= 0.745, 2).mean()), 3) for d in pool_by_day},
            "any_of_four_touching_cells": corner_counts(pool_by_day),
            "phone_app_reports": sum(1 for x in pool if x.get("phone_app")),
            "qualifier_counts": {q: sum(1 for x in pool if str(x.get("qualifier")) == q) for q in sorted({str(x.get("qualifier")) for x in pool})},
            "by_radar_2km": bands_by_radar(pool, "mesh_2km"), "by_radar_point": bands_by_radar(pool, "mesh_pt")}


result["pooled_days"] = {"days": 4, **score(pool_day), "by_band": bands_table(pool_day)}
result["pooled_events"] = {"events": 4, **score(pool_event), "by_band": bands_table(pool_event)}
result["controls"] = controls(by_day, pool_day)
result["outside_stored_event"] = {e["day"]: e["reports_that_day"] - e["reports"] for e in result["events"]}
if ARGS.out: json.dump(result, open(ARGS.out, "w"), indent=1)
print(json.dumps(result, indent=1))
