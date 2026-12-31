"""Turn fetched pieces into one row per report, using the storm's own passage over the square rather than the report time."""
import glob, os
import numpy as np
from fetch_features import RADII, summarise

BANDS = (1.0, 1.5, 2.0)          # inches; the model gives the chance of each size or larger


def passage(minute, mesh, gap=10):
    """(first, last) index of the unbroken run of MESH above zero nearest the report, joining gaps of up to `gap` minutes.
    minute: minutes from the report. mesh: largest MESH within about 2 km. None if MESH never rose above zero.
    The report only chooses which passage. On a map square, every passage gets its own estimate."""
    on = np.flatnonzero(np.nan_to_num(mesh) > 0)
    if not len(on): return None
    runs = np.split(on, np.flatnonzero(np.diff(minute[on]) > gap) + 1)
    away = lambda r: max(minute[r[0]], -minute[r[-1]], 0)
    r = min(runs, key=away); return int(r[0]), int(r[-1])


def pieces(folder, field):
    return {os.path.basename(p)[:10]: p for p in sorted(glob.glob(os.path.join(folder, f"????-??-??_{field}.npz")))}


def seconds(ts): return np.array(ts, "datetime64[us]").astype("int64") / 1e6


def join(tables): return {k: np.concatenate([t[k] for t in tables]) for k in tables[0]}


def tables(folders, *a, **k):
    """table() over several comma-separated folders. No storm day may appear twice."""
    ts = [table(f, *a, **k) for f in folders.split(",")]; days = [d for t in ts for d in np.unique(t["day"])]
    if len(days) != len(set(days)): raise ValueError("a storm day is in two folders")
    return join(ts)


def table(folder, fields=("MESH_00.50",), levels={"MESH_00.50": (12.7, 25.4, 38.1, 50.8)}):
    """dict of columns. MESH decides the passage, so it must be fetched. Reports whose MESH was never above zero stay in,
    with found = False and zeros: radar saw no hail there, and dropping them would flatter every method."""
    idx = {f: pieces(folder, f) for f in dict.fromkeys(("MESH_00.50",) + tuple(fields))}; rows = []
    for day, path in idx["MESH_00.50"].items():
        if any(day not in idx[f] for f in idx): continue
        z = {f: dict(np.load(idx[f][day])) for f in idx}; m = z["MESH_00.50"]; t0 = seconds(m["begin_utc"]); tm = seconds(m["times"])
        for f in z:
            if not np.array_equal(z[f]["event_id"], m["event_id"]): raise ValueError(f"{day} {f}: reports differ")
        for i in range(len(t0)):
            rel = (tm - t0[i]) / 60; near = (rel >= -m["window_min"][0]) & (rel <= m["window_min"][1]); s = m["series"][i][near]; rel = rel[near]
            run = passage(rel, s[:, 2]); row = dict(day=day, event_id=str(m["event_id"][i]), size=float(m["size_in"][i]), lat=float(m["lat"][i]), lon=float(m["lon"][i]),
                       found=run is not None, covered=bool(np.isfinite(s[:, 0]).any()), start=rel[run[0]] if run else np.nan, end=rel[run[1]] if run else np.nan)
            a, b = (t0[i] + 60 * (row["start"] - 1), t0[i] + 60 * (row["end"] + 1)) if run else (0, -1)
            row["edge"] = bool(run and (row["start"] < 6 - m["window_min"][0] or row["end"] > m["window_min"][1] - 6))
            for f in fields:
                tf = seconds(z[f]["times"]); k = (tf >= a) & (tf <= b); lv = levels.get(f, ())
                if run: top, held = summarise(tf[k] - t0[i], z[f]["series"][i][k], levels=lv)
                else: top, held = np.zeros(len(RADII)), np.zeros((len(lv), len(RADII)))
                for r, v in zip(RADII, top): row[f"{f}|max{r}"] = v
                for l, h in zip(lv, held):
                    for r, v in zip(RADII, h): row[f"{f}|min>={l:g}|{r}"] = v
            rows.append(row)
    return {k: np.array([r[k] for r in rows]) for k in rows[0]}
