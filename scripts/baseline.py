"""Stage 1: how good is NOAA already on 2025? Scores MESH, corrected MESH and ProbHail on the same reports.

Every number is conditional on hail having been reported: "if hail fell here, how big was it". A false alarm is a report
smaller than the size in question. Ranges resample whole storm days.

Usage: python scripts/baseline.py --radar out/mesh --probhail out/probhail --out out/stage1.json
"""
import argparse, json, os
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from dataset import BANDS, seconds, table

RADIUS_KM = {0: "own square", 1: "1 km", 2: "2 km", 5: "5 km"}


def curve(m): x = np.log1p(np.nan_to_num(m)); return np.stack([x, x * x], 1)


class CorrectedMesh:
    """One smooth curve per size, from MESH alone. The search distance is chosen inside the training years."""
    def fit(self, t):
        cv = list(GroupKFold(5).split(t["size"], groups=t["day"])); self.loss = {}
        for r in RADIUS_KM:
            x = curve(t[f"MESH_00.50|max{r}"]); self.loss[r] = float(np.mean([log_loss(t["size"][b] >= s, LogisticRegression().fit(x[a], t["size"][a] >= s).predict_proba(x[b])[:, 1], labels=[False, True]) for s in BANDS for a, b in cv]))
        self.r = min(self.loss, key=self.loss.get); x = curve(t[f"MESH_00.50|max{self.r}"])
        self.m = [LogisticRegression().fit(x, t["size"] >= s) for s in BANDS]; return self

    def predict(self, t):
        x = curve(t[f"MESH_00.50|max{self.r}"]); return np.minimum.accumulate(np.stack([m.predict_proba(x)[:, 1] for m in self.m], 1), 1)


def day_range(day, value, n=2000, seed=1):
    """Mean and 95% range of a per-report value, resampling whole storm days."""
    _, g = np.unique(day, return_inverse=True); s, c = np.bincount(g, value), np.bincount(g); k = np.random.default_rng(seed).integers(len(c), size=(n, len(c)))
    b = s[k].sum(1) / c[k].sum(1); return [round(float(v), 4) for v in (np.mean(value), *np.percentile(b, [2.5, 97.5]))]


def auc_gap(day, y, a, b, n=1000, seed=1):
    u, g = np.unique(day, return_inverse=True); at = [np.flatnonzero(g == i) for i in range(len(u))]; rng = np.random.default_rng(seed); d = []
    for _ in range(n):
        k = np.concatenate([at[i] for i in rng.integers(len(u), size=len(u))])
        if 0 < y[k].sum() < len(k): d.append(roc_auc_score(y[k], a[k]) - roc_auc_score(y[k], b[k]))
    return [round(float(v), 3) for v in (roc_auc_score(y, a) - roc_auc_score(y, b), *np.percentile(d, [2.5, 97.5]))]


def yes_no(y, p):
    h, f, m = (y & p).sum(), (~y & p).sum(), (y & ~p).sum()
    return {"hit_rate": round(float(h / max(1, h + m)), 3), "false_alarm_share": round(float(f / max(1, h + f)), 3), "csi": round(float(h / max(1, h + f + m)), 3)}


def reliability(y, p, edges=np.linspace(0, 1, 11)):
    g = np.clip(np.digitize(p, edges) - 1, 0, 9); return [[int((g == k).sum()), round(float(p[g == k].mean()), 3), round(float(y[g == k].mean()), 3)] for k in range(10) if (g == k).any()]


def compare(t, probs, constant):
    """probs: name -> (n, 3) chances. constant: training rates, the guess that ignores radar."""
    out = {}
    for j, s in enumerate(BANDS):
        y = t["size"] >= s; o = {"reports": len(y), "share": round(float(y.mean()), 3), "constant_brier": round(float(np.mean((constant[j] - y) ** 2)), 4)}
        for name, p in probs.items():
            e = (p[:, j] - y) ** 2
            o[name] = {"brier": round(float(e.mean()), 4), "gain_over_constant": day_range(t["day"], (constant[j] - y) ** 2 - e), "auc": round(float(roc_auc_score(y, p[:, j])), 3), "reliability": reliability(y, p[:, j]), "yes_no_at_half": yes_no(y, p[:, j] >= .5)}
        for r in (0, 2):
            m = t[f"MESH_00.50|max{r}"]; o[f"mesh_as_published_{RADIUS_KM[r]}"] = {**yes_no(y, m >= s * 25.4 - .13), "auc": round(float(roc_auc_score(y, np.nan_to_num(m))), 3), "brier": round(float(np.mean(((m >= s * 25.4 - .13) - y.astype(float)) ** 2)), 4)}
        out[f"{s:g}in"] = o
    return out


def probhail(folder, t):
    """Highest ProbHail near the report during the storm's passage. No storm nearby counts as 0. NaN: day not fetched."""
    v = np.full(len(t["size"]), np.nan); v3 = np.zeros(len(v), bool)
    for day in np.unique(t["day"]):
        path = os.path.join(folder, f"{day}.npz")
        if not os.path.exists(path): continue
        z = np.load(path); at = {e: i for i, e in enumerate(z["event_id"])}; tm = seconds(z["times"]); b = seconds(z["begin_utc"]); ph = z["probhail"]
        for i in np.flatnonzero(t["day"] == day):
            k = at[t["event_id"][i]]; rel = (tm - b[k]) / 60; s, e = (t["start"][i], t["end"][i]) if t["found"][i] else (-10, 10)
            q = ph[k][(rel >= max(s, -60) - 1) & (rel <= min(e, 30) + 1)]; v[i] = np.nanmax(q) if np.isfinite(q).any() else 0; v3[i] = "ProbSevere 3.0" in z["product"]
    return v / 100, v3


def score_probhail(t, p, base):
    """At 1 in only, on the same reports. Recalibrated ProbHail learns its curve from the other 2025 days, which helps it."""
    y = t["size"] >= 1; out = {"reports": len(y), "days": len(np.unique(t["day"])), "smaller_than_1in": int((~y).sum())}; x = np.stack([p, p * p], 1); r = np.zeros(len(y))
    for a, b in GroupKFold(min(10, out["days"])).split(x, groups=t["day"]): r[b] = LogisticRegression().fit(x[a], y[a]).predict_proba(x[b])[:, 1]
    out.update(auc_probhail=round(float(roc_auc_score(y, p)), 3), auc_ours=round(float(roc_auc_score(y, base)), 3), auc_gap_ours_minus_probhail=auc_gap(t["day"], y, base, p),
               brier_probhail_raw=round(float(np.mean((p - y) ** 2)), 4), brier_probhail_recalibrated=round(float(np.mean((r - y) ** 2)), 4), brier_ours=round(float(np.mean((base - y) ** 2)), 4),
               gain_ours_over_recalibrated_probhail=day_range(t["day"], (r - y) ** 2 - (base - y) ** 2)); return out


def take(t, k): return {c: v[k] for c, v in t.items()}


def dfw(t): return (t["lon"] >= -98.2) & (t["lon"] < -95.9) & (t["lat"] > 31.9) & (t["lat"] <= 33.7)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--radar", required=True); p.add_argument("--probhail"); p.add_argument("--out", required=True); a = p.parse_args()
    t = table(a.radar); year = np.array([int(d[:4]) for d in t["day"]])
    if (year > 2025).any(): raise SystemExit("2026 is the locked test set")
    tr, te = take(t, year < 2025), take(t, year == 2025); base = CorrectedMesh().fit(tr); q = base.predict(te); const = [float((tr["size"] >= s).mean()) for s in BANDS]
    res = {"train": {"reports": len(tr["size"]), "days": len(np.unique(tr["day"]))}, "test_2025": {"reports": len(te["size"]), "days": len(np.unique(te["day"]))},
           "no_mesh_near_report": round(float(1 - te["found"].mean()), 4), "passage_cut_by_window": round(float(te["edge"].mean()), 4), "train_share_at_size": [round(c, 3) for c in const],
           "corrected_mesh_radius": RADIUS_KM[base.r], "cv_loss_by_radius": base.loss, "all_2025": compare(te, {"corrected_mesh": q}, const)}
    k = dfw(te); res["dfw_2025"] = {"reports": int(k.sum()), "days": len(np.unique(te["day"][k]))}
    if k.sum() >= 50: res["dfw_2025"].update(compare(take(te, k), {"corrected_mesh": q[k]}, const))
    if a.probhail:
        ph, v3 = probhail(a.probhail, te); ok = np.isfinite(ph)
        for name, k in (("probhail_v2_days", ok & ~v3), ("probhail_v3_days", ok & v3)):
            if k.sum() > 50: res[name] = score_probhail(take(te, k), ph[k], q[k, 0])
    json.dump(res, open(a.out, "w"), indent=1); print(json.dumps(res))


if __name__ == "__main__": main()
