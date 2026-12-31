"""Stage 2: gradient-boosted trees on the ten radar fields, against corrected MESH, scored on 2025.

Settings and calibration come from the training years only (folds of whole storm days), so 2025 is used once, for the
go or stop decision. Place, county and report source are never inputs. The rule: go only if the model beats corrected
MESH, with a 95% range above zero when storm days are resampled.

Usage: python scripts/model.py --radar out/stage1 --probhail out/probhail --out out/stage2.json
"""
import argparse, json
import lightgbm as lgb, numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import GroupKFold
from baseline import CorrectedMesh, compare, day_range, dfw, probhail, score_probhail, take
from dataset import BANDS, table
from fetch_features import CORE

# Levels for "minutes at or above": hail sizes for MESH (mm), and round numbers across the usual range of the others.
LEVELS = {"MESH_00.50": (12.7, 25.4, 38.1, 50.8), "POSH_00.50": (50, 90), "VIL_00.50": (40, 60), "VIL_Density_00.50": (3, 4), "EchoTop_50_00.50": (9, 12),
          "EchoTop_60_00.50": (6, 9), "H50_Above_-20C_00.50": (2, 5), "H60_Above_-20C_00.50": (1, 3), "H50_Above_0C_00.50": (5, 8), "H60_Above_0C_00.50": (3, 6)}
SETTINGS = [dict(num_leaves=n, min_child_samples=m, n_estimators=e) for n, m in ((7, 100), (15, 200), (31, 200)) for e in (150, 400)]
FIXED = dict(learning_rate=.03, subsample=.7, subsample_freq=1, colsample_bytree=.4, reg_lambda=5, verbose=-1, random_state=1, deterministic=True, force_row_wise=True, n_jobs=1)  # one thread: spinning threads crawl on a busy machine


def inputs(t):
    names = [c for c in t if "|" in c]; return np.stack([t[c] for c in names] + [np.nan_to_num(t["end"] - t["start"])], 1), names + ["passage_minutes"]


def logit(p): p = np.clip(p, 1e-4, 1 - 1e-4); return np.log(p / (1 - p))[:, None]


class Trees:
    def fit(self, t, settings=SETTINGS):
        x, self.names = inputs(t); cv = list(GroupKFold(5).split(x, groups=t["day"])); self.cv = []; keep = None
        for s in settings:
            oof = np.zeros((len(x), 3))
            for a, b in cv:
                for j, size in enumerate(BANDS): oof[b, j] = lgb.LGBMClassifier(**FIXED, **s).fit(x[a], t["size"][a] >= size).predict_proba(x[b])[:, 1]
            loss = float(np.mean([log_loss(t["size"] >= size, oof[:, j]) for j, size in enumerate(BANDS)])); self.cv.append([s, round(loss, 5)])
            if keep is None or loss < keep[0]: keep = loss, s, oof
        _, self.settings, oof = keep
        self.cal = [LogisticRegression().fit(logit(oof[:, j]), t["size"] >= size) for j, size in enumerate(BANDS)]
        self.m = [lgb.LGBMClassifier(**FIXED, **self.settings).fit(x, t["size"] >= size) for size in BANDS]; return self

    def predict(self, t):
        x, names = inputs(t)
        if names != self.names: raise ValueError("inputs differ from training")
        return np.minimum.accumulate(np.stack([c.predict_proba(logit(m.predict_proba(x)[:, 1]))[:, 1] for m, c in zip(self.m, self.cal)], 1), 1)

    def used(self, top=15):
        g = sum(m.booster_.feature_importance("gain") / m.booster_.feature_importance("gain").sum() for m in self.m) / 3; return [[self.names[i], round(float(g[i]), 3)] for i in np.argsort(-g)[:top]]


def gain(t, a, b):
    """How much lower a's squared error is than b's, per size, with a range from resampling storm days. Above zero: a is better."""
    return {f"{s:g}in": day_range(t["day"], (b[:, j] - (t["size"] >= s)) ** 2 - (a[:, j] - (t["size"] >= s)) ** 2) for j, s in enumerate(BANDS)}


def add_environment(t, path):
    at = {}
    for p in path.split(","): z = np.load(p); names = z["names"]; at.update(zip(z["event_id"], z["values"]))
    v = np.stack([at[e] for e in t["event_id"]]); return {**t, **{f"env|{n}": v[:, i] for i, n in enumerate(names)}}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--radar", required=True); p.add_argument("--probhail"); p.add_argument("--environment", help="also try the weather-model inputs"); p.add_argument("--out", required=True)
    p.add_argument("--quick", action="store_true", help="one setting only, to check that everything runs"); a = p.parse_args()
    t = table(a.radar, CORE, LEVELS); year = np.array([int(d[:4]) for d in t["day"]])
    if (year > 2025).any(): raise SystemExit("2026 is the locked test set")
    tr, te = take(t, year < 2025), take(t, year == 2025); const = [float((tr["size"] >= s).mean()) for s in BANDS]
    base = CorrectedMesh().fit(tr); model = Trees().fit(tr, SETTINGS[:1] if a.quick else SETTINGS); q, r = base.predict(te), model.predict(te)
    fake = dict(tr); rng = np.random.default_rng(1); fake["size"] = tr["size"].copy()
    for d in np.unique(tr["day"]): k = tr["day"] == d; fake["size"][k] = rng.permutation(tr["size"][k])
    sh = Trees().fit(fake, [model.settings]).predict(te); g = gain(te, r, q); k = dfw(te)
    res = {"train": [len(tr["size"]), len(np.unique(tr["day"]))], "test_2025": [len(te["size"]), len(np.unique(te["day"]))], "settings": model.settings, "cv": model.cv, "corrected_mesh_radius": base.r,
           "gain_over_corrected_mesh": g, "go": {s: v[1] > 0 for s, v in g.items()}, "control_shuffled_sizes_gain_over_corrected_mesh": gain(te, sh, q),
           "dfw": {"reports": int(k.sum()), "days": len(np.unique(te["day"][k])), "gain_over_corrected_mesh": gain(take(te, k), r[k], q[k]) if k.sum() else None},
           "all_2025": compare(te, {"model": r, "corrected_mesh": q}, const), "most_used_inputs": model.used()}
    if a.probhail:
        ph, v3 = probhail(a.probhail, te); ok = np.isfinite(ph)
        for name, w in (("probhail_v2_days", ok & ~v3), ("probhail_v3_days", ok & v3)):
            if w.sum() > 50: res[name] = {"model": score_probhail(take(te, w), ph[w], r[w, 0]), "corrected_mesh": score_probhail(take(te, w), ph[w], q[w, 0])}
    if a.environment:       # chosen by the training folds; the 2025 figures then say whether the choice held up
        tr2, te2 = add_environment(tr, a.environment), add_environment(te, a.environment); m2 = Trees().fit(tr2, SETTINGS[:1] if a.quick else SETTINGS); r2 = m2.predict(te2)
        res["with_environment"] = {"cv_best": min(c[1] for c in m2.cv), "cv_best_radar_only": min(c[1] for c in model.cv), "settings": m2.settings, "gain_over_radar_only": gain(te, r2, r), "gain_over_corrected_mesh": gain(te, r2, q),
                                   "dfw_gain_over_corrected_mesh": gain(take(te, k), r2[k], q[k]) if k.sum() else None, "all_2025": compare(te, {"model": r2}, const), "most_used_inputs": m2.used()}
        if a.probhail:
            for name, w in (("probhail_v2_days", ok & ~v3), ("probhail_v3_days", ok & v3)):
                if w.sum() > 50: res["with_environment"][name] = score_probhail(take(te, w), ph[w], r2[w, 0])
    json.dump(res, open(a.out, "w"), indent=1); print(json.dumps(res))


if __name__ == "__main__": main()
