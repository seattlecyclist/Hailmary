"""Go or stop on 2025, then freeze, then the one-time 2026 test. docs/test_plan.md says how each number is judged.

  python scripts/final.py go     --choice out/choose.json --radar <train folders and 2025> --environment <files> --probhail out/probhail --out out/go.json
  python scripts/final.py freeze --choice out/choose.json --radar ... --environment ... --model out/frozen.joblib --out out/freeze.json
  python scripts/final.py test   --model out/frozen.joblib --sha256 <from freeze> --radar out/test2026 --environment out/environment_2026.npz --probhail out/probhail2026 \\
                                 --wrong-day out/wrong_day --wrong-environment out/environment_2026.npz --out out/test2026.json

test refuses to run without the frozen file's hash, or if its output already exists.
"""
import argparse, hashlib, json, os, sys, warnings
import joblib, lightgbm as lgb, numpy as np
from sklearn.linear_model import LogisticRegression
from baseline import CorrectedMesh, compare, day_range, dfw, probhail, score_probhail, take
from choose import ALL, CANDIDATES, MESH_ENV, RADAR, mix, order
from dataset import BANDS, tables
from fetch_features import CORE
from model import FIXED, LEVELS, add_environment, gain, inputs, logit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer, StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)
ONLY = {"trees_radar": RADAR, "trees_all": ALL, "trees_mesh_environment": MESH_ENV, "smooth_all": ALL}
REGIONS = (("south_central", lambda la, lo: (la < 37) & (lo >= -105) & (lo < -90)), ("north_central", lambda la, lo: (la >= 37) & (lo >= -105) & (lo < -90)), ("east", lambda la, lo: lo >= -90), ("west", lambda la, lo: lo < -105))


class Final:
    """The chosen candidate, trained once. predict() gives the chance of 1, 1.5 and 2 in or larger, if hail fell there."""
    def fit(self, t, winner, settings):
        x, self.names = inputs(t); self.winner, self.parts, self.shift = winner, [], None
        for part in CANDIDATES[winner]:
            k = [i for i, n in enumerate(self.names) if ONLY[part](n)]; m = []
            for b in BANDS:
                f = lgb.LGBMClassifier(**FIXED, **settings) if part.startswith("trees") else make_pipeline(QuantileTransformer(n_quantiles=200, output_distribution="normal", random_state=1), StandardScaler(), LogisticRegression(C=.01, max_iter=2000))
                m.append(f.fit(x[:, k] if part.startswith("trees") else np.nan_to_num(x[:, k]), t["size"] >= b))
            self.parts.append((part, k, m))
        return self

    def raw(self, t):
        x, names = inputs(t)
        if names != self.names: raise ValueError("inputs differ from training")
        return order(mix(*[np.stack([f.predict_proba(x[:, k] if part.startswith("trees") else np.nan_to_num(x[:, k]))[:, 1] for f in m], 1) for part, k, m in self.parts]))

    def predict(self, t): return adjust(self.raw(t), self.shift)


def calibrate(p, t): return [LogisticRegression().fit(logit(p[:, j]), t["size"] >= b) for j, b in enumerate(BANDS)]
def adjust(p, c): return p if c is None else order(np.stack([m.predict_proba(logit(p[:, j]))[:, 1] for j, m in enumerate(c)], 1))
def sha(path): return hashlib.sha256(open(path, "rb").read()).hexdigest()


def load(a, year):
    t = tables(a.radar, CORE, LEVELS); t = take(t, np.array([year(int(d[:4])) for d in t["day"]])); return add_environment(t, a.environment)


def versus_probhail(t, folder, p, q):
    ph, v3 = probhail(folder, t); ok = np.isfinite(ph); out = {}
    for name, w in (("before_version_3", ok & ~v3), ("version_3", ok & v3)):
        if w.sum() > 50: out[name] = {"model": score_probhail(take(t, w), ph[w], p[w, 0]), "corrected_mesh": score_probhail(take(t, w), ph[w], q[w, 0])}
    return out


def published(t, p):
    """Gain over MESH read as a plain yes or no in the report's own square, and within about 2 km."""
    out = {}
    for r in (0, 2):
        yes = np.stack([t[f"MESH_00.50|max{r}"] >= b * 25.4 - .13 for b in BANDS], 1).astype(float); out[f"radius_{r}"] = gain(t, p, yes)
    return out


def worst_calibration(t, p, least=50):
    """Largest gap between stated chance and what happened, over ten equal-width groups per size with enough reports."""
    out = {}
    for j, b in enumerate(BANDS):
        y = t["size"] >= b; g = np.minimum((p[:, j] * 10).astype(int), 9); gaps = [[int((g == k).sum()), round(float(p[g == k, j].mean()), 3), round(float(y[g == k].mean()), 3)] for k in range(10) if (g == k).sum() >= least]
        out[f"{b:g}in"] = {"groups": gaps, "worst_gap": round(max(abs(u - v) for _, u, v in gaps), 3)}
    return out


def report(t, p, q, const):
    k = dfw(t); per = {}
    for d in np.unique(t["day"]): w = t["day"] == d; per[str(d)] = [int(w.sum())] + [round(float(np.mean((q[w, j] - (t["size"][w] >= b)) ** 2 - (p[w, j] - (t["size"][w] >= b)) ** 2)), 4) for j, b in enumerate(BANDS)]
    out = {"reports": len(t["size"]), "days": len(per), "all": compare(t, {"model": p, "corrected_mesh": q}, const), "gain_over_corrected_mesh": gain(t, p, q), "gain_over_published_mesh": published(t, p), "calibration": worst_calibration(t, p), "calibration_corrected_mesh": worst_calibration(t, q),
           "dfw": {"reports": int(k.sum()), "days": len(np.unique(t["day"][k])), "at_least_2in": int((t["size"][k] >= 2).sum()), "gain_over_corrected_mesh": gain(take(t, k), p[k], q[k])}, "regions": {}, "by_day": per}
    for name, f in REGIONS:
        w = f(t["lat"], t["lon"]);
        if w.sum() >= 50: out["regions"][name] = {"reports": int(w.sum()), "days": len(np.unique(t["day"][w])), "gain_over_corrected_mesh": gain(take(t, w), p[w], q[w])}
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); p.add_argument("step", choices=("go", "freeze", "test"))
    for k in ("choice", "radar", "environment", "probhail", "model", "sha256", "wrong-day", "wrong-environment", "out"): p.add_argument("--" + k)
    a = p.parse_args()
    if a.step == "test":
        if os.path.exists(a.out): raise SystemExit("the 2026 test has already been run")
        if sha(a.model) != a.sha256: raise SystemExit("this is not the frozen model")
        z = joblib.load(a.model); t = load(a, lambda y: y == 2026); head = t["day"] != "2026-04-25"; q0, p0 = adjust(z["base"].predict(t), z["base_shift"]), z["model"].predict(t)
        h, p1, q1 = take(t, head), p0[head], q0[head]; res = {"model_sha256": a.sha256, "headline": report(h, p1, q1, z["rates"]), "with_april_25": {"reports": len(t["size"]), "gain_over_corrected_mesh": gain(t, p0, q0)}}
        if a.probhail: res["probhail"] = versus_probhail(h, a.probhail, p1, q1)
        res["control_shuffled_training_sizes"] = gain(h, adjust(z["shuffled"].raw(h), z["shuffled_shift"]), q1)
        if a.wrong_day:
            w = add_environment(tables(a.wrong_day, CORE, LEVELS), a.wrong_environment); at = {e: i for i, e in enumerate(t["event_id"])}; i = np.array([at[e] for e in w["event_id"]]); same = take(t, i)
            res["control_wrong_day"] = {"reports": len(i), "right_day": gain(same, p0[i], np.tile(z["rates"], (len(i), 1))), "wrong_day": gain({**same, "size": same["size"]}, z["model"].predict(w), np.tile(z["rates"], (len(i), 1)))}
        g, d = res["headline"]["gain_over_corrected_mesh"], res["headline"]["dfw"]["gain_over_corrected_mesh"]; c = res["headline"]["calibration"]
        res["pass_marks"] = {"1_beats_corrected_mesh_at_1in_and_2in": g["1in"][1] > 0 and g["2in"][1] > 0, "2_no_worse_in_dfw": d["1in"][0] >= 0 and d["2in"][0] >= 0, "3_chances_within_10_points": all(v["worst_gap"] <= .10 for v in c.values()),
                             "also_beats_published_mesh": all(v[1] > 0 for r in res["headline"]["gain_over_published_mesh"].values() for v in r.values()),
                             "also_beats_probhail": all(v["model"]["gain_ours_over_recalibrated_probhail"][1] > 0 for v in res["probhail"].values()) if a.probhail else None}
    else:
        c = json.load(open(a.choice)); t = load(a, lambda y: y <= 2025); new = np.array([d >= "2025" for d in t["day"]]); tr, te = take(t, ~new), take(t, new); rates = np.array([(tr["size"] >= b).mean() for b in BANDS])
        base, m = CorrectedMesh().fit(tr), Final().fit(tr, c["winner"], c["settings"]); q, r = base.predict(te), m.raw(te)
        if a.step == "go":
            res = {"winner": c["winner"], "train": [len(tr["size"]), len(np.unique(tr["day"]))], **report(te, r, q, rates)}
            if a.probhail: res["probhail"] = versus_probhail(te, a.probhail, r, q)
            res["go"] = all(res["gain_over_corrected_mesh"][s][1] > 0 for s in ("1in", "2in"))
        else:
            fake = {**tr, "size": tr["size"].copy()}; rng = np.random.default_rng(1)
            for d in np.unique(tr["day"]): k = tr["day"] == d; fake["size"][k] = rng.permutation(tr["size"][k])
            s = Final().fit(fake, c["winner"], c["settings"]); m.shift = calibrate(r, te)
            joblib.dump({"model": m, "base": base, "base_shift": calibrate(q, te), "shuffled": s, "shuffled_shift": calibrate(s.raw(te), te), "rates": np.array([(t["size"] >= b).mean() for b in BANDS])}, a.model)
            res = {"sha256": sha(a.model), "winner": c["winner"], "settings": c["settings"], "train": [len(tr["size"]), len(np.unique(tr["day"]))], "calibrated_on_2025": [len(te["size"]), len(np.unique(te["day"]))]}
    json.dump(res, open(a.out, "w"), indent=1); print(json.dumps(res))


if __name__ == "__main__": main()
