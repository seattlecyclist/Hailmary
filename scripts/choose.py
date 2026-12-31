"""Choose the model inside the training years, and see whether more storm days still help. 2025 is never read here.

Every candidate predicts storm days it was not trained on (5 folds of whole days). The one with the lowest log loss wins.

Usage: python scripts/choose.py --radar out/stage1,out/more_train --environment out/environment.npz,out/environment_more.npz --out out/choose.json
"""
import argparse, json, warnings
import lightgbm as lgb, numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer, StandardScaler
from baseline import CorrectedMesh, day_range, dfw, take
from dataset import BANDS, tables
from fetch_features import CORE
from model import FIXED, LEVELS, add_environment, inputs, logit


# The first model did best with its smallest trees, so the search moves to smaller ones. That came from the training folds.
SETTINGS = [dict(num_leaves=n, min_child_samples=m, n_estimators=e) for n, m, e in ((4, 100, 150), (4, 100, 300), (7, 100, 100), (7, 100, 150), (7, 400, 150), (15, 200, 100))]


def order(p): return np.minimum.accumulate(p, 1)


def trees(tr, te, only, s):
    x, names = inputs(tr); z, _ = inputs(te); k = [i for i, n in enumerate(names) if only(n)]
    return np.stack([lgb.LGBMClassifier(**FIXED, **s).fit(x[:, k], tr["size"] >= b).predict_proba(z[:, k])[:, 1] for b in BANDS], 1)


def smooth(tr, te, only):
    """Plain logistic regression on every input, evened out. A check on whether trees are needed at all."""
    x, names = inputs(tr); z, _ = inputs(te); k = [i for i, n in enumerate(names) if only(n)]
    f = lambda: make_pipeline(QuantileTransformer(n_quantiles=200, output_distribution="normal", random_state=1), StandardScaler(), LogisticRegression(C=.01, max_iter=2000))
    return np.stack([f().fit(np.nan_to_num(x[:, k]), tr["size"] >= b).predict_proba(np.nan_to_num(z[:, k]))[:, 1] for b in BANDS], 1)


warnings.filterwarnings("ignore", category=FutureWarning)
RADAR, ALL, MESH_ENV = (lambda n: not n.startswith("env|")), (lambda n: True), (lambda n: n.startswith(("env|", "MESH")))


def parts(tr, te, s):
    """Every building block, trained on tr and predicting te."""
    return {"corrected_mesh": CorrectedMesh().fit(tr).predict(te), "trees_radar": trees(tr, te, RADAR, s), "trees_all": trees(tr, te, ALL, s), "trees_mesh_environment": trees(tr, te, MESH_ENV, s), "smooth_all": smooth(tr, te, ALL)}


def mix(*p): m = np.mean([logit(q.ravel()).reshape(q.shape) for q in p], 0); return 1 / (1 + np.exp(-m))


CANDIDATES = {"trees_radar": ("trees_radar",), "trees_all": ("trees_all",), "trees_mesh_environment": ("trees_mesh_environment",), "smooth_all": ("smooth_all",), "blend_trees_smooth": ("trees_all", "smooth_all")}


def losses(t, p): return [round(float(log_loss(t["size"] >= b, np.clip(p[:, j], 1e-4, 1 - 1e-4))), 5) for j, b in enumerate(BANDS)]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--radar", required=True); p.add_argument("--environment", required=True); p.add_argument("--out", required=True); p.add_argument("--quick", action="store_true"); a = p.parse_args()
    t = tables(a.radar, CORE, LEVELS); t = take(t, np.array([d < "2025" for d in t["day"]])); t = add_environment(t, a.environment); n = len(t["size"])
    folds = list(GroupKFold(5, shuffle=True, random_state=7).split(t["size"], groups=t["day"])); y = np.stack([t["size"] >= b for b in BANDS], 1)

    tune = []
    for s in SETTINGS[:1] if a.quick else SETTINGS:
        oof = np.zeros((n, 3))
        for i, j in folds: oof[j] = trees(take(t, i), take(t, j), ALL, s)
        tune.append((float(np.mean(losses(t, oof))), s))
    s = min(tune, key=lambda v: v[0])[1]; pred = {}
    for i, j in folds:
        for k, v in parts(take(t, i), take(t, j), s).items(): pred.setdefault(k, np.zeros((n, 3)))[j] = v
    out = {"reports": n, "days": len(np.unique(t["day"])), "settings": s, "tuning": tune, "candidates": {}}
    err = lambda q: (q - y) ** 2; base = pred["corrected_mesh"]; best = {}
    for name, use in {"corrected_mesh": ("corrected_mesh",), **CANDIDATES}.items():
        q = order(mix(*[pred[u] for u in use])); best[name] = q
        out["candidates"][name] = {"log_loss": losses(t, q), "mean_log_loss": round(float(np.mean(losses(t, q))), 5), "auc": [round(float(roc_auc_score(y[:, j], q[:, j])), 3) for j in range(3)],
                                   "gain_over_corrected_mesh": {f"{b:g}in": day_range(t["day"], err(base)[:, j] - err(q)[:, j]) for j, b in enumerate(BANDS)}}
    win = min(CANDIDATES, key=lambda c: out["candidates"][c]["mean_log_loss"]); out["winner"] = win

    out["more_days"] = []                       # learning curve: same held-out days, fewer training days
    for share in (.25, .5, .75, 1):
        q = np.zeros((n, 3)); m = np.zeros((n, 3))
        for f, (i, j) in enumerate(folds):
            d = np.unique(t["day"][i]); keep = np.random.default_rng(f).permutation(d)[:max(5, int(round(share * len(d))))]; i = i[np.isin(t["day"][i], keep)]
            b = parts(take(t, i), take(t, j), s) if len(CANDIDATES[win]) > 1 else {win: parts(take(t, i), take(t, j), s)[win]}
            q[j] = order(mix(*[b[u] for u in CANDIDATES[win]])); m[j] = CorrectedMesh().fit(take(t, i)).predict(take(t, j))
        out["more_days"].append({"share": share, "training_days": int(round(share * out["days"] * .8)), "model": float(np.mean(losses(t, q))), "corrected_mesh": float(np.mean(losses(t, m)))})

    k = np.flatnonzero(dfw(t) & np.array([d[:7] == "2023-06" for d in t["day"]])); k = k[np.argsort(-t["size"][k])[:8]]      # known hard cases, each predicted by a model that never saw its day
    out["hard_cases_june_2023_dfw"] = [{"day": str(t["day"][i]), "lat": float(t["lat"][i]), "lon": float(t["lon"][i]), "reported_in": float(t["size"][i]), "mesh_square_in": round(float(t["MESH_00.50|max0"][i]) / 25.4, 2),
                                        "mesh_5km_in": round(float(t["MESH_00.50|max5"][i]) / 25.4, 2), "model": best[win][i].round(3).tolist(), "corrected_mesh": base[i].round(3).tolist()} for i in k]
    json.dump(out, open(a.out, "w"), indent=1); print(json.dumps(out))


if __name__ == "__main__": main()
