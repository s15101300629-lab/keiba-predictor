"""項目の並べ方（影響度）を、2024〜2026年の予測に使うデータを見ないで決める（2026-12-09）。
2022年までで学習し、2023年の行で TreeSHAP の平均の絶対値の大きい順に並べる → data/ml/feature_rank_2023.json
"""
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "ml"))
from train import PARAMS  # noqa: E402

d = np.load(ROOT / "data/ml/cache/dataset.npz"); names = [str(x) for x in d["features"]]
date = d["date"].astype(str); year = np.array([s[:4] for s in date]); keep = date < "2026-11-21"
X, y = d["X"], d["label"].astype(float)
tr = keep & (year < "2023"); te = keep & (year == "2023")
vd = keep & (year == "2022"); fit = keep & (year < "2022")
dfit = lgb.Dataset(X[fit], y[fit])
b = lgb.train(dict(PARAMS, seed=1), dfit, 6000, valid_sets=[lgb.Dataset(X[vd], y[vd], reference=dfit)], callbacks=[lgb.early_stopping(100, verbose=False)])
r = max(b.best_iteration, 50)
m = lgb.train(dict(PARAMS, seed=1), lgb.Dataset(X[tr], y[tr]), r)
shap = np.abs(m.predict(X[te][::2], pred_contrib=True)[:, :-1]).mean(axis=0)
order = np.argsort(-shap)
out = {"rounds": r, "ranked": [{"feature": names[i], "shap_share": float(shap[i] / shap.sum())} for i in order]}
json.dump(out, open(ROOT / "data/ml/feature_rank_2023.json", "w"), ensure_ascii=False, indent=1)
print("rounds", r, "top100 share", round(float(shap[order[:100]].sum() / shap.sum()), 3), "top150", round(float(shap[order[:150]].sum() / shap.sum()), 3))
