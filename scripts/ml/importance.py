"""特徴量の影響度合い（2026-12-08）：今の設定で学習し、gain と SHAP（平均の絶対値）を項目ごと・観点ごとに出す.

    cd scripts/ml && python importance.py GROUPS_JSON   # → data/ml/importance_252.json
- 学習：2026-11-21 より前の全部、木の本数は train.py の本番と同じ（metrics.json の best_iteration）。seed 42
- SHAP：2026年（2026-11-21 より前）の行で lightgbm の pred_contrib（TreeSHAP）。確率でなく logit への寄与
- 観点：app/lib/ml/shapGroups.ts の観点（GROUPS_JSON は tsx で書き出したもの）。まだ入っていない crit_*→調教、pop 系→調子（2026-12-07 の決め）として足した
"""
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train import OUT, PARAMS  # noqa: E402
from tune_params import CACHE, HOLDOUT  # noqa: E402

groups = json.load(open(sys.argv[1]))
EXTRA_SUB = {"crit_": ("調教", "調教"), "trank_": ("調教", "調教"), "pop_": ("調子", "能力指数"), "mktp_": ("調子", "能力指数"),
             "lodds_": ("調子", "能力指数"), "beat_": ("調子", "能力指数"), "favfail_": ("調子", "能力指数")}
d = np.load(CACHE / "dataset.npz")
names = [str(x) for x in d["features"]]
date = d["date"].astype(str)
keep = date < HOLDOUT
X, y, yr = d["X"][keep], d["label"][keep].astype(float), np.array([s[:4] for s in date[keep]])
rounds = json.load(open(OUT / "metrics.json")).get("best_iteration") or 1414
print("rounds", rounds, file=sys.stderr)
m = lgb.train(PARAMS, lgb.Dataset(X, y, feature_name=names), rounds)
gain = m.feature_importance("gain")
split = m.feature_importance("split")
te = yr == "2026"
sample = X[te][::2]  # 2026年の行を1行おき
contrib = m.predict(sample, pred_contrib=True)[:, :-1]
shap = np.abs(contrib).mean(axis=0)
def grp(f):
    g = groups.get(f) or [None, None]
    if g[0] is None:
        for p, v in EXTRA_SUB.items():
            if f.startswith(p):
                return v
    return tuple(g)
rows = []
for i, f in enumerate(names):
    rows.append({"feature": f, "gain": float(gain[i]), "gain_share": float(gain[i] / gain.sum()), "split": int(split[i]),
                 "shap": float(shap[i]), "shap_share": float(shap[i] / shap.sum()), "group": grp(f)[0], "big": grp(f)[1]})
def agg(key):
    out = {}
    for r in rows:
        o = out.setdefault(r[key], {"n": 0, "gain_share": 0.0, "shap_share": 0.0})
        o["n"] += 1; o["gain_share"] += r["gain_share"]; o["shap_share"] += r["shap_share"]
    return dict(sorted(out.items(), key=lambda kv: -kv[1]["shap_share"]))
res = {"rounds": rounds, "n_features": len(names), "shap_rows": int(len(sample)), "by_feature": sorted(rows, key=lambda r: -r["shap"]),
       "by_group": agg("group"), "by_big": agg("big")}
(OUT / "importance_252.json").write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print("done", file=sys.stderr)
