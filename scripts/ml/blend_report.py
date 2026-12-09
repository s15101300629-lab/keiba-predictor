"""別系統モデルとの平均の比べ（2026-12-09）。data/ml/seed_compare/blend の 今（LightGBM）・xgb・cat の seed 3本ずつの確率から、
LightGBM だけ／各モデルだけ／等しい重みの平均（lgb+xgb、lgb+cat、lgb+xgb+cat）の logloss（合計3にそろえた後）を 2024〜2026年で出し、
LightGBM との差とレースを選び直すブートストラップの95%の範囲を data/ml/seed_compare/blend/blend_report.json に書く。重みは先に決めた等しい重みだけ（結果を見て選ばない）。
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "ml"))
from tune_params import HOLDOUT, normalize_sum  # noqa: E402

D = ROOT / "data/ml/seed_compare/blend"
d = np.load(ROOT / "data/ml/cache/dataset.npz")
date = d["date"].astype(str); keep = date < HOLDOUT
y = d["label"][keep].astype(float); rid = d["race_id"][keep].astype(str); year = np.array([s[:4] for s in date[keep]])
def avg(prefix):
    fs = sorted(D.glob(f"{prefix}_s*.npz"))
    return (np.mean([np.load(f)["pred"] for f in fs], axis=0), len(fs)) if fs else (None, 0)
models, ns = {}, {}
for nm, pre in (("lgb", "今"), ("xgb", "xgb"), ("cat", "cat")):
    models[nm], ns[nm] = avg(pre)
# LightGBM の seed を 3本→6本にしたとき（モデルの本数を 9本の平均と近づけた公平な比べ）。lgbx_s4〜6 があるときだけ
_x = sorted(D.glob("lgbx_s*.npz"))
if len(_x) == 3:
    models["lgb6"] = np.mean([np.load(f)["pred"] for f in sorted(D.glob("今_s*.npz")) + _x], axis=0); ns["lgb6"] = 6
combos = {"lgb": ["lgb"], "xgb": ["xgb"], "cat": ["cat"], "lgb+xgb": ["lgb", "xgb"], "lgb+cat": ["lgb", "cat"], "lgb+xgb+cat": ["lgb", "xgb", "cat"]}
if "lgb6" in models:
    combos["lgb6"] = ["lgb6"]
combos = {k: v for k, v in combos.items() if all(models[m] is not None for m in v)}
rng = np.random.default_rng(0)
out = {"seeds": ns, "years": {}}
for ty in ("2024", "2025", "2026"):
    te = year == ty
    r = rid[te]; yy = y[te]
    _, inv = np.unique(r, return_inverse=True)
    res = {}
    per = {}
    for k, ms in combos.items():
        p = np.mean([models[m][te] for m in ms], axis=0)
        pn = normalize_sum(r, p)
        pc = np.clip(pn, 1e-6, 1 - 1e-6)
        l = -(yy * np.log(pc) + (1 - yy) * np.log(1 - pc))
        per[k] = np.bincount(inv, weights=l)
        res[k] = {"logloss": round(float(l.mean()), 5)}
    cnt = np.bincount(inv)
    idx = [rng.integers(0, len(cnt), len(cnt)) for _ in range(500)]
    for k in combos:
        if k == "lgb": continue
        diffs = [(per[k][i].sum() - per["lgb"][i].sum()) / cnt[i].sum() for i in idx]
        res[k]["diff_vs_lgb"] = round(float((per[k].sum() - per["lgb"].sum()) / cnt.sum()), 5)
        res[k]["diff_95"] = [round(float(np.percentile(diffs, 2.5)), 5), round(float(np.percentile(diffs, 97.5)), 5)]
    out["years"][ty] = res
(D / "blend_report.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print(json.dumps(out, ensure_ascii=False, indent=1))
