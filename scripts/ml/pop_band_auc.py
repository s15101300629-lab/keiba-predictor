"""人気の帯ごとに、AI と市場（単勝オッズ）の並べ方の当たり具合（AUC）を比べる（2026-12-08）。
前年までで学習した 2024〜2026年の確率（seed 3本の平均。tune252/今）。帯の中で、3着以内に入った馬と入らなかった馬を並べ分けられるか。
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

d = np.load("data/ml/cache/dataset.npz"); names = [str(x) for x in d["features"]]
date = d["date"].astype(str); keep = date < "2026-11-21"
rid = d["race_id"][keep].astype(str); y = d["label"][keep].astype(float); pop = d["popularity"][keep]
um = d["X"][keep][:, names.index("umaban")].astype(int); year = np.array([s[:4] for s in date[keep]])
P = np.mean([np.load(f"data/ml/seed_compare/tune252/今_s{s}.npz")["pred"] for s in (1, 2, 3)], axis=0)
odds = {}
for p in sorted(Path("data/jra-seiseki/json").glob("*/*.json")):
    for r in json.load(open(p))["races"]:
        for h in r["results"]:
            if h.get("umaban") and h.get("odds"): odds[(r["race_id"], int(h["umaban"]))] = h["odds"]
od = np.array([odds.get((r, u), np.nan) for r, u in zip(rid, um)])
ok = ~np.isnan(P) & ~np.isnan(od) & (pop != 99)
M = 1 / od
out = {}
for lo, hi, nm in [(1, 1, "1番人気"), (2, 3, "2-3番人気"), (4, 5, "4-5番人気"), (6, 9, "6-9番人気"), (10, 99, "10番人気以下")]:
    m = ok & (pop >= lo) & (pop <= hi)
    out[nm] = {"n": int(m.sum()), "top3率": round(float(y[m].mean()), 3), "AI_AUC": round(roc_auc_score(y[m], P[m]), 3), "市場_AUC": round(roc_auc_score(y[m], M[m]), 3),
               "人気順_AUC": round(roc_auc_score(y[m], -pop[m]), 3)}
# 同じレースの中で、帯の中の馬を AI がどう並べたか（レース内の順位の相関ではなく、全体の AUC）
print(json.dumps(out, ensure_ascii=False, indent=1))
# 馬の数の偏り：帯ごとの AI 確率の標準偏差と市場の標準偏差
for nm, (lo, hi) in {"1番人気": (1, 1), "2-3番人気": (2, 3), "4-5番人気": (4, 5), "6-9番人気": (6, 9), "10番人気以下": (10, 99)}.items():
    m = ok & (pop >= lo) & (pop <= hi)
    print(nm, "AI確率の幅 sd", round(float(P[m].std()), 3), "市場 sd", round(float(M[m].std()), 3), "オッズ幅（中央値）", round(float(np.median(od[m])), 1))

# 6番人気以下：AI が上位3位に入れた馬（AI 選）と、同じレース・同じ頭数だけ市場で人気が高い順に選んだ馬（市場選）の比べ
order = np.argsort(rid, kind="stable"); b = np.flatnonzero(rid[order][1:] != rid[order][:-1]) + 1
res = {}
for yr in ("2024", "2025", "2026"):
    a = dict(n=0, t3=0.0, roi=0.0); mk = dict(n=0, t3=0.0, roi=0.0)
    for g in np.split(order, b):
        if year[g[0]] != yr or not ok[g].all() or len(g) < 8: continue
        rk = np.argsort(np.argsort(-P[g], kind="stable"))
        sel = [i for i in range(len(g)) if rk[i] < 3 and pop[g[i]] >= 6]
        if not sel: continue
        cand = sorted([i for i in range(len(g)) if pop[g[i]] >= 6], key=lambda i: pop[g[i]])[: len(sel)]
        for tgt, ids in ((a, sel), (mk, cand)):
            for i in ids:
                tgt["n"] += 1; tgt["t3"] += y[g[i]]
    res[yr] = {"AI選": [a["n"], round(a["t3"] / a["n"], 3)], "市場選（同じ頭数・同じレース）": [mk["n"], round(mk["t3"] / mk["n"], 3)]}
print(json.dumps(res, ensure_ascii=False))
