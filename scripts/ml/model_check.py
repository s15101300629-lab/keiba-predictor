"""モデルの点検（2026-12-09、依頼者の質問「特徴量以外で精度を上げられないか・過学習になっていないか」）.
1) 確率の較正：予測の帯ごとの予測の平均と実際の3着内率（2024〜2026年、seed 3本の平均。tune252/今）。人気の帯ごとの較正
2) 学習のデータと検証・テストの差（過学習の目安）：2025年を予測するモデル（前年までで学習）の学習データの logloss と 2025年の logloss
3) 学習データの量を変えたときの 2025年の logloss（量を増やす余地）
"""
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np

sys.path.insert(0, "scripts/ml")
from train import PARAMS  # noqa: E402
from tune_params import normalize_sum  # noqa: E402

d = np.load("data/ml/cache/dataset.npz"); names = [str(x) for x in d["features"]]
date = d["date"].astype(str); keep = date < "2026-11-21"
X = d["X"][keep]; y = d["label"][keep].astype(float); rid = d["race_id"][keep].astype(str); pop = d["popularity"][keep]
year = np.array([s[:4] for s in date[keep]])
P = np.mean([np.load(f"data/ml/seed_compare/tune252/今_s{s}.npz")["pred"] for s in (1, 2, 3)], axis=0)
ev = ~np.isnan(P)
def ll(yy, p):
    p = np.clip(p, 1e-6, 1 - 1e-6); return float(-(yy * np.log(p) + (1 - yy) * np.log(1 - p)).mean())
print("全体 予測平均", round(float(P[ev].mean()), 4), "実際", round(float(y[ev].mean()), 4))
edges = [0, .02, .05, .1, .2, .3, .45, .6, .8, 1.01]
print("予測の帯 | 件数 | 予測の平均 | 実際")
for lo, hi in zip(edges[:-1], edges[1:]):
    m = ev & (P >= lo) & (P < hi)
    print(f"{lo:.2f}-{hi:.2f} | {int(m.sum())} | {P[m].mean():.3f} | {y[m].mean():.3f}")
print("人気の帯 | 予測の平均 | 実際 | 差")
for lo, hi, nm in [(1, 1, "1番人気"), (2, 3, "2-3"), (4, 5, "4-5"), (6, 9, "6-9"), (10, 99, "10+")]:
    m = ev & (pop >= lo) & (pop <= hi)
    print(nm, round(float(P[m].mean()), 3), round(float(y[m].mean()), 3), round(float(P[m].mean() - y[m].mean()), 4))
# 合計3にそろえた後
Pn = np.full_like(P, np.nan)
order = np.argsort(rid, kind="stable")
print("logloss（そろえる前／後）", round(ll(y[ev], P[ev]), 5), end=" ")
sel = ev
pn = normalize_sum(rid[sel], P[sel]); print(round(ll(y[sel], pn), 5))
# 2) 過学習の目安
r = json.load(open("data/ml/seed_compare/tune252/今_s1.json"))["rounds"]
print("rounds", r)
def fit(train_mask, rounds):
    return lgb.train(dict(PARAMS, seed=1), lgb.Dataset(X[train_mask], y[train_mask]), rounds)
tr = year < "2025"; te = year == "2025"
m = fit(tr, r["2025"])
print("2025年を予測するモデル：学習データ logloss", round(ll(y[tr], m.predict(X[tr])), 4), "2025年 logloss", round(ll(y[te], m.predict(X[te])), 4))
# 3) 学習データの量（2025年の予測に、直近 N 年だけで学習）
for k in (1, 2, 3, 5, 7):
    msk = (year >= str(2025 - k)) & (year < "2025")
    if msk.sum() == 0: continue
    mm = fit(msk, r["2025"])
    print(f"直近{k}年で学習 行数 {int(msk.sum())} → 2025年 logloss {ll(y[te], mm.predict(X[te])):.5f}")
