"""戦績の少ない馬・2歳馬で、モデルが観点ごとにどれだけ差をつけているか（SHAP）。読むだけの調べ（2026-12-09、依頼者の質問）.

    cd scripts/ml && python shap_by_runs.py   → data/ml/shap_by_runs.json

- 学習：2023年までで学習（木の本数は 2022年までで学習・2023年で検証して決める。seed_compare と同じ形、seed 1）
- 説明：2024-01-01〜2026-11-20 の行の SHAP（pred_contrib、logit の寄与）
- 観点：app/lib/ml/shapGroups.ts の分け方（shap_groups_map.json に書き出したもの）。観点のない13項目は
  「調教の短評」（crit_*・trank_prev_diff）と「過去走の人気」（pop_ など）として別に数える
- 指標：観点ごとの寄与の、レースの中の平均との差の絶対値の平均（＝その観点で出走馬にどれだけ差がついたか）と、その割合
"""
from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import lightgbm as lgb
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from train import OUT, PARAMS  # noqa: E402
from tune_params import CACHE, HOLDOUT  # noqa: E402

REPO = HERE.parent.parent


def main() -> None:
    d = np.load(CACHE / "dataset.npz")
    names = [str(x) for x in d["features"]]
    date = d["date"].astype(str)
    keep = date < HOLDOUT
    X = d["X"][keep]; y = d["label"][keep].astype(float); rid = d["race_id"][keep].astype(str); year = np.array([s[:4] for s in date[keep]])
    params = dict(PARAMS); params["seed"] = 1
    fit, val = year < "2023", year == "2023"
    b = lgb.train(params, lgb.Dataset(X[fit], y[fit]), 6000, valid_sets=[lgb.Dataset(X[val], y[val])], callbacks=[lgb.early_stopping(100, verbose=False)])
    rounds = max(b.best_iteration, 50)
    tr = year < "2024"
    m = lgb.train(params, lgb.Dataset(X[tr], y[tr]), rounds)
    te = np.where(year >= "2024")[0]
    contrib = m.predict(X[te], pred_contrib=True)[:, :-1]

    gm = json.loads((HERE / "shap_groups_map.json").read_text())
    def grp(f: str) -> str:
        g = gm[f][0]
        if g:
            return g
        return "調教の短評" if f.startswith(("crit_", "trank_")) else "過去走の人気"
    gnames = sorted({grp(f) for f in names})
    G = np.zeros((len(names), len(gnames)))
    for i, f in enumerate(names):
        G[i, gnames.index(grp(f))] = 1
    S = contrib @ G  # 行×観点
    # レースの中の平均との差
    r = rid[te]
    order = np.argsort(r, kind="stable"); r_s = r[order]
    _, start, cnt = np.unique(r_s, return_index=True, return_counts=True)
    mean = np.add.reduceat(S[order], start, axis=0) / cnt[:, None]
    C = np.empty_like(S); C[order] = S[order] - np.repeat(mean, cnt, axis=0)
    A = np.abs(C)

    races = {}
    for yy in ("2024", "2025", "2026"):
        for row in csv.DictReader((REPO / "data/jra-seiseki/csv" / yy / "races.csv").open(encoding="utf-8")):
            races[row["race_id"]] = row["race_name"]
    nprior = X[te, names.index("n_prior")]; age = X[te, names.index("age")]
    graded = np.array(["（Ｇ" in races.get(x, "") for x in r])
    bins = {
        "全体": np.ones(len(te), bool),
        "過去走0": nprior == 0, "過去走1〜2": (nprior >= 1) & (nprior <= 2), "過去走3〜5": (nprior >= 3) & (nprior <= 5), "過去走6以上": nprior >= 6,
        "2歳（全部）": age == 2, "2歳・過去走1以上": (age == 2) & (nprior >= 1), "3歳以上・過去走1〜2": (age >= 3) & (nprior >= 1) & (nprior <= 2),
        "2歳重賞": (age == 2) & graded, "3歳以上の重賞": (age >= 3) & graded,
    }
    out = {"note": __doc__, "rounds": rounds, "rows": int(len(te)), "groups": {}}
    for k, msk in bins.items():
        a = A[msk].mean(axis=0); tot = a.sum()
        out["groups"][k] = {"n": int(msk.sum()), "total": round(float(tot), 4),
                            "by_group": {g: {"mean_abs": round(float(a[j]), 4), "share": round(float(a[j] / tot), 4)} for j, g in sorted(enumerate(gnames), key=lambda t: -a[t[0]])}}
    (OUT / "shap_by_runs.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps({k: {g: v["share"] for g, v in list(o["by_group"].items())[:8]} for k, o in out["groups"].items()}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
