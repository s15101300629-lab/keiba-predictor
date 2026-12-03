"""JRA の走が少ない馬を、重賞で AI が高く見すぎていないかの確かめ（2026-12-01、チャンピオンズC のパイロマンサーのため）.

    cd scripts/ml && python nar_eval.py base && python few_runs_eval.py   # → data/ml/few_runs_eval.json

- 表は nar_eval.py の data/ml/cache/nar_base.npz（地方の走なし＝学習データと同じ）
- 年ごとに前の年までで学習（木の本数は前の年を検証にして決める）。試す年 2024・2025・2026（2026-11-21 以降は使わない）
- 3着以内確率はレースごとに合計3にそろえた後。重賞＝1着賞金 3,800万円以上
- 見るもの：重賞での、過去の出走数（JRA）ごとの予測と実際。過去の出走数が3以下の馬のうち AI が上位3頭に置いた馬。
  推定上がりの偏差（ag_dev_wmean_z）が高い馬
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
from sklearn.metrics import log_loss

sys.path.insert(0, str(Path(__file__).resolve().parent))
import features  # noqa: E402
from nar_eval import base  # noqa: E402
from train import OUT, PARAMS  # noqa: E402
from tune_params import normalize_sum  # noqa: E402

TEST_YEARS = ["2024", "2025", "2026"]
GRADED = 3800


def summary(p, y, mask) -> dict:
    n = int(mask.sum())
    if not n:
        return {"n": 0}
    return {"n": n, "pred": round(float(p[mask].mean()), 4), "actual": round(float(y[mask].mean()), 4),
            "logloss": round(float(log_loss(y[mask], np.clip(p[mask], 1e-6, 1 - 1e-6), labels=[0, 1])), 5)}


def main() -> None:
    meta, X = base()
    F = list(features.FEATURES)
    col = {f: F.index(f) for f in ("n_prior", "prize_1st", "ag_dev_wmean_z", "age")}
    year = np.array([m[0][:4] for m in meta])
    race_id = np.array([m[1] for m in meta])
    y = np.array([float(m[3]) for m in meta])
    out = {"note": "重賞（1着賞金 3,800万円以上）での予測（合計3にそろえた後）と実際。n_prior は JRA の過去の出走数", "years": {}}
    allp, ally, allm = [], [], []
    for ty in TEST_YEARS:
        vy = str(int(ty) - 1)
        fit, val, tr = year < vy, year == vy, year < ty
        te = year == ty
        b = lgb.train(PARAMS, lgb.Dataset(X[fit], y[fit]), 6000, valid_sets=[lgb.Dataset(X[val], y[val])],
                      callbacks=[lgb.early_stopping(100, verbose=False)])
        m = lgb.train(PARAMS, lgb.Dataset(X[tr], y[tr]), max(b.best_iteration, 50))
        p = normalize_sum(race_id[te], m.predict(X[te]))
        Xt, yt, rt = X[te], y[te], race_id[te]
        graded = Xt[:, col["prize_1st"]] >= GRADED
        # レース内の AI の順位
        rank = np.zeros(len(p), int)
        for rid in np.unique(rt[graded]):
            idx = np.flatnonzero(rt == rid)
            rank[idx[np.argsort(-p[idx], kind="stable")]] = np.arange(1, len(idx) + 1)
        allp.append(p[graded]); ally.append(yt[graded])
        allm.append(np.column_stack([Xt[graded][:, [col["n_prior"], col["ag_dev_wmean_z"], col["age"]]], rank[graded]]))
        print(ty, "done", file=sys.stderr, flush=True)
    p = np.concatenate(allp); yy = np.concatenate(ally); M = np.vstack(allm)
    n_prior, agz, age, rank = M[:, 0], M[:, 1], M[:, 2], M[:, 3]
    few = n_prior <= 3
    res = {"graded_runners": int(len(p)), "all": summary(p, yy, np.ones(len(p), bool)), "by_n_prior": {}}
    for name, mk in (("0", n_prior == 0), ("1-3", (n_prior >= 1) & (n_prior <= 3)), ("4-6", (n_prior >= 4) & (n_prior <= 6)),
                     ("7-10", (n_prior >= 7) & (n_prior <= 10)), ("11+", n_prior >= 11)):
        res["by_n_prior"][name] = summary(p, yy, mk)
    res["few_ai_top3"] = summary(p, yy, few & (rank <= 3))
    res["few_ai_top1"] = summary(p, yy, few & (rank == 1))
    res["many_ai_top3"] = summary(p, yy, ~few & (rank <= 3))
    res["agz_ge_1.5_few"] = summary(p, yy, few & (agz >= 1.5))
    res["agz_ge_1.5_many"] = summary(p, yy, ~few & (agz >= 1.5))
    res["few_age3_ai_top3"] = summary(p, yy, few & (age == 3) & (rank <= 3))
    out["result"] = res
    (OUT / "few_runs_eval.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
