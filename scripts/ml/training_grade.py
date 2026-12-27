"""調教の5段階評価（S〜D）の切り方と過去の成績（2026-12-11、依頼者の指示。作業ブランチ）.

    cd scripts/ml && python training_cols.py && python comment_cols.py && python training_grade.py ../../data/ml/cache/dataset_cm.npz && node --experimental-strip-types training_grade.ts

- もと：勝率のモデルの SHAP のうち「調教」の観点（調教評価・短評・前走からの変化。shapGroups.ts の調教）の合計。画面の観点と同じ
- 割合：調教のデータがある馬の中で S 10%・A 20%・B 40%・C 20%・D 10%（依頼者に示した案）。データがない馬は「－」
- この Python：①2023年までで学習した勝率のモデルで 2024-01-01〜2026-11-20 を説明し、その中で切って段階ごとの3着内率・勝率を出す
  （学習に使っていない年での成績＝段階が効くかの確かめ）→ data/ml/training_grade_oos.json
  ②本番のモデル（model_win.json）で切り方を決めるための行（2024〜2026年から4万行）を data/ml/cache/tg_sample.* に書く（training_grade.ts が読む）
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from features import FEATURES  # noqa: E402
from train import OUT, PARAMS  # noqa: E402
from tune_params import CACHE, HOLDOUT  # noqa: E402

# 10段階（2026-12-11、依頼者の指示）：S・A・B・C・D（10・20・40・20・10%）をそれぞれ上下半分に分ける
LABELS = ["S+", "S−", "A+", "A−", "B+", "B−", "C+", "C−", "D+", "D−"]
STEP = [0.05, 0.05, 0.10, 0.10, 0.20, 0.20, 0.10, 0.10, 0.05, 0.05]
SHARES = list(zip(LABELS, STEP))


GROUPS = {  # shapGroups.ts の「調教」のまとまりの中の3つ
    "調教": lambda f: f.startswith(("train_rank", "crit_", "tt_", "cm_")) or f == "trank_prev_diff",
    "調教師": lambda f: f.startswith("trainer_"),
    "馬主・生産者": lambda f: f.startswith(("owner_", "breeder_")),
}


def cutoffs(v: np.ndarray) -> dict[str, float]:
    """上から S+ … D+ の下限（D− はそれ未満）."""
    acc, out = 0.0, {}
    for name, sh in SHARES[:-1]:
        acc += sh
        out[name] = float(np.quantile(v, 1 - acc))
    return out


def grade(v: np.ndarray, cut: dict[str, float]) -> np.ndarray:
    g = np.full(len(v), LABELS[-1], dtype=object)
    for name in reversed(LABELS[:-1]):
        g[v >= cut[name]] = name
    return g


def table(g, has, finish, year):
    out = {}
    for yy in ["全体", "2024", "2025", "2026"]:
        m = np.ones(len(g), bool) if yy == "全体" else year == yy
        rows = {}
        for name in LABELS + ["－"]:
            k = m & (g == name)
            n = int(k.sum())
            rows[name] = {"n": n, "top3": round(float((finish[k] <= 3).mean()), 4) if n else None, "win": round(float((finish[k] == 1).mean()), 4) if n else None}
        out[yy] = rows
    return out


def main() -> None:
    # 引数：表のパス。dataset.npz は鍵なしで作るので調教タイムが欠けている → training_cols.py が作る dataset_tt.npz を渡す
    d = np.load(sys.argv[1] if len(sys.argv) > 1 else CACHE / "dataset.npz")
    names = [str(x) for x in d["features"]]
    use = [names.index(f) for f in FEATURES]
    date = d["date"].astype(str)
    keep = date < HOLDOUT
    X, names = d["X"][keep][:, use], FEATURES
    if np.isnan(X[:, names.index("tt_fin_days")]).all():
        raise SystemExit("調教タイムが全部欠けている表（comment_cols.py の dataset_cm.npz を渡す）")
    if np.isnan(X[:, names.index("cm_mark_rate")]).all():
        raise SystemExit("厩舎コメントの印が全部欠けている表（comment_cols.py の dataset_cm.npz を渡す）")
    finish = d["finish"][keep]; year = np.array([s[:4] for s in date[keep]])
    y = (finish == 1).astype(float)
    params = dict(PARAMS, seed=1)
    fit, val = year < "2023", year == "2023"
    b = lgb.train(params, lgb.Dataset(X[fit], y[fit]), 6000, valid_sets=[lgb.Dataset(X[val], y[val])], callbacks=[lgb.early_stopping(100, verbose=False)])
    m = lgb.train(params, lgb.Dataset(X[year < "2024"], y[year < "2024"]), max(b.best_iteration, 50))
    te = year >= "2024"
    contrib = m.predict(X[te], pred_contrib=True)
    res = {"note": __doc__, "rounds": int(max(b.best_iteration, 50)), "shares": dict(SHARES), "groups": {}}
    for gname, test in GROUPS.items():
        cols = [i for i, f in enumerate(names) if test(f)]
        v = contrib[:, cols].sum(axis=1)
        h = ~np.all(np.isnan(X[te][:, cols]), axis=1) if gname != "調教" else ~np.isnan(X[te][:, names.index("train_rank")])
        cut = cutoffs(v[h])
        g = grade(v, cut); g[~h] = "－"
        res["groups"][gname] = {"features": [names[i] for i in cols], "cutoffs_oos": cut, "by_grade": table(g, h, finish[te], year[te])}
        print(gname, json.dumps(res["groups"][gname]["by_grade"]["全体"], ensure_ascii=False))
    (OUT / "training_grade_oos.json").write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    # 本番のモデル用の行（4万行）
    rng = np.random.default_rng(0)
    idx = np.sort(rng.choice(np.flatnonzero(te), 40000, replace=False))
    CACHE.mkdir(parents=True, exist_ok=True)
    X[idx].astype(np.float64).tofile(CACHE / "tg_sample.bin")
    (CACHE / "tg_sample.json").write_text(json.dumps({"features": names, "rows": len(idx), "finish": finish[idx].astype(int).tolist(), "year": year[idx].tolist()}))


if __name__ == "__main__":
    main()
