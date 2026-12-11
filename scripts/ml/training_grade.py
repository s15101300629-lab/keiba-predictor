"""調教の5段階評価（S〜D）の切り方と過去の成績（2026-12-11、依頼者の指示。作業ブランチ）.

    cd scripts/ml && python training_grade.py && node --experimental-strip-types training_grade.ts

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
from train import OUT, PARAMS  # noqa: E402
from tune_params import CACHE, HOLDOUT  # noqa: E402

SHARES = [("S", 0.10), ("A", 0.20), ("B", 0.40), ("C", 0.20), ("D", 0.10)]


def is_training(f: str) -> bool:
    return f.startswith(("train_rank", "crit_")) or f == "trank_prev_diff"


def cutoffs(v: np.ndarray) -> list[float]:
    """上から S・A・B・C の下限（D はそれ未満）."""
    acc, out = 0.0, []
    for _, s in SHARES[:-1]:
        acc += s
        out.append(float(np.quantile(v, 1 - acc)))
    return out


def grade(v: np.ndarray, cut: list[float]) -> np.ndarray:
    g = np.full(len(v), "D", dtype=object)
    for name, c in zip(["C", "B", "A", "S"], reversed(cut)):
        g[v >= c] = name
    return g


def table(g, has, finish, year):
    out = {}
    for yy in ["全体", "2024", "2025", "2026"]:
        m = np.ones(len(g), bool) if yy == "全体" else year == yy
        rows = {}
        for name in [n for n, _ in SHARES] + ["－"]:
            k = m & (g == name)
            n = int(k.sum())
            rows[name] = {"n": n, "top3": round(float((finish[k] <= 3).mean()), 4) if n else None, "win": round(float((finish[k] == 1).mean()), 4) if n else None}
        out[yy] = rows
    return out


def main() -> None:
    d = np.load(CACHE / "dataset.npz")
    names = [str(x) for x in d["features"]]
    date = d["date"].astype(str)
    keep = date < HOLDOUT
    X = d["X"][keep]; finish = d["finish"][keep]; year = np.array([s[:4] for s in date[keep]])
    y = (finish == 1).astype(float)
    tcols = [i for i, f in enumerate(names) if is_training(f)]
    has = ~np.isnan(X[:, names.index("train_rank")])
    params = dict(PARAMS, seed=1)
    fit, val = year < "2023", year == "2023"
    b = lgb.train(params, lgb.Dataset(X[fit], y[fit]), 6000, valid_sets=[lgb.Dataset(X[val], y[val])], callbacks=[lgb.early_stopping(100, verbose=False)])
    m = lgb.train(params, lgb.Dataset(X[year < "2024"], y[year < "2024"]), max(b.best_iteration, 50))
    te = year >= "2024"
    contrib = m.predict(X[te], pred_contrib=True)
    v = contrib[:, tcols].sum(axis=1)
    h = has[te]
    cut = cutoffs(v[h])
    g = grade(v, cut); g[~h] = "－"
    res = {"note": __doc__, "rounds": int(max(b.best_iteration, 50)), "shares": dict(SHARES), "cutoffs_oos": cut,
           "features": [names[i] for i in tcols], "by_grade": table(g, h, finish[te], year[te])}
    (OUT / "training_grade_oos.json").write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(res["by_grade"]["全体"], ensure_ascii=False))
    # 本番のモデル用の行（4万行）
    rng = np.random.default_rng(0)
    idx = np.sort(rng.choice(np.flatnonzero(te), 40000, replace=False))
    CACHE.mkdir(parents=True, exist_ok=True)
    X[idx].astype(np.float64).tofile(CACHE / "tg_sample.bin")
    (CACHE / "tg_sample.json").write_text(json.dumps({"features": names, "rows": len(idx), "finish": finish[idx].astype(int).tolist(), "year": year[idx].tolist()}))


if __name__ == "__main__":
    main()
