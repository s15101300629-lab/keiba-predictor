"""能力指数の「2番手との差」を足す比較（2026-12-02、依頼者の指示）.

    cd scripts/ml && python compare_d2.py 今|d2 top3|top2|win   # → data/ml/d2/<案>_<目的>.json

今の本番（features.FEATURES）は、能力指数の4つ（ab_wmean・cond_ab・abd_w・abn_w）で「3番手との差」（*_d3）を見ている。
d2 はそれぞれに「出走馬の中で2番目に高い馬との差」（*_d2。自分が1番なら2番手より上の分がプラス）を足す。
3着以内・連対・勝ちの3つの目的で、前年までで学習して 2024〜2026年を予測（木の本数は前の年を検証にして決める。tune_params.evaluate と同じ形）。
2026-11-21 以降のレースは使わない（HOLDOUT）。logloss は、レースごとに確率の合計を 3・2・1 にそろえた後。
"""

from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import features  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "data" / "jra-seiseki"
OUT = REPO / "data" / "ml" / "d2"
HOLDOUT = "2026-11-21"
TRAIN_FROM = "2018-01-01"  # train.py と同じ
NAN = float("nan")
KEYS = ["ab_wmean", "cond_ab", "abd_w", "abn_w"]
TARGETS = {"top3": (3, 3.0), "top2": (2, 2.0), "win": (1, 1.0)}  # 何着以内か・確率の合計


def add_d2(rows: list[dict]) -> list[str]:
    by_race = defaultdict(list)
    for r in rows:
        by_race[r["race_id"]].append(r)
    for rs in by_race.values():
        for k in KEYS:
            vals = sorted((r[k] for r in rs if not math.isnan(r[k])), reverse=True)
            second = vals[1] if len(vals) >= 2 else (vals[0] if vals else NAN)
            for r in rs:
                r[f"{k}_d2"] = r[k] - second if not math.isnan(r[k]) else NAN
    return [f"{k}_d2" for k in KEYS]


def top_hit(race_id, y, p, n) -> float:
    """各レースで確率の上位 n 頭が、その目的（n 着以内）に入った割合."""
    order = np.lexsort((-p, race_id))
    rid, yy = race_id[order], y[order]
    start = np.r_[0, np.flatnonzero(rid[1:] != rid[:-1]) + 1]
    rank = np.arange(len(rid)) - np.repeat(start, np.diff(np.r_[start, len(rid)]))
    sel = rank < n
    return float(yy[sel].sum() / sel.sum())


def evaluate(X, y, year, race_id, n, total, params) -> dict:
    import lightgbm as lgb
    from sklearn.metrics import log_loss, roc_auc_score
    from tune_params import normalize_sum

    res = {}
    for ty in ["2024", "2025", "2026"]:
        vy = str(int(ty) - 1)
        fit, val, tr, te = year < vy, year == vy, year < ty, year == ty
        dfit = lgb.Dataset(X[fit], y[fit])
        b = lgb.train(params, dfit, 6000, valid_sets=[lgb.Dataset(X[val], y[val], reference=dfit)],
                      callbacks=[lgb.early_stopping(100, verbose=False)])
        rounds = max(b.best_iteration, 50)
        m = lgb.train(params, lgb.Dataset(X[tr], y[tr]), rounds)
        p = m.predict(X[te])
        pn = normalize_sum(race_id[te], p, total)
        res[ty] = {"rounds": rounds, "auc": roc_auc_score(y[te], p), "logloss": log_loss(y[te], pn),
                   "hit": top_hit(race_id[te], y[te], p, n)}
        print(ty, res[ty], file=sys.stderr, flush=True)
    res["mean"] = {k: float(np.mean([res[t][k] for t in ["2024", "2025", "2026"]])) for k in res["2024"]}
    return res


def main() -> None:
    variant, target = sys.argv[1], sys.argv[2]
    n, total = TARGETS[target]
    all_rows, _ = features.build_dataset(DATA)
    rows = [r for r in all_rows if TRAIN_FROM <= r["date"] < HOLDOUT]
    del all_rows
    print("rows", len(rows), file=sys.stderr, flush=True)
    cols = list(features.FEATURES) + (add_d2(rows) if variant == "d2" else [])
    from train import PARAMS  # noqa: E402

    X = np.array([[r[f] for f in cols] for r in rows], dtype=np.float64)
    y = np.array([1.0 if r["finish"] is not None and r["finish"] <= n else 0.0 for r in rows])
    year = np.array([r["date"][:4] for r in rows])
    race_id = np.array([r["race_id"] for r in rows])
    res = evaluate(X, y, year, race_id, n, total, PARAMS)
    OUT.mkdir(parents=True, exist_ok=True)
    out = {"variant": variant, "target": target, "added": cols[len(features.FEATURES):], "holdout_from": HOLDOUT, "rows": len(rows), "result": res}
    (OUT / f"{variant}_{target}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
