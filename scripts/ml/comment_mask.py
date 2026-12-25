"""厩舎コメントの公開前（レース前日13時より前）に、印を入れたモデルで印だけ欠けにして予測してよいか確かめる（2026-12-25）.

    cd scripts/ml && python comment_mask.py TAG SEED     # 表は comment_cols.py が作る data/ml/cache/dataset_cm.npz

- 「印」（印4列を足して学習。seed_compare の「印」と同じ）のモデルに、印を全部欠けにした入力を入れた予測を「印隠し」で書く
- 先に決めた基準：印を入れない今の本番（seed_compare の「本番」）と比べて、2024〜2026年のどの年も logloss の悪化が 0.0003 未満なら、そのまま使う
"""

from __future__ import annotations

import json
import sys

import lightgbm as lgb
import numpy as np

import seed_compare as sc
from comment_cols import GROUPS
from train import PARAMS
from training_cols import GROUPS as TRAINING_GROUPS


def main() -> None:
    tag, seed = sys.argv[1], int(sys.argv[2])
    X, y, _, year, race_id, names = sc.load(sc.CACHE / "dataset_cm.npz")
    keys = sc.row_keys(X, race_id, names)
    drop = {*TRAINING_GROUPS["rm"], *GROUPS["text"]}
    cols = [i for i, f in enumerate(names) if f not in drop]
    X, names = X[:, cols], [names[i] for i in cols]
    hidden = X.copy()
    hidden[:, [names.index(c) for c in GROUPS["mark"]]] = np.nan
    params = dict(PARAMS, seed=seed)
    pred = np.full(len(y), np.nan, np.float32)
    rounds = {}
    for ty in sc.YEARS:
        fit_m, val_m = year < str(int(ty) - 1), year == str(int(ty) - 1)
        dfit = lgb.Dataset(X[fit_m], y[fit_m])
        b = lgb.train(params, dfit, 6000, valid_sets=[lgb.Dataset(X[val_m], y[val_m], reference=dfit)],
                      callbacks=[lgb.early_stopping(100, verbose=False)])
        rounds[ty] = max(b.best_iteration, 50)
        m = lgb.train(params, lgb.Dataset(X[year < ty], y[year < ty]), rounds[ty])
        pred[year == ty] = m.predict(hidden[year == ty])
        print(tag, seed, ty, rounds[ty], file=sys.stderr, flush=True)
    out = sc.DIR / tag
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"印隠し_s{seed}.npz", pred=pred, keys=keys)
    (out / f"印隠し_s{seed}.json").write_text(json.dumps({"name": "印隠し", "seed": seed, "rounds": rounds}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
