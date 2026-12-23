"""調教タイムがまだ公開されていないとき（前日13時より前）の予測を、1つのモデルで済ませられるか確かめる（2026-12-23）.

    cd scripts/ml && python training_mask.py TAG SEED     # 表は training_cols.py が作る data/ml/cache/dataset_tt.npz

学習データのレースの一部（MASK_RATE）で調教タイムの列を全部欠けにして学習し（検証の年も同じ割合で欠けにして木の本数を決める）、
予測する年を「調教あり」「調教なし（全部欠け）」の2通りで予測する。seed_compare.py の report で比べられる形で書く
- 混ぜ有・混ぜ無：一部を欠けにして学習したモデル
- 素無：欠けにせずに学習したモデル（seed_compare の「調教」と同じ）に、調教なしの入力を入れたもの
"""

from __future__ import annotations

import json
import sys

import lightgbm as lgb
import numpy as np

import seed_compare as sc
from train import PARAMS
from training_cols import GROUPS

MASK_RATE = 0.2


def main() -> None:
    tag, seed = sys.argv[1], int(sys.argv[2])
    X, y, _, year, race_id, names = sc.load(sc.CACHE / "dataset_tt.npz")
    keys = sc.row_keys(X, race_id, names)
    cols = [i for i, f in enumerate(names) if f not in GROUPS["rm"]]
    X, names = X[:, cols], [names[i] for i in cols]
    tt = [names.index(c) for c in GROUPS["tt"]]
    none = X.copy()
    none[:, tt] = np.nan
    races, inv = np.unique(race_id, return_inverse=True)
    masked = (np.random.default_rng(seed).random(len(races)) < MASK_RATE)[inv]
    mixed = X.copy()
    mixed[np.ix_(masked, tt)] = np.nan
    params = dict(PARAMS, seed=seed)
    pred = {k: np.full(len(y), np.nan, np.float32) for k in ("混ぜ有", "混ぜ無", "素無")}
    rounds: dict[str, dict[str, int]] = {"混ぜ": {}, "素": {}}
    for ty in sc.YEARS:
        fit_m, val_m, tr, te = year < str(int(ty) - 1), year == str(int(ty) - 1), year < ty, year == ty
        for kind, T in (("混ぜ", mixed), ("素", X)):
            dfit = lgb.Dataset(T[fit_m], y[fit_m])
            b = lgb.train(params, dfit, 6000, valid_sets=[lgb.Dataset(T[val_m], y[val_m], reference=dfit)],
                          callbacks=[lgb.early_stopping(100, verbose=False)])
            n = rounds[kind][ty] = max(b.best_iteration, 50)
            m = lgb.train(params, lgb.Dataset(T[tr], y[tr]), n)
            pred[f"{kind}無"][te] = m.predict(none[te])
            if kind == "混ぜ":
                pred["混ぜ有"][te] = m.predict(X[te])
            print(tag, seed, ty, kind, n, file=sys.stderr, flush=True)
    out = sc.DIR / tag
    out.mkdir(parents=True, exist_ok=True)
    for k, p in pred.items():
        np.savez_compressed(out / f"{k}_s{seed}.npz", pred=p, keys=keys)
        (out / f"{k}_s{seed}.json").write_text(json.dumps({"name": k, "seed": seed, "mask_rate": MASK_RATE, "rounds": rounds}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
