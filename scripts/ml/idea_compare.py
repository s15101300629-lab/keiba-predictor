"""精度を上げる案（2026-12-07）の比較。seed_compare.py の fit に、idea_cols.py の列を足す形・着差を使う答えを足したもの.

    cd scripts/ml
    python idea_cols.py                                   # data/ml/cache/idea_cols.npz
    python idea_compare.py fit TAG 今 1                   # 今の239項目（seed_compare.py の fit と同じ）
    python idea_compare.py fit TAG crit 1 --add crit      # + idea_cols.GROUPS["crit"]
    python idea_compare.py fit TAG soft 1 --soft 0.5,0.3  # 答えを 3着以内=1・それ以外=0.5·exp(−3着とのタイム差/0.3秒) にして cross_entropy で学ぶ
    python seed_compare.py report TAG 今 crit soft        # まとめは seed_compare.py のまま（同じ data/ml/seed_compare/TAG に書く）

- 検証は seed_compare.py と同じ（前年までで学習して 2024〜2026年を予測、木の本数は前年で決める、2026-11-21 以降は使わない）
- idea_cols.npz と dataset.npz の行は、race_id と着順で一致を確かめてから使う
- --years：予測する年（既定 2024〜2026。market_seg.py の合わせ方の当てはめには 2023 も要る）
- --soft の木の本数は、前年の本当の答え（3着以内）での binary_logloss で決める
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import idea_cols  # noqa: E402
import idea_cols2  # noqa: E402
from seed_compare import DIR, YEARS, drop_list  # noqa: E402
from train import PARAMS  # noqa: E402
from tune_params import CACHE, HOLDOUT  # noqa: E402


def load(add: list[str]):
    d = np.load(CACHE / "dataset.npz")
    names = [str(x) for x in d["features"]]
    X = d["X"]
    n = len(X)
    gap3 = np.full(n, np.nan)
    a1 = [g for g in add if g in idea_cols.GROUPS]
    a2 = [g for g in add if g in idea_cols2.GROUPS]
    if a1:  # 2026-12-07 の列：行の並びが同じときだけ（入力データの直しの前の表用）
        ic = np.load(idea_cols.OUT_FILE)
        if len(ic["race_id"]) != n or not (ic["race_id"].astype(str) == d["race_id"].astype(str)).all() \
                or not (ic["finish"] == d["finish"]).all():
            raise SystemExit("idea_cols.npz と dataset.npz の行が一致しない")
        cols = [str(c) for c in ic["cols"]]
        want = [c for g in a1 for c in idea_cols.GROUPS[g]]
        X = np.hstack([X, ic["X"][:, [cols.index(c) for c in want]]])
        names = names + want
        gap3 = ic["aux_gap3"].astype(float)
    if a2:  # 2026-12-08 の列：(race_id, 馬番) で合わせる。なければ欠損
        ic = np.load(idea_cols2.OUT_FILE)
        idx = {(r, int(u)): i for i, (r, u) in enumerate(zip(ic["race_id"].astype(str), ic["umaban"]))}
        ub = names.index("umaban")
        pos = np.array([idx.get((r, int(u)), -1) for r, u in zip(d["race_id"].astype(str), X[:, ub])])
        print("idea_cols2: 合った行", int((pos >= 0).sum()), "/", n, file=sys.stderr)
        cols = [str(c) for c in ic["cols"]]
        want = [c for g in a2 for c in idea_cols2.GROUPS[g]]
        sub = ic["X"][:, [cols.index(c) for c in want]]
        add_x = np.where((pos >= 0)[:, None], sub[np.maximum(pos, 0)], np.nan).astype(np.float32)
        X = np.hstack([X, add_x])
        names = names + want
    date = d["date"].astype(str)
    keep = date < HOLDOUT
    return (X[keep], d["label"][keep].astype(float), np.array([s[:4] for s in date[keep]]), gap3[keep], names)


def parse_params(s: str | None) -> dict:
    """JSON か 「k=v,k=v」（ml-matrix.txt の引用の都合で後者も使える）."""
    if not s:
        return {}
    if s.lstrip().startswith("{"):
        return json.loads(s)
    out = {}
    for kv in s.split(","):
        k, v = kv.split("=")
        out[k.strip()] = float(v) if ("." in v or "e" in v.lower()) else int(v)
    return out


def fit(tag: str, name: str, seed: int, add: list[str], drop: str | None, params_json: str | None, soft: str | None, years: list[str]) -> None:
    X, y, year, gap3, names = load(add)
    dl = drop_list(drop)
    unknown = dl - set(names)
    if unknown:
        raise SystemExit(f"表にない列：{sorted(unknown)[:10]}")
    cols = np.array([i for i, f in enumerate(names) if f not in dl])
    X = X[:, cols]
    params = dict(PARAMS, **parse_params(params_json), seed=seed)
    target = y
    if soft:
        a, tau = (float(v) for v in soft.split(","))
        g = np.where(np.isnan(gap3), 10.0, gap3)
        target = np.where(y == 1, 1.0, a * np.exp(-g / tau))
        params.update(objective="cross_entropy", metric="binary_logloss")
    pred = np.full(len(y), np.nan, np.float32)
    rounds = {}
    for ty in years:
        vy = str(int(ty) - 1)
        fit_m, val_m = year < vy, year == vy
        dfit = lgb.Dataset(X[fit_m], target[fit_m])
        b = lgb.train(params, dfit, 6000, valid_sets=[lgb.Dataset(X[val_m], y[val_m], reference=dfit)],
                      callbacks=[lgb.early_stopping(100, verbose=False)])
        rounds[ty] = max(b.best_iteration, 50)
        m = lgb.train(params, lgb.Dataset(X[year < ty], target[year < ty]), rounds[ty])
        pred[year == ty] = m.predict(X[year == ty])
        print(tag, name, seed, ty, rounds[ty], file=sys.stderr, flush=True)
    out = DIR / tag
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"{name}_s{seed}.npz", pred=pred)
    (out / f"{name}_s{seed}.json").write_text(json.dumps({
        "name": name, "seed": seed, "add": add, "drop": sorted(dl), "soft": soft, "n_features": int(X.shape[1]),
        "params_override": parse_params(params_json), "rounds": rounds}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit")
    f.add_argument("tag"); f.add_argument("name"); f.add_argument("seed", type=int)
    f.add_argument("--add", default=""); f.add_argument("--drop"); f.add_argument("--params"); f.add_argument("--soft"); f.add_argument("--years", default=",".join(YEARS))
    a = ap.parse_args()
    if a.seed < 1:
        raise SystemExit("seed は1以上")
    add = [g for g in a.add.split(",") if g]
    bad = [g for g in add if g not in idea_cols.GROUPS and g not in idea_cols2.GROUPS]
    if bad:
        raise SystemExit(f"知らないまとまり：{bad}")
    fit(a.tag, a.name, a.seed, add, a.drop, a.params, a.soft, [y for y in a.years.split(",") if y])


if __name__ == "__main__":
    main()
