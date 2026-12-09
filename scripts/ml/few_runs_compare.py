"""戦績の少ない馬で、戦績（調子・タイム指数など）に頼りすぎないようにする案の比較（2026-12-09、依頼者の指示。作業ブランチ）.

    cd scripts/ml
    python few_runs_compare.py fit TAG NAME SEED --mode sep|mask --cut K   # 結果は seed_compare と同じ形（data/ml/seed_compare/TAG/NAME_sSEED.npz）
    python seed_compare.py fit TAG 今 SEED                                  # 基準
    python seed_compare.py report TAG 今 sep3 ...                           # 全体の比較（採否はこれ）
    python few_runs_compare.py sub TAG 今 sep3 ...                          # 過去走の数ごとの logloss（参考）

- sep：過去走が K 未満の馬だけで別のモデルを学習し、その馬の確率はそのモデルで出す（K 以上は今のモデルと同じ学習）。
  2本目は戦績の少ない馬だけの関係（調教・血統などの効き方）を学ぶ
- mask：過去走が K 未満の馬では「戦績」の観点（調子・タイム指数・出走レースレベル・上がり・レーティング・過去走の人気）の項目を
  欠損にして（学習・予測とも）1本で学習。少ない走から出した戦績の値を使わせない
- 検証は seed_compare.fit と同じ：前年までで学習して 2024・2025・2026年を予測、木の本数は前年を検証にして決める。2026-11-21 以降は使わない
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from seed_compare import DIR, YEARS, load, row_keys  # noqa: E402
from train import PARAMS  # noqa: E402
from tune_params import normalize_sum  # noqa: E402

RECORD = {"調子", "タイム指数", "出走レースレベル", "上がり", "レーティング"}


def record_cols(names: list[str]) -> list[int]:
    gm = json.loads((HERE / "shap_groups_map.json").read_text())
    out = []
    for i, f in enumerate(names):
        g = gm.get(f, [None])[0]
        if g in RECORD or (g is None and f.startswith(("pop_", "mktp_", "lodds_", "beat_", "favfail_"))):
            out.append(i)
    return out


def train_pred(params, X, y, year, ty, fit_rows, pred_rows):
    vy = str(int(ty) - 1)
    fm, vm = fit_rows & (year < vy), fit_rows & (year == vy)
    dfit = lgb.Dataset(X[fm], y[fm])
    b = lgb.train(params, dfit, 6000, valid_sets=[lgb.Dataset(X[vm], y[vm], reference=dfit)], callbacks=[lgb.early_stopping(100, verbose=False)])
    r = max(b.best_iteration, 50)
    tm = fit_rows & (year < ty)
    m = lgb.train(params, lgb.Dataset(X[tm], y[tm]), r)
    return m.predict(X[pred_rows]), r


def fit(tag: str, name: str, seed: int, mode: str, cut: int) -> None:
    X, y, finish, year, race_id, names = load()
    keys = row_keys(X, race_id, names)
    few = X[:, names.index("n_prior")] < cut
    params = dict(PARAMS, seed=seed)
    pred = np.full(len(y), np.nan, np.float32)
    rounds = {}
    allr = np.ones(len(y), bool)
    if mode == "mask":
        X = X.copy()
        cols = record_cols(names)
        X[np.ix_(few, cols)] = np.nan
    for ty in YEARS:
        te = year == ty
        if mode == "sep":
            p, r1 = train_pred(params, X, y, year, ty, allr, te & ~few)
            pred[te & ~few] = p
            p2, r2 = train_pred(params, X, y, year, ty, few, te & few)
            pred[te & few] = p2
            rounds[ty] = [r1, r2]
        else:
            p, r1 = train_pred(params, X, y, year, ty, allr, te)
            pred[te] = p
            rounds[ty] = r1
        print(tag, name, seed, ty, rounds[ty], file=sys.stderr, flush=True)
    out = DIR / tag
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"{name}_s{seed}.npz", pred=pred, keys=keys)
    (out / f"{name}_s{seed}.json").write_text(json.dumps({"name": name, "seed": seed, "mode": mode, "cut": cut, "rows": int(len(y)), "rounds": rounds}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def sub(tag: str, base: str, others: list[str]) -> None:
    """過去走の数・2歳・2歳重賞ごとの logloss（seed 平均の確率、レースの合計を3にそろえた後）と、基準との差."""
    import csv
    X, y, finish, year, race_id, names = load()
    nprior = X[:, names.index("n_prior")]; age = X[:, names.index("age")]
    rn = {}
    for yy in YEARS:
        for row in csv.DictReader((HERE.parent.parent / "data/jra-seiseki/csv" / yy / "races.csv").open(encoding="utf-8")):
            rn[row["race_id"]] = row["race_name"]
    graded = np.array(["（Ｇ" in rn.get(r, "") for r in race_id])
    bins = {"全体": lambda: np.ones(len(y), bool), "過去走0": lambda: nprior == 0, "過去走1": lambda: nprior == 1, "過去走2": lambda: nprior == 2,
            "過去走3": lambda: nprior == 3, "過去走4〜5": lambda: (nprior >= 4) & (nprior <= 5), "過去走6以上": lambda: nprior >= 6,
            "2歳・過去走1以上": lambda: (age == 2) & (nprior >= 1), "2歳重賞": lambda: (age == 2) & graded}
    out = {"note": __doc__, "years": {}}
    for ty in YEARS:
        te = year == ty
        rid = race_id[te]
        P = {}
        for n in [base, *others]:
            _, ps, _ = _preds(tag, n)
            P[n] = normalize_sum(rid, np.clip(np.mean([p[te] for p in ps], axis=0), 1e-6, 1 - 1e-6))
        yt = y[te]
        res = {}
        for b, f in bins.items():
            msk = f()[te]
            def ll(p):
                q = np.clip(p[msk], 1e-6, 1 - 1e-6)
                return float(-np.mean(yt[msk] * np.log(q) + (1 - yt[msk]) * np.log(1 - q)))
            res[b] = {"n": int(msk.sum()), base: round(ll(P[base]), 5), **{f"{n} − {base}": round(ll(P[n]) - ll(P[base]), 5) for n in others}}
        out["years"][ty] = res
    (DIR / tag / "sub.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out["years"], ensure_ascii=False, indent=1))


def _preds(tag, n):
    files = sorted((DIR / tag).glob(f"{n}_s*.npz"), key=lambda f: int(f.stem.rsplit("_s", 1)[1]))
    ds = [np.load(f) for f in files]
    return None, [d["pred"] for d in ds], [d["keys"] for d in ds]


def main() -> None:
    ap = argparse.ArgumentParser()
    s = ap.add_subparsers(dest="cmd", required=True)
    f = s.add_parser("fit"); f.add_argument("tag"); f.add_argument("name"); f.add_argument("seed", type=int)
    f.add_argument("--mode", choices=["sep", "mask"], required=True); f.add_argument("--cut", type=int, required=True)
    r = s.add_parser("sub"); r.add_argument("tag"); r.add_argument("base"); r.add_argument("others", nargs="+")
    a = ap.parse_args()
    if a.cmd == "fit":
        fit(a.tag, a.name, a.seed, a.mode, a.cut)
    else:
        sub(a.tag, a.base, a.others)


if __name__ == "__main__":
    main()
