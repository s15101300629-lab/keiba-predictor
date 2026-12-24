"""特徴量・設定の比較を seed 3本以上の平均どうしで行う共通の形（2026-12-04、依頼者の決定）.

1本どうしの比較は乱数の揺れで判断が変わる（history.md「取っておいたレースでの確かめ（2026-12-04）」）ので、
比較は seed を変えた複数本の確率の平均どうしで行い、1本ずつの値の幅も並べる。

    cd scripts/ml
    # 1本ずつ学習（seed ごとに別のジョブにできる。結果は data/ml/seed_compare/{TAG}/{NAME}_s{SEED}.npz）
    python seed_compare.py fit TAG 今 1
    python seed_compare.py fit TAG noRL 1 --drop RL_FEATURES
    python seed_compare.py fit TAG noX 2 --drop RL_FEATURES,feat_a,feat_b --params '{"num_leaves": 63}'
    # ml-matrix の行を出す（NAME と --drop などを並べる。seed ごとに1行 → .github/ml-matrix.txt に貼る）
    python seed_compare.py lines TAG 3 "今" "noRL --drop RL_FEATURES"
    # まとめ（BASE と各 OTHER の差。data/ml/seed_compare/{TAG}/report.json）
    python seed_compare.py report TAG 今 noRL

- 検証のしかたは tune_params.evaluate と同じ：前年までで学習して 2024・2025・2026年を予測。木の本数はその前年を検証にして決める。
  2026-11-21 以降（tune_params.HOLDOUT）は使わない
- 学習用の表は data/ml/cache/dataset.npz（cache_dataset.py。ml-matrix は最初のジョブで作ってキャッシュ）
- --drop：features.FEATURES から外す列。features.py の一覧の名前（RL_FEATURES など）か列の名前をカンマで
- 新しい列を足す比較は、dataset.npz にその列を入れてから（features.FEATURES に足して cache_dataset.py）、今の形を --drop で外す
- Python から直接使うときは tune_params.evaluate(..., seeds=[1, 2, 3])（同じプロセスで全部の seed を回す）
- report：年ごとに、平均の確率での logloss（合計3にそろえた後）・AUC・上位3頭の3着内率・1位の勝率、1本ずつの値の幅、
  差（OTHER − BASE）と 95% の範囲（レースを選び直すブートストラップ 2,000回）、良くなった年の数（平均・1本ずつ）。範囲が0をまたぐ差は「分からない」
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import features  # noqa: E402
from train import OUT, PARAMS  # noqa: E402
from tune_params import CACHE, HOLDOUT, normalize_sum  # noqa: E402

DIR = OUT / "seed_compare"
YEARS = os.environ.get("SEED_COMPARE_YEARS", "2024,2025,2026").split(",")  # 案を絞る下調べは 2021〜2023年で（2026-12-24）
BOOT = 2000


def load(path: str | None = None):
    d = np.load(path or CACHE / "dataset.npz")
    names = [str(x) for x in d["features"]] if "features" in d else list(features.FEATURES)
    date = d["date"].astype(str)
    keep = date < HOLDOUT
    return (d["X"][keep], d["label"][keep].astype(float), d["finish"][keep], np.array([s[:4] for s in date[keep]]),
            d["race_id"][keep].astype(str), names)


def row_keys(X, race_id, names) -> np.ndarray:
    """行の鍵「race_id-馬番」（表が違う比較で、同じ行どうしを合わせる。--dataset・report --align）."""
    um = X[:, names.index("umaban")].astype(int)
    return np.array([f"{r}-{u}" for r, u in zip(race_id, um)])


def drop_list(spec: str | None) -> set[str]:
    out: set[str] = set()
    for part in (spec or "").split(","):
        part = part.strip()
        if not part:
            continue
        v = getattr(features, part, None)
        out |= set(v) if isinstance(v, (list, tuple)) else {part}
    return out


def fit(tag: str, name: str, seed: int, drop: str | None, params_json: str | None, dataset: str | None = None) -> None:
    X, y, finish, year, race_id, names = load(dataset)
    keys = row_keys(X, race_id, names)
    dl = drop_list(drop)
    unknown = dl - set(names)
    if unknown:
        raise SystemExit(f"表にない列：{sorted(unknown)[:10]}")
    cols = np.array([i for i, f in enumerate(names) if f not in dl])
    X = X[:, cols]
    params = dict(PARAMS, **(json.loads(params_json) if params_json else {}), seed=seed)
    pred = np.full(len(y), np.nan, np.float32)
    rounds = {}
    for ty in YEARS:
        vy = str(int(ty) - 1)
        fit_m, val_m = year < vy, year == vy
        dfit = lgb.Dataset(X[fit_m], y[fit_m])
        b = lgb.train(params, dfit, 6000, valid_sets=[lgb.Dataset(X[val_m], y[val_m], reference=dfit)],
                      callbacks=[lgb.early_stopping(100, verbose=False)])
        rounds[ty] = max(b.best_iteration, 50)
        m = lgb.train(params, lgb.Dataset(X[year < ty], y[year < ty]), rounds[ty])
        pred[year == ty] = m.predict(X[year == ty])
        print(tag, name, seed, ty, rounds[ty], file=sys.stderr, flush=True)
    out = DIR / tag
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"{name}_s{seed}.npz", pred=pred, keys=keys)
    (out / f"{name}_s{seed}.json").write_text(json.dumps({
        "name": name, "seed": seed, "dataset": dataset or "data/ml/cache/dataset.npz", "rows": int(len(y)), "drop": sorted(dl), "n_features": int(X.shape[1]), "params_override": json.loads(params_json) if params_json else {},
        "rounds": rounds}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def lines(tag: str, n_seeds: int, specs: list[str]) -> None:
    for spec in specs:
        parts = shlex.split(spec)
        for s in range(1, n_seeds + 1):
            print(" ".join(["python seed_compare.py fit", shlex.quote(tag), shlex.quote(parts[0]), str(s), *map(shlex.quote, parts[1:])]))


# ---------------- report ----------------
def race_groups(race_id):
    order = np.argsort(race_id, kind="stable")
    return np.split(order, np.flatnonzero(race_id[order][1:] != race_id[order][:-1]) + 1)


def per_race(gs, y, finish, p):
    """レースごとの (logloss の和, 頭数, 上位3頭の3着以内の数, 1位の勝ち)."""
    pc = np.clip(p, 1e-6, 1 - 1e-6)
    ll = -(y * np.log(pc) + (1 - y) * np.log(1 - pc))
    out = np.zeros((len(gs), 4))
    for k, g in enumerate(gs):
        a = g[np.argsort(-p[g], kind="stable")]
        out[k] = (ll[g].sum(), len(g), y[a[:3]].sum(), finish[a[0]] == 1)
    return out


def summ(s, gs, y, p) -> dict:
    idx = np.concatenate(gs)
    return {"logloss": round(float(s[:, 0].sum() / s[:, 1].sum()), 5), "auc": round(float(roc_auc_score(y[idx], p[idx])), 5),
            "top3_hit": round(float(s[:, 2].sum() / (3 * len(gs))), 4), "top1_win": round(float(s[:, 3].mean()), 4)}


def ci(v) -> list[float]:
    return [round(float(np.percentile(v, 2.5)), 5), round(float(np.percentile(v, 97.5)), 5)]


def report(tag: str, base: str, others: list[str], align: bool = False, dataset: str | None = None) -> None:
    X, y, finish, year, race_id, fnames = load(dataset)
    keys = row_keys(X, race_id, fnames)
    del X
    d = DIR / tag

    def preds(name):
        files = sorted(d.glob(f"{name}_s*.npz"), key=lambda f: int(f.stem.rsplit("_s", 1)[1]))
        if not files:
            raise SystemExit(f"{name} の結果がない（{d}）")
        loaded_ = [np.load(f) for f in files]
        return [int(f.stem.rsplit("_s", 1)[1]) for f in files], [z["pred"].astype(float) for z in loaded_], [z["keys"] if "keys" in z else keys for z in loaded_]

    names = [base, *others]
    loaded = {n: preds(n) for n in names}
    n_common = None
    if align:
        # 表が違う比較（入力データの直し。2026-12-07）：どの結果にもある行（race_id-馬番）だけで比べる。正解・年は dataset の表から
        common = set(keys)
        for n in names:
            for k in loaded[n][2]:
                common &= set(k)
        sel = np.array([k in common for k in keys])
        y, finish, year, race_id, keys = y[sel], finish[sel], year[sel], race_id[sel], keys[sel]
        for n in names:
            seeds_, ps, ks = loaded[n]
            aligned = []
            for p, k in zip(ps, ks):
                pos = {kk: i for i, kk in enumerate(k)}
                aligned.append(p[[pos[kk] for kk in keys]])
            loaded[n] = (seeds_, aligned, [keys] * len(aligned))
        n_common = int(sel.sum())
    rng = np.random.default_rng(0)
    out = {"note": "seed の確率の平均どうしの比較。logloss は合計3にそろえた後。差は OTHER − BASE（logloss は負＝良い）。95% はレースを選び直すブートストラップ（2,000回）",
           "tag": tag, "base": base, "seeds": {n: loaded[n][0] for n in names}, "aligned_rows": n_common, "years": {}, "summary": {}}
    for ty in YEARS:
        te = year == ty
        rid = race_id[te]
        gs = race_groups(rid)
        B = rng.integers(0, len(gs), (BOOT, len(gs)))
        yy, ff = y[te], finish[te]
        yr = {}
        stats = {}
        for n in names:
            ps = [normalize_sum(rid, np.clip(p[te], 1e-6, 1 - 1e-6)) for p in loaded[n][1]]
            avg = normalize_sum(rid, np.clip(np.mean([p[te] for p in loaded[n][1]], axis=0), 1e-6, 1 - 1e-6))
            s = per_race(gs, yy, ff, avg)
            stats[n] = (s, [per_race(gs, yy, ff, p) for p in ps])
            single = [summ(si, gs, yy, p) for si, p in zip(stats[n][1], ps)]
            yr[n] = {**summ(s, gs, yy, avg), "single": {k: [x[k] for x in single] for k in ("logloss", "auc", "top3_hit", "top1_win")}}
        for n in others:
            sa, sb = stats[n][0], stats[base][0]
            nn = sa[:, 1].sum()
            dll = (sa[:, 0].sum() - sb[:, 0].sum()) / nn
            bll = (sa[B][:, :, 0].sum(1) - sb[B][:, :, 0].sum(1)) / sa[B][:, :, 1].sum(1)
            dhit = (sa[:, 2].sum() - sb[:, 2].sum()) / (3 * len(gs))
            bhit = (sa[B][:, :, 2].sum(1) - sb[B][:, :, 2].sum(1)) / (3 * len(gs))
            k = min(len(stats[n][1]), len(stats[base][1]))
            single_d = [float((stats[n][1][i][:, 0].sum() - stats[base][1][i][:, 0].sum()) / nn) for i in range(k)]
            lo, hi = ci(bll)
            yr[f"{n} − {base}"] = {"logloss_diff": round(float(dll), 5), "logloss_diff_95": [lo, hi],
                                   "verdict": "良い" if hi < 0 else ("悪い" if lo > 0 else "分からない"),
                                   "top3_hit_diff": round(float(dhit), 4), "top3_hit_diff_95": ci(bhit),
                                   "single_logloss_diff（同じ番号の seed どうし）": [round(x, 5) for x in single_d]}
        out["years"][ty] = yr
    for n in others:
        key = f"{n} − {base}"
        dd = [out["years"][ty][key] for ty in YEARS]
        k = len(dd[0]["single_logloss_diff（同じ番号の seed どうし）"])
        out["summary"][key] = {
            "logloss_diff": [x["logloss_diff"] for x in dd],
            "improved_years（平均）": sum(x["logloss_diff"] < 0 for x in dd),
            "improved_years（1本ずつ）": [sum(x["single_logloss_diff（同じ番号の seed どうし）"][i] < 0 for x in dd) for i in range(k)],
            "verdict": [x["verdict"] for x in dd]}
    (d / "report.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out["summary"], ensure_ascii=False, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit")
    f.add_argument("tag"); f.add_argument("name"); f.add_argument("seed", type=int)
    f.add_argument("--drop"); f.add_argument("--params"); f.add_argument("--dataset", help="学習用の表（既定 data/ml/cache/dataset.npz）")
    li = sub.add_parser("lines")
    li.add_argument("tag"); li.add_argument("n_seeds", type=int); li.add_argument("specs", nargs="+")
    r = sub.add_parser("report")
    r.add_argument("tag"); r.add_argument("base"); r.add_argument("others", nargs="+")
    r.add_argument("--align", action="store_true", help="表が違う結果どうしを、どれにもある行（race_id-馬番）だけで比べる")
    r.add_argument("--dataset", help="正解・年を取る表（既定 data/ml/cache/dataset.npz）")
    a = ap.parse_args()
    if a.cmd == "fit":
        if a.seed < 1:
            raise SystemExit("seed は1以上")
        fit(a.tag, a.name, a.seed, a.drop, a.params, a.dataset)
    elif a.cmd == "lines":
        if a.n_seeds < 3:
            raise SystemExit("seed は3本以上（CLAUDE.md「決まりごと」）")
        lines(a.tag, a.n_seeds, a.specs)
    else:
        report(a.tag, a.base, a.others, a.align, a.dataset)


if __name__ == "__main__":
    main()
