"""地方の交流重賞の走を過去走に足す効果の検証（2026-12-01、チャンピオンズC のミッキーファイトのため）.

    cd scripts/ml && python collect_nar.py && python nar_eval.py   # → data/ml/nar_eval.json

- 学習データ（成績表）には地方の走がない。アプリと同じく、予測するレース（2024年〜の JRA のダート重賞）だけ、
  netkeiba の戦績の交流重賞（check_jra_day.nar_runs。data/nar/histories.json）を過去走に足す
- 年ごとに前の年までで学習（地方の走なしの表。木の本数は前の年を検証にして決める）。試す年 2024・2025・2026（2026-11-21 以降は使わない）
- 比べるもの：足す前・後。対象の馬（そのレースより前に交流重賞の走がある馬）の logloss・AUC（レースごとに合計3にそろえた後）、
  対象の馬がいるレースの上位3頭の3着内率
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
from sklearn.metrics import log_loss, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import features  # noqa: E402
from check_jra_day import nar_runs  # noqa: E402
from train import DATA, OUT, PARAMS, TRAIN_FROM  # noqa: E402
from tune_params import HOLDOUT, normalize_sum  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
TEST_YEARS = ["2024", "2025", "2026"]


def top3_hit(race_id, p, y) -> tuple[float, int]:
    hit, n = 0, 0
    for rid in np.unique(race_id):
        idx = np.flatnonzero(race_id == rid)
        top = idx[np.argsort(-p[idx], kind="stable")[:3]]
        hit += int(y[top].sum())
        n += 1
    return hit / (3 * n), n


BASE = OUT / "cache" / "nar_base.npz"


def build(extra_runs, races):
    features.EXTRA_RUNS = extra_runs
    features.EXTRA_RUNS_RACES = set(races)
    rows, _ = features.build_dataset(DATA)
    features.EXTRA_RUNS = {}
    features.EXTRA_RUNS_RACES = None
    return [r for r in rows if TRAIN_FROM <= r["date"] < HOLDOUT]


def base() -> tuple[list, np.ndarray]:
    """地方の走なしの表（data/ml/cache/nar_base.npz にためる。`python nar_eval.py base` で先に作れる）."""
    if BASE.exists():
        d = np.load(BASE, allow_pickle=False)
        return [tuple(x) for x in d["meta"].tolist()], d["X"]
    rows0 = build({}, [])
    meta = [(r["date"], r["race_id"], r["horse"], str(r["label"])) for r in rows0]
    X0 = np.array([[r[f] for f in features.FEATURES] for r in rows0], dtype=np.float64)
    BASE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(BASE, X=X0, meta=np.array(meta))
    return meta, X0


def metrics(p, y, t) -> dict:
    return {"n": int(t.sum()), "logloss": round(float(log_loss(y[t], np.clip(p[t], 1e-6, 1 - 1e-6), labels=[0, 1])), 5) if t.any() else None,
            "auc": round(float(roc_auc_score(y[t], p[t])), 4) if 0 < y[t].sum() < t.sum() else None,
            "mean_p": round(float(p[t].mean()), 4) if t.any() else None, "actual": round(float(y[t].mean()), 4) if t.any() else None}


def main_wide() -> None:
    """wide（2026-12-02、依頼者の指示）：対象を、交流重賞の走がある馬の、その後の JRA の全平地レース（芝・ダート、全クラス）に広げる.
    比べる：足す前／今の main（見積もりなし、NAR_ENRICH=0 と同じ）／見積もりあり。→ data/ml/nar_eval_wide.json"""
    import check_jra_day  # noqa: PLC0415
    nar = json.loads((ROOT / "data/nar/histories.json").read_text(encoding="utf-8"))
    enrich = check_jra_day.nar_enrich()
    by_name: dict[str, str] = {}
    for hid, v in nar.items():
        by_name.setdefault(features.clean_horse_name(v["name"]), hid)
    variants = {}
    for tag, en in (("plain", {}), ("enriched", enrich)):
        check_jra_day._NAR_ENRICH = en
        variants[tag] = {name: runs for name, hid in by_name.items() if (runs := nar_runs(nar[hid]["rows"], hid))}
    first = {name: min(r["date"] for r in runs) for name, runs in variants["plain"].items()}
    races = {r["race_id"]: r for r in features.load_races(DATA) if "2024-01-01" <= r["date"] < HOLDOUT}
    target_races = {rid for rid, r in races.items() if any(first.get(h["horse"], "9999") < r["date"] for h in r["runners"])}
    surface = {rid: r["surface"] for rid, r in races.items()}
    print(f"馬 {len(first)}、対象のレース {len(target_races)}", file=sys.stderr, flush=True)

    meta, X0 = base()
    Xs = {"before": X0}
    for tag in ("plain", "enriched"):
        rows = build(variants[tag], target_races)
        assert [(r["race_id"], r["horse"]) for r in rows] == [(m[1], m[2]) for m in meta]
        Xs[tag] = np.array([[r[f] for f in features.FEATURES[:X0.shape[1]]] for r in rows], dtype=np.float64)  # 表（nar_base.npz）と同じ列（2026-12-02 に足した RL_FEATURES は最後なので外れる）
        del rows
        print("作った", tag, file=sys.stderr, flush=True)
    year = np.array([m[0][:4] for m in meta])
    race_id = np.array([m[1] for m in meta])
    date = np.array([m[0] for m in meta])
    y = np.array([float(m[3]) for m in meta])
    in_race = np.isin(race_id, list(target_races))
    target = np.array([first.get(m[2], "9999") < m[0] for m in meta]) & in_race
    dirt = np.array([surface.get(r) == 1 for r in race_id])
    out = {"note": "交流重賞の走がある馬の、その後の JRA の全平地レース。学習は地方の走なしの表。logloss は合計3にそろえた後。"
                   "before＝足す前、plain＝今の main（能力指数などは空欄）、enriched＝見積もりあり",
           "horses": len(first), "races": len(target_races), "years": {}}
    for ty in TEST_YEARS:
        vy = str(int(ty) - 1)
        fit, val, tr = year < vy, year == vy, year < ty
        te = (year == ty) & in_race
        b = lgb.train(PARAMS, lgb.Dataset(X0[fit], y[fit]), 6000, valid_sets=[lgb.Dataset(X0[val], y[val])],
                      callbacks=[lgb.early_stopping(100, verbose=False)])
        m = lgb.train(PARAMS, lgb.Dataset(X0[tr], y[tr]), max(b.best_iteration, 50))
        res = {"races": int(len(np.unique(race_id[te])))}
        for tag, X in Xs.items():
            p = normalize_sum(race_id[te], m.predict(X[te]))
            t, yy = target[te], y[te]
            hit, _ = top3_hit(race_id[te], p, yy)
            res[tag] = {"target": metrics(p, yy, t), "target_dirt": metrics(p, yy, t & dirt[te]), "target_turf": metrics(p, yy, t & ~dirt[te]),
                        "race_logloss": round(float(log_loss(yy, np.clip(p, 1e-6, 1 - 1e-6))), 5), "top3_hit": round(hit, 4)}
        out["years"][ty] = res
        print(ty, json.dumps(res, ensure_ascii=False), file=sys.stderr, flush=True)
    (OUT / "nar_eval_wide.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def main() -> None:
    if sys.argv[1:] == ["base"]:
        base()
        return
    if sys.argv[1:] == ["wide"]:
        main_wide()
        return
    graded = json.loads((ROOT / "data/pedigree/graded_races.json").read_text(encoding="utf-8"))
    nar = json.loads((ROOT / "data/nar/histories.json").read_text(encoding="utf-8"))
    races = {rid: r for rid, r in graded.items() if r["surface"] == "ダート" and "2024-01-01" <= r["date"] < HOLDOUT}
    # 成績表の馬名は (race_id, 馬番) でつなぐ
    seiseki = {r["race_id"]: r for r in features.load_races(DATA) if r["race_id"] in races}
    extra: dict[str, list[dict]] = {}
    added: dict[tuple[str, str], int] = {}
    for rid, r in races.items():
        s = seiseki.get(rid)
        if not s:
            print("成績表にない:", rid, r["raceName"], file=sys.stderr)
            continue
        by_umaban = {h["umaban"]: h["horse"] for h in s["runners"]}
        for x in r["runners"]:
            if x["horseId"] not in nar or x["umaban"] not in by_umaban:
                continue
            runs = nar_runs(nar[x["horseId"]]["rows"], x["horseId"])
            name = by_umaban[x["umaban"]]
            if runs:
                extra[name] = runs
                n = sum(1 for q in runs if q["date"] < r["date"])
                if n:
                    added[(rid, name)] = n
    print(f"対象のレース {len(seiseki)}、交流重賞の走がある出走 {len(added)}", file=sys.stderr, flush=True)

    meta, X0 = base()
    rows1 = build(extra, races)
    assert [(r["race_id"], r["horse"]) for r in rows1] == [(m[1], m[2]) for m in meta]
    X1 = np.array([[r[f] for f in features.FEATURES] for r in rows1], dtype=np.float64)
    del rows1
    year = np.array([m[0][:4] for m in meta])
    race_id = np.array([m[1] for m in meta])
    y = np.array([float(m[3]) for m in meta])
    in_race = np.isin(race_id, list(seiseki))
    target = np.array([(m[1], m[2]) in added for m in meta])
    changed = ~((X0 == X1) | (np.isnan(X0) & np.isnan(X1)))
    out = {"note": "地方の交流重賞の走を足す前・後（学習は足さない表。予測する 2024年〜の JRA ダート重賞だけ足す）。logloss は合計3にそろえた後",
           "races": len(seiseki), "target_runs": len(added),
           "changed_rows_outside": int(changed[~in_race].any(axis=1).sum()),
           "changed_features": {f: int(changed[in_race, k].sum()) for k, f in enumerate(features.FEATURES) if changed[in_race, k].any()},
           "years": {}}
    for ty in TEST_YEARS:
        vy = str(int(ty) - 1)
        fit, val, tr = year < vy, year == vy, year < ty
        te = (year == ty) & in_race
        b = lgb.train(PARAMS, lgb.Dataset(X0[fit], y[fit]), 6000, valid_sets=[lgb.Dataset(X0[val], y[val])],
                      callbacks=[lgb.early_stopping(100, verbose=False)])
        m = lgb.train(PARAMS, lgb.Dataset(X0[tr], y[tr]), max(b.best_iteration, 50))
        res = {"races": int(len(np.unique(race_id[te]))), "target_horses": int((te & target).sum()),
               "target_top3": int(y[te & target].sum()), "trees": m.num_trees()}
        for tag, X in (("before", X0), ("after", X1)):
            p = normalize_sum(race_id[te], m.predict(X[te]))
            t = target[te]
            yy = y[te]
            hit, _ = top3_hit(race_id[te], p, yy)
            res[tag] = {"target_logloss": round(float(log_loss(yy[t], np.clip(p[t], 1e-6, 1 - 1e-6), labels=[0, 1])), 5),
                        "target_auc": round(float(roc_auc_score(yy[t], p[t])), 4) if 0 < yy[t].sum() < t.sum() else None,
                        "race_logloss": round(float(log_loss(yy, np.clip(p, 1e-6, 1 - 1e-6))), 5),
                        "race_auc": round(float(roc_auc_score(yy, p)), 4),
                        "top3_hit": round(hit, 4),
                        "target_mean_p": round(float(p[t].mean()), 4), "target_actual": round(float(yy[t].mean()), 4)}
        out["years"][ty] = res
        print(ty, json.dumps(res, ensure_ascii=False), file=sys.stderr, flush=True)
    import os  # NAR_ENRICH=0：見積もりなし（2026-12-01 の最初の形）→ nar_eval.json、見積もりあり → nar_eval_enriched.json
    (OUT / ("nar_eval.json" if os.environ.get("NAR_ENRICH") == "0" else "nar_eval_enriched.json")).write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
