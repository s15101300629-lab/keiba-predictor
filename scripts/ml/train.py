"""成績表データで LightGBM（3着以内確率）を学習し、アプリ用ファイルを書き出す.

    cd scripts/ml && python train.py

出力 (data/ml/):
  model.json          木構造（アプリの TypeScript 推論器が読む）
  store.json          直近の馬の過去走・今年の騎手騎乗（アプリが特徴量計算に使う）
  metrics.json        検証結果
  parity.json         Python と TypeScript の特徴量・予測一致テスト用サンプル
"""

from __future__ import annotations

import json
import math
import sys
from datetime import date, timedelta
from pathlib import Path

import lightgbm as lgb
import numpy as np
from sklearn.metrics import log_loss, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import features  # noqa: E402
from comment_feats import MEMBER_FEATURES  # noqa: E402
from dataset_cache import save_rows  # noqa: E402
from features import FEATURES, build_dataset  # noqa: E402
from secret_files import write as write_secret, write_side  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "data" / "jra-seiseki"
OUT = REPO / "data" / "ml"
TRAIN_FROM = "2018-01-01"  # 2017年は過去走の蓄積期間。2018年から学習（years_comparison.json：3年とも logloss 改善）
STORE_DAYS = 550  # この日数以内に走った馬は全部の過去走を store に入れる
STORE_DAYS_LONG = 1100  # 最後の走がそれより前でもこの日数以内なら、近20走だけ入れる（長く休んだ馬が、アプリで初出走扱いにならないように）
# それより前に最後に走った馬も、最終日の年で7歳以下なら近20走を入れる（8歳まで広げると store が 62→81MB、7歳で 73MB）（3年以上休んで戻る馬。2026-12-19 のネクストブレイクは
# 2023-08 以来で、アプリだけ初出走扱いになり一致テストでずれた。2026-12-20）
STORE_MAX_AGE = 7
STORE_LONG_RUNS = 20

# 2026-11-21：Optuna で調整（tune_params.py。検証の年 2023〜2025年、data/ml/param_tuning.json）
PARAMS = {
    "objective": "binary",
    "learning_rate": 0.03,
    "num_leaves": 26,
    "min_data_in_leaf": 137,
    "feature_fraction": 0.317897,
    "bagging_fraction": 0.847626,
    "lambda_l1": 1.819213,
    "lambda_l2": 0.00385,
    "min_gain_to_split": 0.2242,
    "min_sum_hessian_in_leaf": 1.439202,
    "bagging_freq": 1,
    "verbose": -1,
    "seed": 42,
    "deterministic": True,
    "num_threads": 4,
}


def matrix(rows):
    return np.array([[r[f] for f in FEATURES] for r in rows], dtype=np.float64)


def without_training_times(names: list[str], values: list) -> list:
    """コミットするファイル用：会員向けの中身から作った列（調教タイム・厩舎コメントの印）を抜く（中身は write_side で暗号化して別に置く）."""
    return [None if n in MEMBER_FEATURES else v for n, v in zip(names, values)]


def training_side(rows) -> dict[str, list]:
    """write_side の中身：「race_id-馬番」→ MEMBER_FEATURES の並びの値."""
    return {f"{r['race_id']}-{int(r['umaban'])}": [None if math.isnan(r[c]) else r[c] for c in MEMBER_FEATURES] for r in rows}


def race_top3_hit(rows, pred) -> float:
    """各レースで予測上位3頭のうち実際に3着以内だった割合."""
    by_race: dict[str, list[tuple[float, int]]] = {}
    for r, p in zip(rows, pred):
        by_race.setdefault(r["race_id"], []).append((p, r["label"]))
    hits = total = 0
    for items in by_race.values():
        items.sort(key=lambda x: -x[0])
        hits += sum(lbl for _, lbl in items[:3])
        total += min(3, len(items))
    return hits / total


def export_model(booster: lgb.Booster) -> dict:
    """LightGBM の木を、TypeScript で辿りやすい配列形式に変換する."""
    dump = booster.dump_model()
    trees = []
    for t in dump["tree_info"]:
        nodes: list = []

        def walk(node) -> int:
            idx = len(nodes)
            nodes.append(None)
            if "leaf_value" in node:
                nodes[idx] = {"v": node["leaf_value"], "c": node.get("leaf_count", 0)}  # c：学習データの頭数（SHAP 用）
                return idx
            if node["decision_type"] != "<=":
                raise ValueError("categorical splits are not supported")
            left = walk(node["left_child"])
            right = walk(node["right_child"])
            nodes[idx] = {
                "f": node["split_feature"], "t": node["threshold"],
                "d": 1 if node["default_left"] else 0,
                "m": {"None": 0, "Zero": 1, "NaN": 2}[node["missing_type"]],
                "l": left, "r": right, "c": node.get("internal_count", 0),
            }
            return idx

        walk(t["tree_structure"])
        trees.append(nodes)
    return {"features": FEATURES, "objective": "binary", "trees": trees}


def build_store(hist, last_date: str) -> dict:
    cutoff = (date.fromisoformat(last_date) - timedelta(days=STORE_DAYS)).isoformat()
    cutoff_long = (date.fromisoformat(last_date) - timedelta(days=STORE_DAYS_LONG)).isoformat()
    horses = {}
    names: list[str] = []  # 騎手・調教師名の一覧（各走には番号だけ入れる）
    name_index: dict[str, int] = {}

    def idx(name: str) -> int:
        if name not in name_index:
            name_index[name] = len(names)
            names.append(name)
        return name_index[name]

    import bisect

    def after(name: str, r: dict) -> tuple[int, int]:
        """出走レースレベル（rl_after_*）：その走の他の馬が、その走のあと最終日までに走った数と3着以内の数."""
        n = t = 0
        for o, _ in hist.by_race.get(r["race_id"], []):
            if o == name:
                continue
            ds, cs = hist.cum[o]
            a = bisect.bisect_right(ds, r["date"])
            n += len(ds) - a
            t += cs[-1] - cs[a]
        return n, t

    for name, runs in hist.horses.items():
        young = features.HORSE_BIRTH.get(name, 0) >= int(last_date[:4]) - STORE_MAX_AGE
        if runs and (runs[-1]["date"] >= cutoff_long or young):
            if runs[-1]["date"] < cutoff:
                runs = runs[-STORE_LONG_RUNS:]
            horses[name] = [[r["date"], r["venue"], r["surface"], r["distance"],
                             -1 if r["going"] is None else r["going"], r["field"],
                             -1 if r["finish"] is None else r["finish"],
                             -1 if r["time_diff"] is None else r["time_diff"],
                             -1 if r["pace"] is None else r["pace"],
                             r["pos_first"] or -1, r["pos_last"] or -1,
                             r["prize"], r["weight"], idx(r["jockey"]), idx(r["trainer"]), r["tidx"], r["victim"],
                             r["ab"], r["ag_dev"], r["ag_rank"], r["early_gap"], r["fade"], r["turn"], r["sband"],
                             int(r["race_id"]), r["c_straight"], r["c_elev"],
                             r["form_at"], r["tm5_at"], None if math.isnan(r.get("opp_form", float("nan"))) else r["opp_form"],
                             r.get("rl_elo"), r.get("rl_elo3"), r.get("rl_ab"), r.get("rl_ab3"), *after(name, r),
                             r.get("popn"), r.get("mktp"), r.get("lodds"), r.get("crit_at"), r.get("trank")] for r in runs]
    year_start = last_date[:4] + "-01-01"
    # 調教の短評（CRIT_FEATURES）：短評 → 最終日の70日前より前の合計 [出走数, 3着以内]（base）と、それ以降の日ごと（days）
    crit_from = (date.fromisoformat(last_date) - timedelta(days=70)).isoformat()
    crit_base: dict[str, list[int]] = {}
    crit_days: dict[str, list[list]] = {}
    for word, days in hist.crit_days.items():
        for d, (n, t) in sorted(days.items()):
            if d < crit_from:
                b = crit_base.setdefault(word, [0, 0])
                b[0] += n
                b[1] += t
            else:
                crit_days.setdefault(word, []).append([d, n, t])
    prev_year_start = str(int(last_date[:4]) - 1) + "-01-01"
    jockeys = {}
    # 騎手の直近3年（JK3_FEATURES）のため、最終日の3年前より70日前から残す（一致テストで最終日の60日前までのレースも計算するため）。
    # 騎乗が最終日の前年の1月より前で終わっている騎手も入れる（全騎手の集計は jk3Global に別に入れる）
    jk3_from = (date.fromisoformat(last_date) - timedelta(days=3 * 366 + 70)).isoformat()
    jk3_global: dict[str, dict[str, list[int]]] = {}
    for name, rides in hist.jockeys.items():
        sel = [[r["date"], r["venue"], r["surface"], r["distance"], r["top3"]] for r in rides if r["date"] >= jk3_from]
        if sel:  # 前は前年の1月より前で騎乗が終わった騎手を入れていなかった（長く休んで戻った騎手の直近3年の成績が0になる。2026-12-19 の永野猛蔵。2026-12-20）
            jockeys[name] = sel
        for r in rides:
            if r["date"] < jk3_from:
                continue
            for key in ("all", f"c|{r['venue']}|{r['surface']}|{r['distance']}", f"v|{r['venue']}|{r['surface']}"):
                c = jk3_global.setdefault(key, {}).setdefault(r["date"], [0, 0])
                c[0] += 1
                c[1] += r["top3"]
    jk3_global_out = {k: [[d, n, t] for d, (n, t) in sorted(v.items())] for k, v in jk3_global.items()}
    trainers = {name: [[r["date"], r["venue"], r["top3"]] for r in entries if r["date"] >= prev_year_start]
                for name, entries in hist.trainers.items()}
    trainers = {k: v for k, v in trainers.items() if v}
    # コース(競馬場-芝ダ-距離) -> [[日付, 枠番, 出走数, 3着以内数], ...]（日付・枠ごとに集計）
    course_waku = {}
    for (venue, surface, distance), events in hist.course_waku_events.items():
        agg: dict[tuple, list[int]] = {}
        for d, waku, top3 in events:
            a = agg.setdefault((d, waku), [0, 0])
            a[0] += 1
            a[1] += top3
        course_waku[f"{venue}-{surface}-{distance}"] = [[d, w, n, t] for (d, w), (n, t) in sorted(agg.items())]
    # 枠の有利不利（courseWaku）は比較で不採用だったので store には入れない（サイズ削減）
    del course_waku
    # 馬主・生産牧場：名前 → [[日付, 出走数, 3着以内], ...]（前年の1月から。アプリは今年・前年の分をレースの日より前で数える）
    people = {"owner": {}, "breeder": {}}
    for (kind, name), days in hist.people_days.items():
        sel = [[d, n, t] for d, (n, t) in sorted(days.items()) if d >= prev_year_start]
        if sel:
            people[kind][name] = sel
    # コース×4角の位置：「競馬場-芝ダ-距離」→ 年 → 帯ごとの [走の数, 3着以内] を並べたもの（features.py の c4_features）
    c4 = {f"{v}-{su}-{d}": {y: [x for pair in bins for x in pair] for y, bins in years.items()} for (v, su, d), years in hist.c4.items()}
    # レーティング：馬名 → [全体, 全体の更新日数, 芝, 芝の日数, ダート, ダートの日数]（最終日までの点数。features.py の update_ratings）
    ratings = {name: [hist.elom.get(name, 1500.0), hist.elom_n.get(name, 0), hist.elos.get((name, 0), 1500.0), hist.elos_n.get((name, 0), 0),
                      hist.elos.get((name, 1), 1500.0), hist.elos_n.get((name, 1), 0)] for name in horses}
    return {"lastDate": last_date, "yearStart": year_start, "horses": horses, "jockeys": jockeys, "people": people, "c4": c4, "ratings": ratings,
            "babaMean": features.BABA_MEAN,
            # 馬のキー → 生まれ年（2026-12-07。同じ馬名の別の馬を分ける。features.split_reused_names・features.ts の storeHorseKey）
            "horseBirth": {name: features.HORSE_BIRTH[name] for name in horses if name in features.HORSE_BIRTH},
            # 騎手の直近3年の全騎手の集計："all"・"c|競馬場|芝ダ|距離"・"v|競馬場|芝ダ" → [[日付, 騎乗数, 3着以内], ...]（features.py の add_jk3_features）
            "jk3Global": jk3_global_out,
            # 系統（父の父）×コース（features.py の add_line_features）：base＝最終日の前の日までの [走の数, 3着以内]、last＝最終日の分、
            # father＝種牡馬の ID → その父の ID。キーは features.line_key
            "line": {"lastDate": last_date, "base": getattr(hist, "line_base", {}), "last": getattr(hist, "line_last", {}),
                     "father": getattr(hist, "line_father", {})},
            "critic": {"from": crit_from, "base": crit_base, "days": crit_days},
            "trainers": trainers, "names": names,
            "runFields": ["date", "venue", "surface", "distance", "going", "field", "finish", "timeDiff", "pace", "posFirst", "posLast",
                          "prize", "weight", "jockey", "trainer", "tidx", "victim",
                          "ab", "agDev", "agRank", "earlyGap", "fade", "turn", "sband",
                          "raceId", "cStraight", "cElev", "formAt", "tm5At", "oppForm", "rlElo", "rlElo3", "rlAb", "rlAb3", "afterN", "afterTop3",
                          "popn", "mktp", "lodds", "critAt", "trank"],
            "rideFields": ["date", "venue", "surface", "distance", "top3"]}


def split_rows(rows: list[dict], test_year: str):
    """評価する年（test_year）は、学習にも木の本数の決定にも使わない。
    木の本数は、その前年（val）を検証にして、それより前の年（fit）で学習して決める."""
    val_year = str(int(test_year) - 1)
    fit = [r for r in rows if r["date"][:4] < val_year]
    val = [r for r in rows if r["date"][:4] == val_year]
    train = [r for r in rows if r["date"][:4] < test_year]
    test = [r for r in rows if r["date"][:4] == test_year]
    return fit, val, train, test


def best_rounds(fit, val, y_fit, y_val) -> int:
    dfit = lgb.Dataset(matrix(fit), label=y_fit, feature_name=FEATURES)
    dval = lgb.Dataset(matrix(val), label=y_val, reference=dfit)
    b = lgb.train(PARAMS, dfit, num_boost_round=3000, valid_sets=[dval], callbacks=[lgb.early_stopping(100, verbose=False)])
    return max(b.best_iteration, 50)


# 3着以内のほかに、勝率（1着）・連対率（2着以内）も同じ特徴量で予測する
EXTRA_TARGETS = {"model_win": 1, "model_top2": 2}  # ファイル名 → 何着以内


def train_extra_targets(rows: list[dict], test_year: str, targets: dict[str, int] | None = None) -> dict:
    """1着・2着以内のモデルを学習して model_<name>.json に書き出し、検証の結果を返す."""
    fit, val, train, test = split_rows(rows, test_year)
    out = {}
    for file, k in (targets or EXTRA_TARGETS).items():
        name = {1: "win", 2: "top2", 3: "top3"}[k]
        label = lambda rs: [1 if r["finish"] is not None and r["finish"] <= k else 0 for r in rs]  # noqa: E731
        best = best_rounds(fit, val, label(fit), label(val))
        booster = lgb.train(PARAMS, lgb.Dataset(matrix(train), label=label(train), feature_name=FEATURES), num_boost_round=best)
        pred = booster.predict(matrix(test))
        y = label(test)
        out[name] = {"best_iteration": best, "auc": roc_auc_score(y, pred), "logloss": log_loss(y, pred), "base_rate": sum(y) / len(y)}
        print(name, out[name], file=sys.stderr)
        final = lgb.train(PARAMS, lgb.Dataset(matrix(rows), label=label(rows), feature_name=FEATURES), num_boost_round=max(best, 50))
        (OUT / f"{file}.json").write_text(json.dumps(export_model(final), separators=(",", ":")), encoding="utf-8")
    return out


def main() -> None:
    rows, hist = build_dataset(DATA)
    if not hist.training.past:  # 調教タイムなしのまま学習して本番を置き換えないように止める
        raise SystemExit("調教タイム（data/training-times/*.jsonl）がない。secret_files.py decrypt で戻してから学習する")
    if not hist.comment.marks:
        raise SystemExit("厩舎コメント（data/comments-member/*.jsonl）がない。secret_files.py decrypt で戻してから学習する")
    save_rows(rows, DATA)  # 同じ再学習の中の後の手順が作り直さないように（dataset_cache.py）
    if sys.argv[1:] == ["extra"]:  # 勝率・連対率のモデルだけ学習し直す
        rows = [r for r in rows if r["date"] >= TRAIN_FROM]
        metrics = json.loads((OUT / "metrics.json").read_text(encoding="utf-8"))
        metrics["extra_targets"] = train_extra_targets(rows, metrics["test_year"])
        (OUT / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        return
    rows = [r for r in rows if r["date"] >= TRAIN_FROM]
    years = sorted({r["date"][:4] for r in rows})
    test_year = years[-1]
    fit, val, train, test = split_rows(rows, test_year)
    print(f"rows: fit {len(fit)} / val {len(val)} / train {len(train)} / test {len(test)} (test year {test_year})", file=sys.stderr)
    # 評価する年は使わずに木の本数を決め、その年より前で学習したモデルで評価する（評価の数字を甘くしない）
    best = best_rounds(fit, val, [r["label"] for r in fit], [r["label"] for r in val])
    booster = lgb.train(PARAMS, lgb.Dataset(matrix(train), label=[r["label"] for r in train], feature_name=FEATURES), num_boost_round=best)
    pred = booster.predict(matrix(test))
    y = [r["label"] for r in test]
    metrics = {
        "test_year": test_year, "train_rows": len(train), "test_rows": len(test),
        "best_iteration": best,
        "auc": roc_auc_score(y, pred), "logloss": log_loss(y, pred),
        "base_rate": sum(y) / len(y),
        "race_top3_hit": race_top3_hit(test, pred),
        # 参考: 単勝人気順で上位3頭を選んだ場合（人気は特徴量には使っていない）
        "race_top3_hit_popularity": race_top3_hit(test, [-(r["popularity"] or 99) for r in test]),
    }
    gain = booster.feature_importance("gain")
    metrics["importance"] = dict(sorted(zip(FEATURES, (round(float(g), 1) for g in gain)), key=lambda x: -x[1]))
    print(json.dumps({k: v for k, v in metrics.items() if k != "importance"}, ensure_ascii=False, indent=1), file=sys.stderr)

    # 本番モデル: 全期間で、検証で決めた木の本数で学習し直す
    dall = lgb.Dataset(matrix(rows), label=[r["label"] for r in rows], feature_name=FEATURES)
    final = lgb.train(PARAMS, dall, num_boost_round=max(best, 50))

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "model.json").write_text(json.dumps(export_model(final), separators=(",", ":")), encoding="utf-8")
    store = build_store(hist, max(r["date"] for r in rows))
    (OUT / "store.json").write_text(json.dumps(store, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    # 調教タイムの平均・前走の値（アプリが app/lib/ml/training.ts で使う）と、厩舎コメントの印の集計（comment.ts）。会員向けの中身から作った値なので暗号化して置く
    write_secret(OUT / "training_state.json.gz.enc", json.dumps({"lastDate": store["lastDate"], **hist.training.export(), "comment": hist.comment.export()}, ensure_ascii=False, separators=(",", ":")).encode())
    metrics["extra_targets"] = train_extra_targets(rows, test_year)
    (OUT / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    # parity: 最新日のレースから数レース分、特徴量と予測値を保存
    # 最終日の3レースに加え、直近60日から無作為に30レース（第三者レビューの提案。いろいろな条件の馬で確かめる）
    last_races = sorted({r["race_id"] for r in rows if r["date"] == store["lastDate"]})[:3]
    since = (date.fromisoformat(store["lastDate"]) - timedelta(days=60)).isoformat()
    recent = sorted({r["race_id"] for r in rows if since <= r["date"] < store["lastDate"]})
    last_races += [recent[i] for i in np.random.default_rng(0).choice(len(recent), size=min(30, len(recent)), replace=False)]
    sample = [r for r in rows if r["race_id"] in set(last_races)]
    sample_pred = final.predict(matrix(sample))
    sample_contrib = final.predict(matrix(sample), pred_contrib=True)  # SHAP（LightGBM の TreeSHAP。最後の列は全体の平均）
    write_side("parity", training_side(sample))
    parity = [{"race_id": r["race_id"], "date": r["date"], "horse": r["horse"], "turn": r["turn"], "sband": r["sband"],
               "owner": r["owner"], "breeder": r["breeder"], "jockey": r["jockey"], "trainer": r["trainer"], "critic": r.get("critic"),
               "sire_id": r.get("sire_id"), "bms_id": r.get("bms_id"),
               "features": {f: (None if f in MEMBER_FEATURES or isinstance(r[f], float) and math.isnan(r[f]) else r[f]) for f in FEATURES},
               "pred": float(p), "shap": [round(float(x), 10) for x in c]} for r, p, c in zip(sample, sample_pred, sample_contrib)]
    (OUT / "parity.json").write_text(json.dumps(parity, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {OUT}", file=sys.stderr)


if __name__ == "__main__":
    main()
