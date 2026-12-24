"""日本で走った外国馬の過去の予想と着順のずれ（有馬記念2026のゴリアットが低く出すぎかの確かめ。調べもの用）.

    python scripts/probe/foreign_check.py   # → data/ml/probe/foreign_check.json

- 対象：成績表 2021年〜の、調教師が海外の馬の平地の走
- モデル：年ごとに前の年までで学習（学習データに海外の走はなし。調教タイムなしの252項目、seed 1〜3 の平均）
- 予測するときの入力は check_jra_day.py と同じ（海外・地方の交流重賞の走、外国馬の扱い）。比べる形：
  now＝今のアプリ／nowbrr＝ワールドベストレースホースランキングを使わない（今の版の数字は過去の走には後知恵になる）／
  ratingall＝JRA の走がある外国馬のレーティングも能力指数からの初めの値にする
- 海外の戦績は data/ml/probe/foreign_histories.json（対象の馬。2026-12-25 に取り直し）＋ data/overseas/histories.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ml"))
import features  # noqa: E402
import overseas  # noqa: E402
import check_jra_day as cj  # noqa: E402
from train import DATA, OUT, PARAMS, TRAIN_FROM  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
YEARS = ["2021", "2022", "2023", "2024", "2025", "2026"]
SEEDS = [1, 2, 3]
FEATS = json.loads((OUT / "pre" / "model.json").read_text(encoding="utf-8"))["features"]
T = json.loads((OUT / "calibration.json").read_text(encoding="utf-8"))["top3"]


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def extra_runs() -> dict[str, list[dict]]:
    hist = load(ROOT / "data/overseas/histories.json")
    new = load(OUT / "probe" / "foreign_histories.json")
    perf = {hid: (v["names"], v["rows"]) for hid, v in hist.items()}
    for hid, v in new.items():
        names = perf.get(hid, ([], []))[0]
        perf[hid] = (sorted(set(names) | {v["name"]}), v["rows"])
    sex = {}
    for fp in sorted((DATA / "json").glob("202*/*.json")):
        for r in json.loads(fp.read_text(encoding="utf-8"))["races"]:
            for h in r["results"]:
                sex[features.clean_horse_name(h["horse"])] = h.get("sex")
    out = {}
    for hid, (names, rows) in perf.items():
        for nm in names:
            key = features.clean_horse_name(nm)
            runs = [overseas.improve(r, r["ov_venue"], r["ov_name"], hid, sex.get(key)) for r in cj.overseas_runs(rows)]
            runs += cj.nar_runs(rows, hid)
            if runs:
                out[key] = sorted(runs, key=lambda x: x["date"])
    return out


def build(mode: str, runs: dict, races: set):
    features.EXTRA_RUNS = runs if mode != "base" else {}
    features.EXTRA_RUNS_RACES = races
    features.FOREIGN_FIX = {"rating": mode != "base", "people": mode != "base", "rating_all": mode == "ratingall"}
    features.RATING_INIT = load(ROOT / "data/overseas/rating_init.json")["coef"]
    features.WBRR = None if mode == "nowbrr" else load(ROOT / "data/overseas/wbrr.json")["foreign"]
    features.JOCKEY_WORLD = load(ROOT / "data/overseas/jockey_world.json")
    rows, _ = features.build_dataset(DATA)
    print("built", mode, len(rows), file=sys.stderr, flush=True)
    return rows


def matrix(rows):
    return np.array([[r.get(f, float("nan")) for f in FEATS] for r in rows], dtype=np.float64)


def main() -> None:
    # 外国馬のいるレースと、その馬の netkeiba の馬ID（WBRR を引くのに使う）
    ids = {}
    for hid, v in load(OUT / "probe" / "foreign_histories.json").items():
        ids[v["name"]] = hid
    orig_load = features.load_races

    def load_races(root):
        races = orig_load(root)
        for race in races:
            for h in race["runners"]:
                if features.is_foreign_trainer(h.get("trainer")) and h["horse"] in ids:
                    h["horse_id"] = ids[h["horse"]]
        return races

    features.load_races = load_races
    rows0 = build("base", {}, set())
    targets = {r["race_id"] for r in rows0 if r["date"][:4] in YEARS and features.is_foreign_trainer(r.get("trainer"))}
    n_jra: dict[str, int] = {}
    prior = {}
    for r in rows0:
        if features.is_foreign_trainer(r.get("trainer")):
            prior[(r["race_id"], r["horse"])] = n_jra.get(r["horse"], 0)
            n_jra[r["horse"]] = n_jra.get(r["horse"], 0) + 1
    keep = [r for r in rows0 if r["date"] >= TRAIN_FROM]
    X = matrix(keep)
    y = np.array([r["label"] for r in keep], float)
    year = np.array([r["date"][:4] for r in keep])
    # 人気ごとの3着内率（14頭以上のレース）。人気から見込める値
    size: dict[str, int] = {}
    for r in keep:
        size[r["race_id"]] = size.get(r["race_id"], 0) + 1
    pop: dict[int, list[int]] = {}
    for r in keep:
        if r.get("popularity") and size[r["race_id"]] >= 14:
            pop.setdefault(int(r["popularity"]), []).append(r["label"])
    del rows0, keep

    runs = extra_runs()
    test = {}
    for mode in ("now", "nowbrr", "ratingall"):
        rows = [r for r in build(mode, runs, targets) if r["race_id"] in targets]
        test[mode] = (rows, matrix(rows))

    pred = {m: np.zeros(len(test[m][0])) for m in test}
    for ty in YEARS:
        vy = str(int(ty) - 1)
        fit, val, tr = year < vy, year == vy, year < ty
        for seed in SEEDS:
            par = {**PARAMS, "seed": seed}
            b = lgb.train(par, lgb.Dataset(X[fit], y[fit]), 6000, valid_sets=[lgb.Dataset(X[val], y[val])],
                          callbacks=[lgb.early_stopping(100, verbose=False)])
            m = lgb.train(par, lgb.Dataset(X[tr], y[tr]), max(b.best_iteration, 50))
            for mode, (rows, Xt) in test.items():
                sel = np.array([r["date"][:4] == ty for r in rows])
                if not sel.any():
                    continue
                p = np.clip(m.predict(Xt[sel]), 1e-9, 1 - 1e-9)
                q = 1 / (1 + np.exp(-T * np.log(p / (1 - p))))
                rid = np.array([r["race_id"] for r, s in zip(rows, sel) if s])
                tot = {k: q[rid == k].sum() for k in set(rid)}
                pred[mode][sel] += q * 3 / np.array([tot[k] for k in rid]) / len(SEEDS)  # アプリと同じ：合計を3に
            print("fit", ty, seed, m.num_trees(), file=sys.stderr, flush=True)

    out = {}
    rows = test["now"][0]
    for mode, (mrows, _) in test.items():
        for i, r in enumerate(mrows):
            if not features.is_foreign_trainer(r.get("trainer")):
                continue
            key = f"{r['race_id']}:{r['horse']}"
            same = [pred[mode][j] for j, s in enumerate(mrows) if s["race_id"] == r["race_id"]]
            pl = pop.get(int(r["popularity"] or 0))
            e = out.setdefault(key, {"date": r["date"], "race_id": r["race_id"], "horse": r["horse"], "finish": r["finish"],
                                     "popularity": r["popularity"], "field": len(same), "top3": r["label"],
                                     "jra_runs_before": prior[(r["race_id"], r["horse"])],
                                     "overseas_runs": sum(1 for x in runs.get(r["horse"], []) if x["date"] < r["date"]),
                                     "pop_expect": round(float(np.mean(pl)), 4) if pl else None})
            e[mode] = {"prob": round(float(pred[mode][i]), 4), "rank": 1 + sum(1 for v in same if v > pred[mode][i])}
    res = {"runs": list(out.values())}
    (OUT / "probe" / "foreign_check.json").write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    for e in res["runs"]:
        print(e["date"], e["horse"], e["finish"], e["popularity"], e["now"], e["nowbrr"], e["ratingall"], file=sys.stderr)


if __name__ == "__main__":
    main()
