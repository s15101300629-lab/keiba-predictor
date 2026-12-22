"""有馬記念（2026-12-27）の登録馬の入力を、答え合わせ（check_jra_day.py）と同じ作り方で作る（調べもの用）.
netkeiba の馬ページが取れないため、出馬表（JRA の特別登録）＋成績表から作る。馬番は登録の並び（仮）、オッズなし。"""
from __future__ import annotations
import copy, json, math, re, shutil, sys, tempfile
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ml"))
import features  # noqa: E402
import check_jra_day as cj  # noqa: E402
from features import build_dataset  # noqa: E402
from train import DATA, OUT  # noqa: E402

RID, DATE = "202606050811", "2026-12-27"
# 特別登録（JRA 出走馬決定順一覧 2026/12/13 確定）から、ファン投票10頭＋外国馬＋賞金順5頭＝16頭（仮の出走馬）。
# 騎手・馬体重は前走の値（仮）。枠・馬番は仮で、予測は16通りに回して平均する（arima_shap.ts）
NAMES = ["ダノンデサイル", "ロブチェン", "クロワデュノール", "メイショウタバル", "レガレイラ", "ジュウリョクピエロ", "マスカレードボール",
         "アドマイヤテラ", "ファミリータイム", "エコロディノス", "ゴリアット（Goliath（GER））（仏）", "ヘデントール", "コスモキュランダ",
         "ヴェルテンベルク", "バステール", "スティンガーグラス"]
if len(sys.argv) > 2:
    NAMES = sys.argv[2].split(",")
KIN = {"ロブチェン": 56, "レガレイラ": 56, "ジュウリョクピエロ": 54, "バステール": 56, "シートゥサミット": 56, "アクアヴァーナル": 56}
last = {}
for fp in sorted((DATA / "json").glob("202[3456]/*.json")):
    for r in json.loads(fp.read_text(encoding="utf-8"))["races"]:
        for h in r["results"]:
            if (last.get(h["horse"]) or ("",))[0] < r["date"]:
                last[h["horse"]] = (r["date"], r["race_id"], h)
for fp in sorted((DATA.parent / "jra-results").glob("2026-12-*.json")):  # 成績表にまだない日
    for d in json.loads(fp.read_text(encoding="utf-8"))["days"]:
        for r in d["races"]:
            for h in r.get("results", []):
                if (last.get(h.get("horse")) or ("",))[0] < r.get("date", ""):
                    last[h["horse"]] = (r["date"], r["race_id"], h)
rh = json.loads((DATA.parent / "pedigree" / "all" / "race_horses.json").read_text(encoding="utf-8"))
out = []
for i, name in enumerate(NAMES):
    dt, prid, prev = last[name]
    hid = (rh.get(prid) or {}).get(str(prev.get("umaban")))
    age = int(prev["age"]) + (1 if dt < "2026-01-01" else 0)
    out.append({"waku": (i + 2) // 2, "umaban": i + 1, "horse": name, "horse_id": hid, "sex": prev["sex"], "age": age,
                "weight": float(KIN.get(name, 58)), "jockey": prev["jockey"], "jockey_mark": None, "owner": prev.get("owner"),
                "breeder": prev.get("breeder"), "trainer": prev["trainer"], "status": None, "body_weight": prev.get("body_weight"),
                "body_weight_diff": 0, "popularity": None, "time": None, "time_sec": 150.0 + 0.1 * i, "finish": i + 1,
                "corner_positions": [], "odds": None, "region": prev.get("region")})
    print(i + 1, name, hid, prev["jockey"], prev["trainer"], prev.get("body_weight"), dt, file=sys.stderr)
n = len(out)
race = {"race_no": 11, "race_name": "有馬記念（ＧⅠ）", "distance": 2500, "course": "芝・右", "surface": "芝",
        "going": sys.argv[1] if len(sys.argv) > 1 else "良", "weather": "晴", "prize": [500000000], "race_id": RID, "date": DATE, "kai": 5, "day": 8,
        "starters": n, "results": out, "conditions": "3歳以上"}
days = [{"file": "jra-html-2026-12-27-nakayama", "year": 2026, "kai": 5, "venue": "nakayama", "venue_code": "06", "venue_name": "中山",
         "day": 8, "date": DATE, "races": [race]}]
# ここから check_jra_day.main と同じ
cj.fill_course_letter(days, DATE)
# 海外・地方の交流重賞の走（クラウドで netkeiba の戦績から check_jra_day と同じ形で作ったもの。2026-12-23）
features.EXTRA_RUNS = json.loads((OUT / "probe" / "arima_extra_runs.json").read_text(encoding="utf-8"))
features.STATS_UNTIL = json.loads((OUT / "store.json").read_text(encoding="utf-8"))["lastDate"]  # アプリと同じ範囲
features.EXTRA_RUNS_RACES = {RID}
features.FOREIGN_FIX = {"rating": True, "people": True}
ri = DATA.parent / "overseas" / "rating_init.json"
features.RATING_INIT = json.loads(ri.read_text(encoding="utf-8"))["coef"] if ri.exists() else None
wb = DATA.parent / "overseas" / "wbrr.json"
features.WBRR = json.loads(wb.read_text(encoding="utf-8"))["foreign"] if wb.exists() else None
jw = DATA.parent / "overseas" / "jockey_world.json"
features.JOCKEY_WORLD = json.loads(jw.read_text(encoding="utf-8")) if jw.exists() else None
flat = [race]
tmp = Path(tempfile.mkdtemp()); root = tmp / "jra-seiseki"; (root / "json").mkdir(parents=True)
for y in (DATA / "json").iterdir():
    (root / "json" / y.name).mkdir()
    for fp in y.glob("*.json"):
        (root / "json" / y.name / fp.name).symlink_to(fp.resolve())
(root / "json" / "extra").mkdir()
# 12-13 以降の結果ページの分（成績表にまだない日）も足す
have = {r.get("date") for fp in (DATA / "json" / "2026").glob("*.json") for r in json.loads(fp.read_text(encoding="utf-8"))["races"]}
for fp in sorted((DATA.parent / "jra-results").glob("2026-12-*.json")):
    if fp.stem not in have and fp.stem < DATE:
        ds = json.loads(fp.read_text(encoding="utf-8"))["days"]; cj.repair_results(ds)
        for d in ds:
            (root / "json" / "extra" / (d["file"] + ".json")).write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
        print("add results", fp.stem, file=sys.stderr)
for d in days:
    (root / "json" / "extra" / (d["file"] + ".json")).write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
(tmp / "ml").symlink_to(OUT.resolve())
if (DATA.parent / "baba").exists(): (tmp / "baba").symlink_to((DATA.parent / "baba").resolve())
(tmp / "training").mkdir()
for p in (DATA.parent / "training").glob("*.jsonl"): (tmp / "training" / p.name).symlink_to(p.resolve())
ped_src = DATA.parent / "pedigree" / "all" / "runner_features.csv"
(tmp / "pedigree" / "all").mkdir(parents=True)
for rel in ("all/horses.json", "all/race_horses.json", "horses.json"):
    if (DATA.parent / "pedigree" / rel).exists():
        (tmp / "pedigree" / rel).symlink_to((DATA.parent / "pedigree" / rel).resolve())
lines = ped_src.read_text(encoding="utf-8").splitlines()
seen, meta = {}, {}
for d in (DATA / "json").glob("*/*.json"):
    for r in json.loads(d.read_text(encoding="utf-8"))["races"]:
        meta[r.get("race_id")] = (r.get("surface"), r.get("distance") or 0, r.get("date") or "")
for ln in lines[1:]:
    v = ln.split(","); seen.setdefault(v[2], []).append(v)
add = []
for h in out:
    cands = [v for v in seen.get(h["horse_id"], []) if meta.get(v[0], (None,))[0] == "芝"]
    if cands:
        best = min(cands, key=lambda v: (abs(meta[v[0]][1] - 2500), "".join(reversed(meta[v[0]][2]))))
        add.append(",".join([RID, str(h["umaban"])] + best[2:]))
    else:
        print("血統なし", h["horse"], file=sys.stderr)
(tmp / "pedigree" / "all" / "runner_features.csv").write_text("\n".join(lines + add) + "\n", encoding="utf-8")
rows_, _ = build_dataset(root)
rows_ = [r for r in rows_ if r["race_id"] == RID]
shutil.rmtree(tmp)
res = {}
for kind in ("", "_win", "_top2"):
    mk = json.loads((OUT / f"model{kind}.json").read_text(encoding="utf-8"))
    X = np.array([[r.get(f, float("nan")) for f in mk["features"]] for r in rows_], dtype=np.float64)
    res[kind or "top3"] = cj.predict(mk, X).tolist()
    if kind == "_win":
        res["inputRows"] = [[None if (isinstance(v, float) and math.isnan(v)) else float(v) for v in x] for x in X]
        res["features"] = mk["features"]
# 枠・馬番は仮なので、16通りに回して（馬 i を i+k 番の枠に）補正・合計をそろえた確率を平均する
cal = json.loads((OUT / "calibration.json").read_text(encoding="utf-8"))
GATE = ["waku", "umaban", "umaban_ratio"]
avg = {}
for kind, key, tot in (("", "top3", 3), ("_top2", "top2", 2), ("_win", "win", 1)):
    mk = json.loads((OUT / f"model{kind}.json").read_text(encoding="utf-8"))
    X = np.array([[r.get(f, float("nan")) for f in mk["features"]] for r in rows_], dtype=np.float64)
    gi = [mk["features"].index(f) for f in GATE if f in mk["features"]]
    acc = np.zeros(len(X))
    for k in range(len(X)):
        Xk = X.copy()
        for i in range(len(X)):
            Xk[i, gi] = X[(i + k) % len(X), gi]
        p = cj.predict(mk, Xk)
        q = 1 / (1 + np.exp(-cal[key] * np.log(p / (1 - p))))
        acc += q * tot / q.sum()
    avg[key] = (acc / len(X)).tolist()
res["gate_avg"] = avg
res["horses"] = [r["horse"] for r in rows_]
res["umaban"] = [r["umaban"] for r in rows_]
(OUT / "probe" / f"{RID}_rows.json").write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
print("海外の走を足した馬", [(k, len(v)) for k, v in features.EXTRA_RUNS.items() if k in {r["horse"] for r in rows_}], file=sys.stderr)
print("saved", len(rows_), file=sys.stderr)
