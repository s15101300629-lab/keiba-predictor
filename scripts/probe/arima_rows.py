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
# 馬場：カンマ区切りなら、同じ日の別のレース（race_id の末尾違い）として1回でまとめて作る。ファイルは _rows_馬場.json
GOINGS = sys.argv[1].split(",") if len(sys.argv) > 1 else ["良"]
RIDS = {g: RID if i == 0 else f"{RID[:-2]}{90 + i}" for i, g in enumerate(GOINGS)}
# 特別登録（JRA 出走馬決定順一覧 2026/12/13 確定）から、ファン投票10頭＋外国馬＋賞金順5頭＝16頭（仮の出走馬）。
# 馬体重は前走の値（仮）。枠・馬番は仮で、arima_predict.py で決まった馬番に置き換える（決まる前は16通りの平均）
NAMES = ["ダノンデサイル", "ロブチェン", "クロワデュノール", "メイショウタバル", "レガレイラ", "ジュウリョクピエロ", "マスカレードボール",
         "アドマイヤテラ", "ファミリータイム", "エコロディノス", "ゴリアット（Goliath（GER））（仏）", "ヘデントール", "コスモキュランダ",
         "ヴェルテンベルク", "バステール", "スティンガーグラス"]
if len(sys.argv) > 2:
    NAMES = sys.argv[2].split(",")
KIN = {"ロブチェン": 56, "レガレイラ": 56, "ジュウリョクピエロ": 54, "バステール": 56, "シートゥサミット": 56, "アクアヴァーナル": 56}
# 騎手：JRA の出馬表（2026-12-24 発表）。成績表の書き方（外国人騎手は国名つき）にそろえる
JOCKEY = {"アドマイヤテラ": "岩田康誠", "ヴェルテンベルク": "横山典弘", "エコロディノス": "田口貫太", "クロワデュノール": "C.デムーロ", "コスモキュランダ": "丹内祐次",
          "ゴリアット（Goliath（GER））（仏）": "C.スミヨン", "ジュウリョクピエロ": "今村聖奈", "スティンガーグラス": "T.マーカンド", "ダノンデサイル": "戸崎圭太",
          "バステール": "川田将雅", "ファミリータイム": "菅原明良", "ヘデントール": "A.プーシャン", "マスカレードボール": "C.ルメール", "メイショウタバル": "武豊",
          "レガレイラ": "岩田望来", "ロブチェン": "松山弘平"}
last, jnames = {}, {}
for fp in sorted((DATA / "json").glob("202[3456]/*.json")):
    for r in json.loads(fp.read_text(encoding="utf-8"))["races"]:
        for h in r["results"]:
            if h.get("jockey") and r["date"] >= jnames.get(h["jockey"], ""):
                jnames[h["jockey"]] = r["date"]
            if (last.get(h["horse"]) or ("",))[0] < r["date"]:
                last[h["horse"]] = (r["date"], r["race_id"], h)
for fp in sorted((DATA.parent / "jra-results").glob("2026-12-*.json")):  # 成績表にまだない日
    for d in json.loads(fp.read_text(encoding="utf-8"))["days"]:
        for r in d["races"]:
            for h in r.get("results", []):
                if (last.get(h.get("horse")) or ("",))[0] < r.get("date", ""):
                    last[h["horse"]] = (r["date"], r["race_id"], h)
def full_jockey(short: str) -> str:
    c = sorted((n for n in jnames if n == short or n.startswith(short + "(")), key=lambda n: jnames[n], reverse=True)
    if not c:
        print("::warning::成績表にない騎手", short, file=sys.stderr)
    return c[0] if c else short


rh = json.loads((DATA.parent / "pedigree" / "all" / "race_horses.json").read_text(encoding="utf-8"))
out = []
for i, name in enumerate(NAMES):
    dt, prid, prev = last[name]
    hid = (rh.get(prid) or {}).get(str(prev.get("umaban")))
    age = int(prev["age"]) + (1 if dt < "2026-01-01" else 0)
    out.append({"waku": (i + 2) // 2, "umaban": i + 1, "horse": name, "horse_id": hid, "sex": prev["sex"], "age": age,
                "weight": float(KIN.get(name, 58)), "jockey": full_jockey(JOCKEY[name]), "jockey_mark": None, "owner": prev.get("owner"),
                "breeder": prev.get("breeder"), "trainer": prev["trainer"], "status": None, "body_weight": prev.get("body_weight"),
                "body_weight_diff": 0, "popularity": None, "time": None, "time_sec": 150.0 + 0.1 * i, "finish": i + 1,
                "corner_positions": [], "odds": None, "region": prev.get("region")})
    print(i + 1, name, hid, full_jockey(JOCKEY[name]), "（前走", prev["jockey"], "）", prev["trainer"], prev.get("body_weight"), dt, file=sys.stderr)
n = len(out)
race = {"race_no": 11, "race_name": "有馬記念（ＧⅠ）", "distance": 2500, "course": "芝・右", "surface": "芝",
        "going": GOINGS[0], "weather": "晴", "prize": [500000000], "race_id": RID, "date": DATE, "kai": 5, "day": 8,
        "starters": n, "results": out, "conditions": "3歳以上"}
days = [{"file": "jra-html-2026-12-27-nakayama", "year": 2026, "kai": 5, "venue": "nakayama", "venue_code": "06", "venue_name": "中山",
         "day": 8, "date": DATE, "races": [{**copy.deepcopy(race), "going": g, "race_id": RIDS[g], "race_no": 11 + i} for i, g in enumerate(GOINGS)]}]
# ここから check_jra_day.main と同じ
cj.fill_course_letter(days, DATE)
# 海外・地方の交流重賞の走（クラウドで netkeiba の戦績から check_jra_day と同じ形で作ったもの。2026-12-23）
features.EXTRA_RUNS = json.loads((OUT / "probe" / "arima_extra_runs.json").read_text(encoding="utf-8"))
features.STATS_UNTIL = json.loads((OUT / "store.json").read_text(encoding="utf-8"))["lastDate"]  # アプリと同じ範囲
features.EXTRA_RUNS_RACES = set(RIDS.values())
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
        add += [",".join([rid, str(h["umaban"])] + best[2:]) for rid in RIDS.values()]
    else:
        print("血統なし", h["horse"], file=sys.stderr)
(tmp / "pedigree" / "all" / "runner_features.csv").write_text("\n".join(lines + add) + "\n", encoding="utf-8")
rows_, _ = build_dataset(root)
shutil.rmtree(tmp)
feats = json.loads((OUT / "pre" / "model.json").read_text(encoding="utf-8"))["features"]  # 調教タイムの公開前用（252項目）
for g, rid in RIDS.items():
    rs = [r for r in rows_ if r["race_id"] == rid]
    assert len(rs) == n, (g, len(rs))
    res = {"features": feats, "horses": [r["horse"] for r in rs], "umaban": [r["umaban"] for r in rs],
           "inputRows": [[None if (isinstance(v, float) and math.isnan(v)) else float(v) for v in (r.get(f, float("nan")) for f in feats)] for r in rs]}
    print(g, "海外の走を足した馬", [(k, len(v)) for k, v in features.EXTRA_RUNS.items() if k in res["horses"]], file=sys.stderr)
    name = f"{RID}_rows.json" if len(GOINGS) == 1 else f"{RID}_rows_{g}.json"
    (OUT / "probe" / name).write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    print("saved", name, len(rs), file=sys.stderr)
