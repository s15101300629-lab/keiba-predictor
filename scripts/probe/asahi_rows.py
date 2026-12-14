"""朝日杯FS（2026-12-20）の登録馬の入力を、答え合わせ（check_jra_day.py）と同じ作り方で作る（調べもの用）.
netkeiba の馬ページが取れないため、出馬表（登録の段階）＋成績表から作る。馬番は出馬表の並び（仮）、オッズなし。"""
from __future__ import annotations
import copy, json, math, re, shutil, sys, tempfile
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ml"))
import features  # noqa: E402
import check_jra_day as cj  # noqa: E402
from features import build_dataset  # noqa: E402
from train import DATA, OUT  # noqa: E402

RID, DATE = "202609050611", "2026-12-20"
s = (OUT / "probe" / f"{RID}_shutuba.html").read_text(encoding="utf-8", errors="replace")
rows = re.findall(r'<tr[^>]*class="HorseList[^"]*"[^>]*>(.*?)</tr>', s, re.S)
# 成績表から、騎手・調教師の略称→正式名、馬ごとの最後の行
last, jockeys, trainers = {}, {}, {}
for fp in sorted((DATA / "json").glob("202[56]/*.json")):
    for r in json.loads(fp.read_text(encoding="utf-8"))["races"]:
        for h in r["results"]:
            last[h["horse"]] = (r["date"], h)
            if h.get("jockey"): jockeys[h["jockey"]] = r["date"]
            if h.get("trainer"): trainers[h["trainer"]] = r["date"]
import unicodedata
def _n(x): return re.sub(r"[ .・]", "", unicodedata.normalize("NFKC", x))
def full(short, names):
    c = [n for n in names if _n(n).startswith(_n(short)) or _n(n).endswith(_n(short))]
    c.sort(key=lambda n: names[n], reverse=True)
    return c[0] if c else short
out = []
for i, r in enumerate(rows):
    t = [x.strip() for x in re.sub(r"<[^>]+>", "\n", r).split("\n") if x.strip()]
    hid = re.search(r"horse/(\d{10})", r).group(1)
    sa = next(x for x in t if re.fullmatch(r"[牡牝セ]\d", x))
    k = t.index(sa)
    name, kin, jk = t[k - 1], float(t[k + 1]), t[k + 2]
    tr = t[k + 4]
    prev = last.get(name, (None, {}))[1]
    out.append({"waku": None, "umaban": i + 1, "horse": name, "horse_id": hid, "sex": sa[0], "age": int(sa[1]), "weight": kin,
                "jockey": full(jk, jockeys), "jockey_mark": None, "owner": prev.get("owner"), "breeder": prev.get("breeder"),
                "trainer": full(tr, trainers), "status": None, "body_weight": prev.get("body_weight"), "body_weight_diff": 0,
                "popularity": None, "time": None, "time_sec": 96.0 + 0.1 * i, "finish": i + 1, "corner_positions": [], "odds": None})
n = len(out)
for h in out:  # 枠番（18頭立ての並べ方に近い形。仮）
    h["waku"] = min(8, 1 + (h["umaban"] - 1) * 8 // n)
race = {"race_no": 11, "race_name": "朝日杯フューチュリティステークス（ＧⅠ）", "distance": 1600, "course": "芝・右・外", "surface": "芝",
        "going": sys.argv[1] if len(sys.argv) > 1 else "良", "weather": "晴", "prize": [70000000], "race_id": RID, "date": DATE, "kai": 5, "day": 6,
        "starters": n, "results": out, "conditions": "2歳"}
days = [{"file": "jra-html-2026-12-20-hanshin", "year": 2026, "kai": 5, "venue": "hanshin", "venue_code": "09", "venue_name": "阪神",
         "day": 6, "date": DATE, "races": [race]}]
for h in out: print(h["umaban"], h["horse"], h["jockey"], h["trainer"], h["owner"], h["body_weight"], file=sys.stderr)
# ここから check_jra_day.main と同じ
cj.fill_course_letter(days, DATE)
features.EXTRA_RUNS = {}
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
        best = min(cands, key=lambda v: (abs(meta[v[0]][1] - 1600), "".join(reversed(meta[v[0]][2]))))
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
res["horses"] = [r["horse"] for r in rows_]
res["umaban"] = [r["umaban"] for r in rows_]
(OUT / "probe" / f"{RID}_rows.json").write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
print("saved", len(rows_), file=sys.stderr)
