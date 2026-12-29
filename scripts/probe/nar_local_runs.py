"""地方の重賞・一般戦（交流重賞以外）の走にも能力指数の見積もりを付ける（東京大賞典 2026 の調べもの用。検証していない）.
既知の能力指数（JRA の走＋data/nar/runs.json）を持つ馬を物差しに、同じレースの馬へ広げる（3回くり返す）。1着賞金は netkeiba のレース結果の値。
    python scripts/probe/nar_local_runs.py need.json 出力.json"""
import json, sys, re, hashlib, statistics as st
from datetime import date
from pathlib import Path
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / "scripts" / "ml"))
import collect_nar_races as c
need = json.load(open(sys.argv[1]))
d = json.load(open(R / "data/nar/runs.json")); K = d["meta"]["k"]
store = json.load(open(R / "data/ml/store.json"))
fields = store["runFields"]; print(fields if isinstance(fields, list) else type(fields))
known = {}  # 馬名 -> [(日付, ab)]
names = {h["horse_id"]: h["horse"] for r in json.load(open(R / "data/nar/races.json")).values() for h in r["runners"]}
races = {}
for rid in need:
    t = open("/tmp/nkcache/" + hashlib.md5(f"https://db.netkeiba.com/race/{rid}/".encode()).hexdigest(), "rb").read().decode("utf-8", "replace")
    p = c.parse(t); m = re.findall(r">\s*([\d,]+\.\d)\s*</td>", t[t.find("race_table_01"):])
    p["prize"] = max((float(x.replace(",", "")) for x in m if float(x.replace(",", "")) > 45), default=None)
    p["date"] = f"{rid[:4]}-{rid[6:8]}-{rid[8:10]}"; races[rid] = p
    for h in p["runners"]: names[h["horse_id"]] = h["horse"]
for hid, n in names.items():
    v = [(r[0], r[17]) for r in store["horses"].get(n, []) if r[2] == 1 and r[17] is not None]
    v += [(dt, x["ab"]) for dt, x in d["runs"].get(hid, {}).items() if x["ab"] is not None]
    known[hid] = dict(v)
days = lambda a, b: abs((date.fromisoformat(a) - date.fromisoformat(b)).days)
est = {}
for it in range(3):
    new = {}
    for rid, p in races.items():
        fin = [h for h in p["runners"] if h["finish"] and h["time"]]; wt = min(h["time"] for h in fin); cs = []
        for h in fin:
            xs = [(days(dt, p["date"]), a) for dt, a in known.get(h["horse_id"], {}).items() if days(dt, p["date"]) <= 400]
            xs += [(days(races[o]["date"], p["date"]), e[h["horse_id"]]) for o, e in est.items() if o != rid and h["horse_id"] in e and days(races[o]["date"], p["date"]) <= 400]
            if xs:
                a = st.median(a for _, a in sorted(xs)[:5])
                cs.append(a + (h["time"] - wt) / p["distance"] * 1000 + K * ((h["weight"] or 55) - 55))
        if cs:
            C = st.median(cs)
            new[rid] = {h["horse_id"]: C - (h["time"] - wt) / p["distance"] * 1000 - K * ((h["weight"] or 55) - 55) for h in fin}; p["c"], p["n"] = C, len(cs)
    est = new
ids = {e[3] for e in json.load(open("/tmp/entries.json"))}
for rid, p in races.items():
    print(rid, p["name"], p["prize"], "c", round(p.get("c", 9), 2), p.get("n"))
    fin = [h for h in p["runners"] if h["finish"] and h["time"]]; wt = min(h["time"] for h in fin)
    ag = [h["agari"] for h in fin if h["agari"]]; m = sum(ag) / len(ag) if ag else None
    l3 = sum(p["laps"][-3:]) if len(p["laps"]) >= 3 else None
    e0 = min((h["time"] - h["agari"] for h in fin if h["agari"]), default=None)
    for h in p["runners"]:
        if h["horse_id"] not in ids: continue
        pos = [int(x) for x in (h["corners"] or "").split("-") if x.isdigit()]
        x = dict(time_diff=None, ab=None, tidx=None, ag_dev=None, ag_rank=None, early_gap=None, fade=None, pos_first=pos[0] if pos else None, pos_last=pos[-1] if pos else None, prize=p["prize"])
        if h["finish"] and h["time"]:
            x["time_diff"] = round(h["time"] - wt, 1); a = est.get(rid, {}).get(h["horse_id"])
            if a is not None: x["ab"] = round(a, 4); x["tidx"] = round(a + K * (h["weight"] - 55), 4)
            if h["agari"] and l3: x.update(ag_dev=m - h["agari"], ag_rank=(1 + sorted(ag).index(h["agari"])) / len(ag), early_gap=h["time"] - h["agari"] - e0, fade=h["agari"] - l3)
        d["runs"].setdefault(h["horse_id"], {})[p["date"]] = x
        print("    ", h["horse"], h["finish"], x["ab"])
json.dump(d, open(sys.argv[2], "w"))
