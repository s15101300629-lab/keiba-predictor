"""答え合わせの入力の直し（2026-11-30、指示1）の前と後の比較。
    cd scripts/ml && python day_fix_report.py 直す前のcommit  → data/ml/day_fix_report.json
入力（data/ml/day_check/inputs）と買い方の成績（data/ml/day_bets）を、git の前の版と今の版で比べる."""
import gzip, io, json, math, re, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BEFORE = sys.argv[1]


def load(rel: str, rev: str | None):
    if rev is None:
        p = ROOT / rel
        return p.read_bytes() if p.exists() else None
    r = subprocess.run(["git", "show", f"{rev}:{rel}"], cwd=ROOT, capture_output=True)
    return r.stdout if r.returncode == 0 else None


def stats(rev):
    dates = sorted(p.name[:10] for p in (ROOT / "data/ml/day_check/inputs").glob("*.json.gz"))
    acc = {k: {"races": 0, "hit": 0, "pop": 0, "w1": 0, "t1": 0, "ll": 0.0, "n": 0, "ped": 0, "hon_w": 0, "hon_n": 0,
               "own_win": [], "own_other": []} for k in ("all", "shinba")}
    for d in dates:
        b = load(f"data/ml/day_check/inputs/{d}.json.gz", rev)
        if not b:
            continue
        inp = json.load(gzip.open(io.BytesIO(b), "rt", encoding="utf-8"))
        feats = inp["features"]
        io_ = feats.index("owner_n_y") if "owner_n_y" in feats else None
        ip = feats.index("ped_top3") if "ped_top3" in feats else None
        bets = load(f"data/ml/day_bets/{d}.json", rev)
        marks = {r["race_id"]: r for r in json.loads(bets)["races"]} if bets else {}
        for r in inp["races"]:
            hs = [h for h in r["horses"] if h["finish"] is not None or True]
            sh = bool(re.search("新馬|メイクデビュー", r["race_name"]))
            for k in ("all", "shinba") if sh else ("all",):
                a = acc[k]
                a["races"] += 1
                s = sum(h["top3"] for h in hs)
                order = sorted(hs, key=lambda h: -h["top3"])
                pop = sorted([h for h in hs if h.get("odds")], key=lambda h: h["odds"])
                top = {h["n"] for h in hs if h["finish"] and h["finish"] <= 3}
                a["hit"] += len(top & {h["n"] for h in order[:3]})
                a["pop"] += len(top & {h["n"] for h in pop[:3]})
                a["w1"] += order[0]["finish"] == 1
                a["t1"] += bool(order[0]["finish"] and order[0]["finish"] <= 3)
                for h in hs:
                    p = min(max(3 * h["top3"] / s, 1e-6), 1 - 1e-6)
                    y = bool(h["finish"] and h["finish"] <= 3)
                    a["ll"] -= math.log(p if y else 1 - p)
                    a["n"] += 1
                    a["ped"] += ip is not None and h["x"][ip] is not None
                    if io_ is not None and sh:
                        v = h["x"][io_] or 0
                        (a["own_win"] if h["finish"] == 1 else a["own_other"]).append(v)
                m = marks.get(r["race_id"])
                if m:
                    hon = [x for x in m["marks"] if x["mark"] == "◎"]
                    if hon:
                        a["hon_n"] += 1
                        a["hon_w"] += hon[0]["finish"] == 1
    out = {}
    for k, a in acc.items():
        out[k] = {"races": a["races"], "ai_top3_hit": round(a["hit"] / (3 * a["races"]), 4), "pop_top3_hit": round(a["pop"] / (3 * a["races"]), 4),
                  "ai1_win": round(a["w1"] / a["races"], 4), "ai1_top3": round(a["t1"] / a["races"], 4), "logloss": round(a["ll"] / a["n"], 4),
                  "ped_coverage": round(a["ped"] / a["n"], 3), "hon_win": round(a["hon_w"] / max(a["hon_n"], 1), 4), "hon_races": a["hon_n"]}
        if a["own_win"]:
            out[k]["owner_n_y_winner"] = round(sum(a["own_win"]) / len(a["own_win"]), 1)
            out[k]["owner_n_y_others"] = round(sum(a["own_other"]) / len(a["own_other"]), 1)
    tot = {}
    for d in dates:  # 買い方の成績（確率順・期待値順・☆）の全券種の回収率
        b = load(f"data/ml/day_bets/{d}.json", rev)
        if not b:
            continue
        for r in json.loads(b)["races"]:
            for kind, bt in (r.get("bets") or {}).items():
                for t, lst in bt.items():
                    for x in lst:
                        z = tot.setdefault(kind, [0, 0])
                        z[0] += 100
                        z[1] += x.get("pay", 0) or 0
    out["bets_return"] = {k: round(v[1] / v[0], 4) for k, v in tot.items() if v[0]}
    return out


res = {"before": stats(BEFORE), "after": stats(None)}
(ROOT / "data/ml/day_fix_report.json").write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print(json.dumps(res, ensure_ascii=False, indent=1))
