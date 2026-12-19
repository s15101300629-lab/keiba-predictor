"""Supabase の odds_snapshots に溜まった発走前オッズを数え、予想に使えるかを見る（2026-12-19、依頼者の指示「調べて」）.

    python scripts/odds/odds_coverage.py   # → data/ml/odds_coverage/summary.json（数え上げと集計だけ。オッズの生の値は書かない）

1. 取れた量：日ごと・source ごとのレース数、発走の何分前に取れたか（発走時刻は JRA 成績表 data/jra-seiseki）
2. 確定オッズと比べた当たりやすさ：day_check の入力（着順・確定単勝・AI の確率）があるレースで、
   source ごとの単勝オッズから作った市場の勝率・3着以内確率の logloss と、AI と合わせた確率の logloss（係数は value_combine.json のまま）
3. 朝→5分前のオッズの動きに、5分前のオッズにない情報があるか（条件付きロジットに動きを足して尤度が上がるか。日ごとに外して当てはめ）
環境変数：SUPABASE_URL・SUPABASE_SERVICE_ROLE_KEY。
"""

from __future__ import annotations

import gzip
import json
import os
import sys
from collections import Counter, defaultdict
from datetime import datetime
from zoneinfo import ZoneInfo
from pathlib import Path

import numpy as np
import requests
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "ml"))
from backtest_value import harville_top3  # noqa: E402

SOURCES = ["actions-prev", "actions-morning", "actions-15", "actions-5"]


def fetch_rows() -> list[dict]:
    url = os.environ["SUPABASE_URL"].strip().rstrip("/").removesuffix("/rest/v1")
    key = os.environ["SUPABASE_SERVICE_ROLE_KEY"].strip()
    h = {"apikey": key, **({"Authorization": f"Bearer {key}"} if key.startswith("eyJ") else {})}
    rows, off, step = [], 0, 500
    while True:
        r = requests.get(f"{url}/rest/v1/odds_snapshots", headers=h, timeout=120, params={
            "select": "race_id,fetched_at_jst,status,source,win", "order": "id.asc", "limit": str(step), "offset": str(off)})
        r.raise_for_status()
        part = r.json()
        rows += part
        if len(part) < step:
            return rows
        off += step


def seiseki_races() -> dict:
    out = {}
    for f in sorted((ROOT / "data" / "jra-seiseki" / "json" / "2026").glob("*.json")):
        d = json.loads(f.read_text())
        for r in d.get("races") or []:
            if r.get("race_id") and r.get("date") and r.get("start_time"):
                out[r["race_id"]] = {"date": r["date"], "start": r["start_time"], "obstacle": "障害" in str(r.get("course") or "") + str(r.get("surface") or "")}
    return out


def day_inputs() -> dict:
    out = {}
    for f in sorted((ROOT / "data" / "ml" / "day_check" / "inputs").glob("*.json.gz")):
        for r in json.loads(gzip.decompress(f.read_bytes()))["races"]:
            out[r["race_id"]] = r
    return out


def win_probs(win: dict, nums: list[int]) -> np.ndarray | None:
    o = []
    for n in nums:
        v = (win or {}).get(str(n))
        mn = v.get("min") if isinstance(v, dict) else v
        if not mn or mn <= 0:
            return None
        o.append(1 / float(mn))
    o = np.array(o)
    return o / o.sum()


def logit(p):
    return np.log(p / (1 - p))


def mkt_top3(pw: np.ndarray, vc: dict) -> np.ndarray:
    t = np.clip(harville_top3(pw), 1e-4, 1 - 1e-4)
    m = vc["market_only"]
    q = 1 / (1 + np.exp(-(m["market"] * logit(t) + m["intercept"])))
    return np.clip(q * min(3, len(q)) / q.sum(), 1e-4, 1 - 1e-4)


def comb_top3(ai3: np.ndarray, pw: np.ndarray, vc: dict) -> np.ndarray:
    t = np.clip(harville_top3(pw), 1e-4, 1 - 1e-4)
    c = vc["combined"]
    q = 1 / (1 + np.exp(-(c["ai"] * logit(ai3) + c["market"] * logit(t) + c["intercept"])))
    return np.clip(q * min(3, len(q)) / q.sum(), 1e-4, 1 - 1e-4)


def comb_win(aiw: np.ndarray, pw: np.ndarray, vc: dict) -> np.ndarray:
    z = vc["win"]["ai"] * np.log(np.clip(aiw, 1e-6, 1)) + vc["win"]["market"] * np.log(np.clip(pw, 1e-6, 1))
    e = np.exp(z - z.max())
    return e / e.sum()


def ll_bin(p, y):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).sum())


def boot(diff_by_race: np.ndarray, n_by_race: np.ndarray, rng) -> list[float]:
    idx = rng.integers(0, len(diff_by_race), (2000, len(diff_by_race)))
    s = diff_by_race[idx].sum(1) / n_by_race[idx].sum(1)
    return [round(float(np.percentile(s, 2.5)), 5), round(float(np.percentile(s, 97.5)), 5)]


def main() -> None:
    rows = fetch_rows()
    sei = seiseki_races()
    inp = day_inputs()
    vc = json.loads((ROOT / "data" / "ml" / "value_combine.json").read_text())
    rng = np.random.default_rng(0)

    by_src = Counter(r["source"] for r in rows)
    snaps: dict[tuple[str, str], dict] = {}  # (race_id, source) → 最初に保存した行（同じものが2行あれば先の方）
    dup = Counter()
    for r in rows:
        k = (r["race_id"], r["source"])
        if k in snaps:
            dup[r["source"]] += 1
            continue
        snaps[k] = r

    # 1. 取れた量（日ごと）
    dates = sorted({r["fetched_at_jst"][:10] for r in rows})
    first = min((sei[rid]["date"] for (rid, s) in snaps if rid in sei and s.startswith("actions")), default=None)
    per_day = []
    mins_before = defaultdict(list)
    for d in sorted({v["date"] for v in sei.values() if first and v["date"] >= first}):
        rids = [rid for rid, v in sei.items() if v["date"] == d]
        row = {"date": d, "races": len(rids)}
        for s in SOURCES:
            got = [rid for rid in rids if (rid, s) in snaps]
            row[s] = len(got)
            if s in ("actions-15", "actions-5"):
                late = 0
                for rid in got:
                    st = datetime.fromisoformat(f"{d}T{sei[rid]['start']}:00")
                    ft = datetime.fromisoformat(snaps[(rid, s)]["fetched_at_jst"].replace(" ", "T"))
                    m = (st - ft).total_seconds() / 60
                    mins_before[s].append(m)
                    nominal = int(s.split("-")[1])
                    late += m < nominal - 2
                row[s + "_late2min"] = late
        miss5 = sorted(int(rid[-2:]) for rid in rids if (rid, "actions-5") not in snaps)
        row["missing_5_race_no"] = dict(Counter(miss5))
        per_day.append(row)
    # 成績表がまだない日：その日に1行でもあるレースを全体として数える（発走時刻がないので何分前かは出さない）
    known = {v["date"] for v in sei.values()}
    for d in sorted({r["fetched_at_jst"][:10] for r in rows if r["source"].startswith("actions")}):
        rids = sorted({rid for (rid, s) in snaps if s.startswith("actions") and s != "actions-prev" and snaps[(rid, s)]["fetched_at_jst"][:10] == d})
        if not rids or d in known or (first and d < first):
            continue
        row = {"date": d, "races_seen": len(rids), "no_seiseki": True}
        for s in SOURCES:
            row[s] = sum((rid, s) in snaps for rid in rids)
        row["missing_5_race_no"] = dict(Counter(int(rid[-2:]) for rid in rids if (rid, "actions-5") not in snaps))
        per_day.append(row)
    timing = {s: {"n": len(v), "min": round(min(v), 1), "p10": round(float(np.percentile(v, 10)), 1), "median": round(float(np.median(v)), 1),
                  "max": round(max(v), 1)} for s, v in mins_before.items() if v}

    # 2. 確定オッズと比べる（day_check の入力があるレース。平地だけ）
    recs = []  # レースごと
    for rid, r in inp.items():
        hs = r["horses"]
        if isinstance(hs, str):
            continue
        hs = [h for h in hs if h.get("finish") and h.get("odds") and h.get("win") and h.get("top3")]
        if len(hs) < 5:
            continue
        nums = [int(h["n"]) for h in hs]
        fin = np.array([h["finish"] for h in hs])
        yw, y3 = (fin == 1).astype(float), (fin <= 3).astype(float)
        if yw.sum() != 1:
            continue
        aiw = np.array([h["win"] for h in hs]); aiw = aiw / aiw.sum()
        ai3 = np.array([h["top3"] for h in hs]); ai3 = np.clip(ai3 * 3 / ai3.sum(), 1e-4, 1 - 1e-4)
        pw = {"final": win_probs({str(h["n"]): h["odds"] for h in hs}, nums)}
        for s in SOURCES:
            if (rid, s) in snaps:
                pw[s] = win_probs(snaps[(rid, s)]["win"], nums)
        pw = {k: v for k, v in pw.items() if v is not None}
        recs.append(dict(rid=rid, date=r["date"], yw=yw, y3=y3, aiw=aiw, ai3=ai3, pw=pw, n=len(hs)))

    def metrics(src: str, sub: list[dict]) -> dict:
        out = {}
        for name, f in [("win_market", lambda x: float(-np.log(x["pw"][src][x["yw"] == 1][0]))),
                        ("win_combined", lambda x: float(-np.log(comb_win(x["aiw"], x["pw"][src], vc)[x["yw"] == 1][0]))),
                        ("top3_market", lambda x: ll_bin(mkt_top3(x["pw"][src], vc), x["y3"])),
                        ("top3_combined", lambda x: ll_bin(comb_top3(x["ai3"], x["pw"][src], vc), x["y3"]))]:
            v = np.array([f(x) for x in sub])
            denom = np.ones(len(sub)) if name.startswith("win") else np.array([x["n"] for x in sub], float)
            out[name] = (v, denom)
        return out

    compare = {}
    for s in SOURCES:
        sub = [x for x in recs if s in x["pw"] and "final" in x["pw"]]
        if len(sub) < 20:
            compare[s] = {"races": len(sub)}
            continue
        ms, mf = metrics(s, sub), metrics("final", sub)
        res = {"races": len(sub), "days": len({x["date"] for x in sub})}
        for k in ms:
            vs, dn = ms[k]; vf, _ = mf[k]
            res[k] = {"this": round(float(vs.sum() / dn.sum()), 5), "final": round(float(vf.sum() / dn.sum()), 5),
                      "diff": round(float((vs - vf).sum() / dn.sum()), 5), "ci95": boot(vs - vf, dn, rng)}
        ai3 = np.array([ll_bin(x["ai3"], x["y3"]) for x in sub]); dn = np.array([x["n"] for x in sub], float)
        res["top3_ai_only"] = round(float(ai3.sum() / dn.sum()), 5)
        # 1番人気の勝率（このオッズで1番人気だった馬）
        res["fav_win_rate"] = round(float(np.mean([x["yw"][np.argmax(x["pw"][s])] for x in sub])), 4)
        res["fav_win_rate_final"] = round(float(np.mean([x["yw"][np.argmax(x["pw"]["final"])] for x in sub])), 4)
        compare[s] = res

    # 3. 朝→5分前の動き：p ∝ exp(a log AI + b log 市場5分前 + c (log 市場5分前 − log 市場朝))。日ごとに外して当てはめ、外した日で logloss
    sub = [x for x in recs if "actions-5" in x["pw"] and "actions-morning" in x["pw"]]
    drift = {"races": len(sub), "days": len({x["date"] for x in sub})}
    if len(sub) >= 50:
        def feats(x, with_move):
            l5 = np.log(np.clip(x["pw"]["actions-5"], 1e-6, 1))
            cols = [np.log(np.clip(x["aiw"], 1e-6, 1)), l5]
            if with_move:
                cols.append(l5 - np.log(np.clip(x["pw"]["actions-morning"], 1e-6, 1)))
            return np.stack(cols, 1)

        def nll(w, xs, with_move):
            s = 0.0
            for x in xs:
                z = feats(x, with_move) @ w
                s -= z[x["yw"] == 1][0] - (z.max() + np.log(np.exp(z - z.max()).sum()))
            return s

        days = sorted({x["date"] for x in sub})
        per = {False: np.zeros(len(sub)), True: np.zeros(len(sub))}
        coef = []
        for d in days:
            tr = [x for x in sub if x["date"] != d]
            te = [i for i, x in enumerate(sub) if x["date"] == d]
            for wm in (False, True):
                w = minimize(nll, np.array([0.1, 1.0] + ([0.0] if wm else [])), args=(tr, wm), method="BFGS").x
                if wm:
                    coef.append([round(float(c), 3) for c in w])
                for i in te:
                    z = feats(sub[i], wm) @ w
                    per[wm][i] = -(z[sub[i]["yw"] == 1][0] - (z.max() + np.log(np.exp(z - z.max()).sum())))
        d = per[True] - per[False]
        wall = minimize(nll, np.array([0.1, 1.0, 0.0]), args=(sub, True), method="BFGS").x
        drift.update({"win_logloss_without_move": round(float(per[False].mean()), 5), "win_logloss_with_move": round(float(per[True].mean()), 5),
                      "diff": round(float(d.mean()), 5), "ci95": boot(d, np.ones(len(d)), rng),
                      "coef_all_days[ai,market5,move]": [round(float(c), 3) for c in wall], "coef_by_left_out_day": coef})

    out = {"made_at_jst": datetime.now(ZoneInfo("Asia/Tokyo")).strftime("%Y-%m-%d %H:%M JST"),
           "rows_total": len(rows), "rows_by_source": dict(by_src), "duplicates_by_source": dict(dup),
           "fetched_dates": [dates[0], dates[-1]] if dates else None, "first_race_date": first,
           "per_day": per_day, "minutes_before_start": timing, "compare_with_final": compare, "morning_to_5min_move": drift,
           "note": "logloss：win は勝ち馬の −log p（レース平均）、top3 は馬1頭あたり。diff は（このオッズ − 確定オッズ）、負なら確定より良い。AI の確率は day_check の入力の値"}
    path = ROOT / "data" / "ml" / "odds_coverage" / "summary.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "per_day"}, ensure_ascii=False, indent=1))
    for r in per_day:
        print(r)


if __name__ == "__main__":
    main()
