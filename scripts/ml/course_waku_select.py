"""枠の影響が強いコースを探す（探す期間と確かめる期間を分ける）.

    cd scripts/ml && python course_waku_select.py   # → data/ml/course_waku_select.json, course_waku_select.md

- コース：競馬場×芝ダ×距離×（内・外回り、直線など。成績表の races.csv の course の回りの後ろ）。平地だけ
- 枠の区分：馬番÷頭数が 1/3 以下＝内、2/3 より上＝外、ほか＝中。頭数は取消・除外を除いた出走馬
- 見込み：同じコース・同じ頭数帯（〜10・11〜14・15〜）・同じ人気帯（1〜3・4〜6・7〜）の3着内率（その期間の中で計算）
- 区分ごとの差＝(実際の3着以内 − 見込みの和)÷頭数。内外の差＝内の差 − 外の差
- z：見込みの p(1−p) の和から分散を出す（同じレースの馬どうしの相関は無視）
- 候補：探す期間（2017〜2021）で |内外の差| ≥ MIN_DIFF かつ |z| ≥ MIN_Z
- 効くコース：候補のうち、確かめる期間（2022〜2026-11-29）で同じ向き・大きさが半分以上
"""

import csv
import json
import math
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SEARCH = ("2017-01-01", "2021-12-31")
CONFIRM = ("2022-01-01", "2026-11-29")
MIN_DIFF = 0.03
MIN_Z = 2.5
MIN_RACES = 30  # 探す期間でこれより少ないコースは候補にしない


def course_key(race: dict) -> str:
    parts = race["course"].split("・")
    tail = "".join(p for p in parts[1:] if p not in ("右", "左"))
    if "直線" in parts:
        tail = "直線"
    return f"{race['venue']}{race['surface'][0]}{race['distance']}" + (f"（{tail}）" if tail and tail != "直線" else "（直線）" if tail else "")


def size_band(n: int) -> int:
    return 0 if n <= 10 else 1 if n <= 14 else 2


def pop_band(p: int) -> int:
    return 0 if p <= 3 else 1 if p <= 6 else 2


def load() -> list[tuple]:
    rows = []
    for year in range(2017, 2027):
        races = {r["race_id"]: r for r in csv.DictReader(open(ROOT / f"data/jra-seiseki/csv/{year}/races.csv", encoding="utf-8"))}
        by_race = defaultdict(list)
        for r in csv.DictReader(open(ROOT / f"data/jra-seiseki/csv/{year}/results.csv", encoding="utf-8")):
            if r["status"] in ("取消", "除外") or r["surface"] not in ("芝", "ダート"):
                continue
            by_race[r["race_id"]].append(r)
        for rid, rs in by_race.items():
            race = races.get(rid)
            date = rs[0]["date"]
            if race is None or date > CONFIRM[1]:
                continue
            n = len(rs)
            if n < 5 or any(not r["umaban"].isdigit() or not r["popularity"].isdigit() for r in rs):
                continue
            key = course_key(race)
            for r in rs:
                pos = int(r["umaban"]) / n
                b = 0 if pos <= 1 / 3 else 2 if pos > 2 / 3 else 1
                top3 = int(r["finish"].isdigit() and int(r["finish"]) <= 3)
                rows.append((date, key, rid, size_band(n), pop_band(int(r["popularity"])), b, top3, int(r["umaban"]), race["race_name"]))
    return rows


def stats(rows: list[tuple]) -> dict:
    cell = defaultdict(lambda: [0, 0])  # (course, size, pop) → [n, top3]
    for r in rows:
        key, sb, pb, y = r[1], r[3], r[4], r[6]
        c = cell[(key, sb, pb)]
        c[0] += 1
        c[1] += y
    agg = defaultdict(lambda: [[0, 0.0, 0.0, 0.0] for _ in range(3)])  # course → 区分ごと [n, 実際, 見込み, 分散]
    races = defaultdict(set)
    for r in rows:
        key, rid, sb, pb, b, y = r[1], r[2], r[3], r[4], r[5], r[6]
        n, t = cell[(key, sb, pb)]
        p = t / n
        a = agg[key][b]
        a[0] += 1
        a[1] += y
        a[2] += p
        a[3] += p * (1 - p)
        races[key].add(rid)
    out = {}
    for key, bins in agg.items():
        d = [(a[1] - a[2]) / a[0] if a[0] else 0.0 for a in bins]
        rate = [a[1] / a[0] if a[0] else 0.0 for a in bins]
        var = sum(bins[b][3] / bins[b][0] ** 2 for b in (0, 2) if bins[b][0])
        diff = d[0] - d[2]
        z = diff / math.sqrt(var) if var > 0 else 0.0
        out[key] = {
            "races": len(races[key]),
            "runners": sum(a[0] for a in bins),
            "rate": [round(x, 4) for x in rate],
            "excess": [round(x, 4) for x in d],
            "diff": round(diff, 4),
            "z": round(z, 2),
        }
    return out


def expected_rates(rows: list[tuple]) -> dict:
    """(コース, 頭数帯, 人気帯) → 3着内率."""
    cell = defaultdict(lambda: [0, 0])
    for r in rows:
        c = cell[(r[1], r[3], r[4])]
        c[0] += 1
        c[1] += r[6]
    return {k: t / n for k, (n, t) in cell.items()}


def bin_table(rows: list[tuple], exp: dict) -> dict:
    """内・中・外ごとの頭数・3着内率・見込み・差と 95% の範囲、内−外の差."""
    acc = [[0, 0, 0.0, 0.0] for _ in range(3)]
    for r in rows:
        p = exp[(r[1], r[3], r[4])]
        a = acc[r[5]]
        a[0] += 1
        a[1] += r[6]
        a[2] += p
        a[3] += p * (1 - p)
    out = {}
    for b, name in enumerate(["内", "中", "外"]):
        n, t, e, v = acc[b]
        d = (t - e) / n
        se = math.sqrt(v) / n
        out[name] = {"n": n, "top3": t, "rate": round(t / n, 4), "expected": round(e / n, 4), "diff": round(d, 4),
                     "ci95": [round(d - 1.96 * se, 4), round(d + 1.96 * se, 4)]}
    d = out["内"]["diff"] - out["外"]["diff"]
    se = math.sqrt(acc[0][3] / acc[0][0] ** 2 + acc[2][3] / acc[2][0] ** 2)
    out["内−外"] = {"diff": round(d, 4), "ci95": [round(d - 1.96 * se, 4), round(d + 1.96 * se, 4)]}
    return out


def arima(rows: list[tuple]) -> dict:
    """有馬記念（中山芝2500m）の表。見込みは 2017〜2026-11-29 の中山芝2500 全レースの、頭数帯×人気帯の3着内率."""
    course = [r for r in rows if r[1] == "中山芝2500"]
    exp = expected_rates(course)
    ar = [r for r in course if "有馬記念" in r[8]]
    years = defaultdict(lambda: {"内": 0, "中": 0, "外": 0})
    for r in ar:
        if r[6]:
            years[r[0][:4]][["内", "中", "外"][r[5]]] += 1
    return {
        "races": len({r[2] for r in ar}),
        "arima": bin_table(ar, exp),
        "arima_top3_by_year": dict(sorted(years.items())),
        "course_all_races": len({r[2] for r in course}),
        "course_all": bin_table(course, exp),
    }


def main() -> None:
    rows = load()
    s = stats([r for r in rows if SEARCH[0] <= r[0] <= SEARCH[1]])
    c = stats([r for r in rows if CONFIRM[0] <= r[0] <= CONFIRM[1]])
    table = []
    for key in sorted(set(s) | set(c), key=lambda k: -(s.get(k, {}).get("races", 0) + c.get(k, {}).get("races", 0))):
        a, b = s.get(key), c.get(key)
        cand = bool(a and a["races"] >= MIN_RACES and abs(a["diff"]) >= MIN_DIFF and abs(a["z"]) >= MIN_Z)
        ok = bool(cand and b and b["diff"] * a["diff"] > 0 and abs(b["diff"]) >= abs(a["diff"]) / 2)
        table.append({"course": key, "search": a, "confirm": b, "candidate": cand, "effective": ok})
    out = {
        "search": SEARCH, "confirm": CONFIRM, "min_diff": MIN_DIFF, "min_z": MIN_Z, "min_races": MIN_RACES,
        "n_courses": len(table),
        "candidates": [t["course"] for t in table if t["candidate"]],
        "effective": [t["course"] for t in table if t["effective"]],
        "courses": table,
        "arima": arima(rows),
    }
    (ROOT / "data/ml/course_waku_select.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    def fmt(x):
        if not x:
            return "| - | - | - |"
        return f"| {x['races']} | {x['diff'] * 100:+.1f} | {x['z']:+.1f} |"

    lines = [
        "# 枠の影響が強いコース（内−外の、見込みとの差）",
        "",
        f"探す期間 {SEARCH[0]}〜{SEARCH[1]}、確かめる期間 {CONFIRM[0]}〜{CONFIRM[1]}。差は pt（プラス＝内が有利）。",
        f"候補：探す期間で |差| ≥ {MIN_DIFF * 100:.0f}pt・|z| ≥ {MIN_Z}・{MIN_RACES}レース以上。効く＝確かめる期間で同じ向き・半分以上。",
        "",
        "| コース | 探 レース | 探 差 | 探 z | 確 レース | 確 差 | 確 z | 判定 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for t in table:
        mark = "効く" if t["effective"] else "候補（再現せず）" if t["candidate"] else ""
        lines.append(f"| {t['course']} " + fmt(t["search"]) + fmt(t["confirm"])[1:] + f" {mark} |")
    (ROOT / "data/ml/course_waku_select.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(len(table), "courses; candidates", out["candidates"], "; effective", out["effective"])


if __name__ == "__main__":
    main()
