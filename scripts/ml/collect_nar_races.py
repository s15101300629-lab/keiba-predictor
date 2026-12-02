"""地方の交流重賞のレース結果を netkeiba から取る（2026-12-01、依頼者の判断。keiba.go.jp は robots.txt で自動取得を断っているので使わない）.

    cd scripts/ml && python collect_nar_races.py [馬の戦績の JSON ...]   # → data/nar/races.json

- 対象：data/nar/histories.json（と引数の JSON：{馬ID: {"rows": [netkeiba の戦績の行]}} か {馬名: [行]}）の、地方の競馬場の
  交流重賞（check_jra_day.nar_runs と同じ判定）。netkeiba のレースID は 年＋競馬場の番号＋月日＋R
- 中身：出走馬全員（馬番・馬名・馬ID・着順・タイム（秒）・上り・通過・斤量）、距離・馬場、ラップ
- 続きから再開できる（取ったレースは取り直さない）。1ページごとに WAIT 秒あける
"""

from __future__ import annotations

import html as htmlmod
import json
import re
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "nar" / "races.json"
WAIT = 3.0
# netkeiba の地方の競馬場の番号
VENUE_CODE = {"門別": "30", "盛岡": "35", "水沢": "36", "浦和": "42", "船橋": "43", "大井": "44", "川崎": "45", "金沢": "46",
              "笠松": "47", "名古屋": "48", "園田": "50", "姫路": "51", "高知": "54", "佐賀": "55"}
GRADE = re.compile(r"\((?:JpnIII|JpnII|JpnI|GIII|GII|GI|G1|G2|G3)\)")
JRA_VENUES = ["札幌", "函館", "福島", "新潟", "東京", "中山", "中京", "京都", "阪神", "小倉"]


def race_id(row: dict) -> str | None:
    """netkeiba の戦績の1行 → レースID（交流重賞の地方の走だけ）."""
    venue = row.get("開催") or ""
    if any(v in venue for v in JRA_VENUES) or not GRADE.search(row.get("レース名") or ""):
        return None
    code = next((c for v, c in VENUE_CODE.items() if v in venue), None)
    m = re.match(r"(\d{4})/(\d{2})/(\d{2})$", row.get("日付") or "")
    r = (row.get("R") or "").strip()
    if not code or not m or not r.isdigit():
        return None
    return f"{m[1]}{code}{m[2]}{m[3]}{int(r):02d}"


def sec(t: str) -> float | None:
    m = re.match(r"^(?:(\d+):)?(\d+)\.(\d)$", (t or "").strip())
    return None if not m else int(m[1] or 0) * 60 + int(m[2]) + int(m[3]) / 10


def parse(t: str) -> dict | None:
    tb = re.search(r'<table class="race_table_01.*?</table>', t, re.S)
    if not tb:
        return None
    rows = re.findall(r"<tr[^>]*>(.*?)</tr>", tb.group(0), re.S)
    clean = lambda c: re.sub(r"\s+", " ", htmlmod.unescape(re.sub(r"<[^>]+>", "", c))).strip()  # noqa: E731
    head = [clean(re.sub(r"<br\s*/?>", "", h)).replace(" ", "") for h in re.findall(r"<th[^>]*>(.*?)</th>", rows[0], re.S)]
    # タイム指数の見出しの中の部品（タイム指数(通常) など）は列ではないので、列に対応する th だけを見る
    head = [h for h in head if h and not h.startswith("タイム指数(") and not h.startswith("タイム指数マ")]
    runners = []
    for tr in rows[1:]:
        cells = re.findall(r"<td[^>]*>(.*?)</td>", tr, re.S)
        v = [clean(c) for c in cells]
        hid = re.search(r'href="/horse/(\w+)/?"', tr) or re.search(r"/horse/(\w+)", tr)
        col = {h: i for i, h in enumerate(head)}

        def g(name):
            i = col.get(name)
            return v[i] if i is not None and i < len(v) else ""
        fin = g("着順")
        runners.append({"finish": int(fin) if fin.isdigit() else None, "finish_text": fin, "umaban": int(g("馬番")) if g("馬番").isdigit() else None,
                        "horse": g("馬名"), "horse_id": hid.group(1) if hid else None, "weight": float(g("斤量")) if re.match(r"^\d+(\.\d)?$", g("斤量")) else None,
                        "time": sec(g("タイム")), "margin": g("着差"), "corners": g("通過"),
                        "agari": float(g("上り")) if re.match(r"^\d+\.\d$", g("上り")) else None})
    info = re.search(r"<span>\s*(芝|ダ)[^0-9]*?(\d+)m.*?(?:芝|ダート)\s*:\s*(\S+?)&nbsp;", t, re.S)
    lap = re.search(r'<th>ラップ</th>\s*<td class="race_lap_cell">([^<]+)</td>', t)
    name = re.search(r"racedata.*?<h1>\s*(.*?)\s*</h1>", t, re.S)
    return {"name": clean(name.group(1)) if name else "", "surface": info.group(1) if info else None,
            "distance": int(info.group(2)) if info else None, "going": info.group(3) if info else None,
            "laps": [float(x) for x in lap.group(1).split("-")] if lap else [], "runners": runners}


def main() -> None:
    srcs = [ROOT / "data" / "nar" / "histories.json"] + [Path(p) for p in sys.argv[1:]]
    ids: dict[str, str] = {}
    for p in srcs:
        d = json.loads(p.read_text(encoding="utf-8"))
        for v in d.values():
            for row in (v["rows"] if isinstance(v, dict) else v):
                rid = race_id(row)
                if rid:
                    ids[rid] = row.get("レース名") or ""
    done = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    todo = [r for r in sorted(ids) if r not in done]
    print(f"交流重賞 {len(ids)} レース、取る {len(todo)}", file=sys.stderr, flush=True)
    for i, rid in enumerate(todo, 1):
        res = None
        for attempt in range(3):
            try:
                res = requests.get(f"https://db.netkeiba.com/race/{rid}/", headers={"User-Agent": "data-collector/1.0"}, timeout=30)
                if res.ok:
                    break
            except requests.RequestException:
                res = None
            time.sleep(5 * (attempt + 1))
        time.sleep(WAIT)
        if res is None or not res.ok:
            print("取れなかった", rid, file=sys.stderr, flush=True)
            continue
        r = parse(res.content.decode("utf-8", "replace"))
        if not r or not r["runners"]:
            print("表がない", rid, ids[rid], file=sys.stderr, flush=True)
            continue
        done[rid] = {"date": f"{rid[:4]}-{rid[6:8]}-{rid[8:10]}", **r}
        if i % 20 == 0 or i == len(todo):
            OUT.write_text(json.dumps(done, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
            print(f"{i}/{len(todo)}", file=sys.stderr, flush=True)
    OUT.write_text(json.dumps(done, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
