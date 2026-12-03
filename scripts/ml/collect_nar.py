"""地方の交流重賞の走の検証用に、netkeiba の戦績（レース名・斤量つき）を取る（2026-12-01）.

    cd scripts/ml && python collect_nar.py   # → data/nar/histories.json

data/pedigree/histories.json（重賞出走馬の全戦績）にはレース名・斤量の列がなく、交流重賞（JpnI〜III・地方開催の G1〜G3）と
地方の一般競走を見分けられない。2024年〜の JRA のダート重賞の出走馬のうち、そのレースより前に地方の競馬場の走がある馬だけ取り直す。
保存するのは地方の競馬場の走だけ（全列）。続きから再開できる。1ページごとに WAIT 秒あける。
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
OUT = ROOT / "data" / "nar" / "histories.json"
NAR_VENUES = ["門別", "盛岡", "水沢", "浦和", "船橋", "大井", "川崎", "金沢", "笠松", "名古屋", "園田", "姫路", "高知", "佐賀", "帯広", "ばんえい"]
WAIT = 3.0


def is_nar(venue: str) -> bool:
    return any(v in (venue or "") for v in NAR_VENUES)


def fetch_rows(horse_id: str) -> list[dict] | None:
    rows: list[dict] = []
    pages, seen = [1], set()
    while pages:
        page = pages.pop(0)
        url = f"https://db.netkeiba.com/horse/result/{horse_id}/" + (f"?page={page}" if page > 1 else "")
        res = None
        for attempt in range(3):
            try:
                res = requests.get(url, headers={"User-Agent": "data-collector/1.0"}, timeout=30)
                if res.ok:
                    break
            except requests.RequestException:
                res = None
            time.sleep(5 * (attempt + 1))
        time.sleep(WAIT)
        if res is None or not res.ok:
            return None
        t = res.content.decode("utf-8", "replace")
        if page == 1:
            pages += sorted({int(x) for x in re.findall(r"[?&]page=(\d+)", t) if 1 < int(x) <= 50})
        for tb in re.findall(r"<table[^>]*>(.*?)</table>", t, re.S):
            trs = re.findall(r"<tr[^>]*>(.*?)</tr>", tb, re.S)
            cells = [[htmlmod.unescape(re.sub(r"<[^>]+>", "", c)).strip() for c in re.findall(r"<t[hd][^>]*>(.*?)</t[hd]>", tr, re.S)] for tr in trs]
            if not cells or not cells[0] or cells[0][0] != "日付":
                continue
            head = [h.split("\n")[0] for h in cells[0]]
            for c in cells[1:]:
                v = dict(zip(head, c))
                key = json.dumps(v, ensure_ascii=False, sort_keys=True)
                if key not in seen:
                    seen.add(key)
                    rows.append(v)
    return rows


def targets() -> dict[str, str]:
    g = json.loads((ROOT / "data/pedigree/graded_races.json").read_text(encoding="utf-8"))
    h = json.loads((ROOT / "data/pedigree/histories.json").read_text(encoding="utf-8"))
    out: dict[str, str] = {}
    for r in g.values():
        if r["surface"] != "ダート" or r["date"] < "2024-01-01":
            continue
        for x in r["runners"]:
            if any(is_nar(p["開催"]) and p["日付"].replace("/", "-") < r["date"] for p in h.get(x["horseId"], [])):
                out[x["horseId"]] = x["horse"]
    out.setdefault("2021105615", "ミッキーファイト")  # チャンピオンズC 2026 の確かめ用
    return out


def targets_from_races() -> dict[str, str]:
    """--from-races（2026-12-02、検証を広げる）：data/nar/races.json の交流重賞の出走馬のうち、成績表（JRA）に名前がある馬."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import features  # noqa: PLC0415
    names = set()
    for fp in (ROOT / "data" / "jra-seiseki" / "json").glob("*/*.json"):
        for r in json.loads(fp.read_text(encoding="utf-8"))["races"]:
            names.update(features.clean_horse_name(x["horse"]) for x in r["results"])
    races = json.loads((ROOT / "data" / "nar" / "races.json").read_text(encoding="utf-8"))
    return {x["horse_id"]: features.clean_horse_name(x["horse"]) for r in races.values() for x in r["runners"]
            if x.get("horse_id") and features.clean_horse_name(x["horse"]) in names}


def main() -> None:
    done = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    todo = {k: v for k, v in (targets_from_races() if "--from-races" in sys.argv else targets()).items() if k not in done}
    print(f"取る馬: {len(todo)}（済み {len(done)}）", file=sys.stderr, flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    for i, (hid, name) in enumerate(todo.items(), 1):
        rows = fetch_rows(hid)
        if rows is None:
            print(f"取れなかった: {hid} {name}", file=sys.stderr, flush=True)
            continue
        done[hid] = {"name": name, "rows": [r for r in rows if is_nar(r.get("開催", ""))]}
        if i % 10 == 0 or i == len(todo):
            OUT.write_text(json.dumps(done, ensure_ascii=False, indent=0) + "\n", encoding="utf-8")
            print(f"{i}/{len(todo)}", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
