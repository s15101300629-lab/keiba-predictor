"""コース傾向（脚質・枠番）を成績表から集計する（画面のレース情報の「コース傾向」用。表示だけで、予測には使わない）.

    cd scripts/ml && python course_tendency.py   # → data/ml/course_tendency.json

- 脚質は「そのレースより前の走」だけで決める（結果の位置取りを使うと、どのコースでも前が良く見えるため）。
  1走ごと：最初のコーナーで1番手＝逃げ、前1/3＝先行、前2/3＝差し、それより後ろ＝追込。
  馬の脚質＝直近5走（通過順がある走）で一番多いもの。同数なら新しい走のもの。過去走がない馬（新馬など）は数えない。
- 頭数の差をならすため、3着以内の数と「3/頭数」の合計（期待数）の両方を持つ。指数＝3着以内 ÷ 期待数。
- コース＝競馬場・芝ダ・距離・内外（成績表の course 欄。外・内2・外内・直線）。
- 月ごとに持ち、アプリはレースの月より前の分だけ足す（過去のレースを開いたとき、そのレース自身を含めない）。
- 1セル：[年月 YYYYMM, 種類 0=脚質/1=枠/2=レース数（区分 0、走の数の欄に数）, 区分（脚質 0〜3・枠 1〜8）, 走の数, 3着以内, 期待数×1000, 分散×1000,
  1着, 1着の期待数（1/頭数の合計）×1000, 1着の分散×1000]（1着の3列は 2026-12-11 から。内枠・外枠を勝率と3着以内の両方で判定するため）
"""

import csv
import glob
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FRONT_RATIO = 1 / 3  # features.py と同じ
STYLE_RUNS = 5


def layout_of(course: str) -> str:
    parts = course.split("・")
    tail = [p for p in parts[1:] if p not in ("右", "左")]
    return tail[0] if tail else ""


def run_style(pos_first: int, field: int) -> int:
    if pos_first == 1:
        return 0
    r = pos_first / field
    return 1 if r <= FRONT_RATIO else 2 if r <= 2 / 3 else 3


def horse_style(past: list[int]) -> int | None:
    recent = past[-STYLE_RUNS:]
    if not recent:
        return None
    counts = defaultdict(int)
    for s in recent:
        counts[s] += 1
    best = max(counts.values())
    for s in reversed(recent):  # 同数なら新しい走
        if counts[s] == best:
            return s
    return None


def main() -> None:
    races: dict[str, dict] = {}
    for path in sorted(glob.glob(str(ROOT / "data/jra-seiseki/csv/*/races.csv"))):
        for r in csv.DictReader(open(path, encoding="utf-8")):
            races[r["race_id"]] = r
    rows_by_race: dict[str, list[dict]] = defaultdict(list)
    for path in sorted(glob.glob(str(ROOT / "data/jra-seiseki/csv/*/results.csv"))):
        for r in csv.DictReader(open(path, encoding="utf-8")):
            rows_by_race[r["race_id"]].append(r)
    order = sorted(rows_by_race, key=lambda rid: (races.get(rid, {}).get("date") or rows_by_race[rid][0]["date"], rid))

    history: dict[tuple, list[int]] = defaultdict(list)  # (馬名, 生まれ年) → 走ごとの脚質（古い順）
    cells: dict[str, dict[tuple, list[float]]] = defaultdict(lambda: defaultdict(lambda: [0, 0, 0.0, 0.0, 0, 0.0, 0.0]))
    last_date = ""
    for rid in order:
        rs = rows_by_race[rid]
        race = races.get(rid, {})
        surface = rs[0]["surface"]
        course = race.get("course", "")
        if surface not in ("芝", "ダート") or (surface == "芝" and not any(x in course for x in ("右", "左", "直線"))):
            continue  # 障害（features.py の is_jump_as_turf と同じ判定）
        date = rs[0]["date"]
        last_date = max(last_date, date)
        fin = [r for r in rs if r["finish"].isdigit()]
        field = len(fin)
        key = f"{rs[0]['venue']}-{surface}-{rs[0]['distance']}-{layout_of(course)}"
        ym = int(date[:4] + date[5:7])
        if field >= 4:
            cells[key][(ym, 2, 0)][0] += 1  # レース数
            p = 3 / field
            q = 1 / field
            for r in fin:
                top3 = 1 if int(r["finish"]) <= 3 else 0
                win = 1 if int(r["finish"]) == 1 else 0
                hk = (r["horse"], int(date[:4]) - int(r["age"] or 0))
                s = horse_style(history[hk])
                targets = []
                if s is not None:
                    targets.append((0, s))
                if r["waku"].isdigit():
                    targets.append((1, int(r["waku"])))
                for kind, idx in targets:
                    c = cells[key][(ym, kind, idx)]
                    c[0] += 1
                    c[1] += top3
                    c[2] += p
                    c[3] += p * (1 - p)
                    c[4] += win
                    c[5] += q
                    c[6] += q * (1 - q)
        # このレースの走を、各馬の過去走に足す（次のレースから使う）
        for r in fin:
            cp = [int(x) for x in (r["corner_positions"] or "").split("-") if x.isdigit()]
            first = next((x for x in cp if x), None)
            if first and field:
                history[(r["horse"], int(date[:4]) - int(r["age"] or 0))].append(run_style(first, field))

    out = {
        "lastDate": last_date,
        "styles": ["逃げ", "先行", "差し", "追込"],
        "fields": ["ym", "kind", "idx", "starts", "top3", "exp1000", "var1000", "wins", "winExp1000", "winVar1000"],
        "courses": {
            k: [[ym, kind, idx, c[0], c[1], round(c[2] * 1000), round(c[3] * 1000), c[4], round(c[5] * 1000), round(c[6] * 1000)] for (ym, kind, idx), c in sorted(v.items())]
            for k, v in sorted(cells.items())
        },
    }
    (ROOT / "data/ml/course_tendency.json").write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    print(len(out["courses"]), "courses", last_date)


if __name__ == "__main__":
    main()
