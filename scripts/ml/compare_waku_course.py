"""枠の有利不利をコース限定で足す比較（2026-12-03、依頼者の指示）.

    cd scripts/ml && python compare_waku_course.py 今|waku top3|top2|win   # → data/ml/waku_course/<案>_<目的>.json

course_waku_select.py が選んだ「効くコース」（data/ml/course_waku_select.json の effective。選び直さない）だけ、
waku_course_ex＝そのコース×枠の区分（馬番÷頭数で内・中・外）の「3着以内 − 同じコース・頭数帯・人気帯の3着内率」の平均を入れる。
値は予測する行の年より前の年（2017年〜前年）の成績だけで作る。他のコースは欠け。今回の行の人気は使わない。
比べ方は compare_d2.py と同じ（前年までで学習して 2024〜2026年、2026-11-21 以降は使わない、logloss は合計をそろえた後）。
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import features  # noqa: E402
from compare_d2 import DATA, HOLDOUT, NAN, TARGETS, TRAIN_FROM, evaluate  # noqa: E402
from course_waku_select import load  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "data" / "ml" / "waku_course"


def waku_values() -> dict:
    """(race_id, 馬番) → waku_course_ex（効くコースの行だけ）."""
    effective = set(json.loads((REPO / "data/ml/course_waku_select.json").read_text(encoding="utf-8"))["effective"])
    rows = [r for r in load() if r[1] in effective]
    out = {}
    for year in range(2018, 2027):
        start = f"{year}-01-01"
        past = [r for r in rows if r[0] < start]
        cell = defaultdict(lambda: [0, 0])
        for r in past:
            c = cell[(r[1], r[3], r[4])]
            c[0] += 1
            c[1] += r[6]
        ex = defaultdict(lambda: [0, 0.0])
        for r in past:
            n, t = cell[(r[1], r[3], r[4])]
            e = ex[(r[1], r[5])]
            e[0] += 1
            e[1] += r[6] - t / n
        for r in rows:
            if r[0][:4] == str(year):
                e = ex.get((r[1], r[5]))
                out[(r[2], r[7])] = e[1] / e[0] if e and e[0] else NAN
    return out


def main() -> None:
    variant, target = sys.argv[1], sys.argv[2]
    n, total = TARGETS[target]
    all_rows, _ = features.build_dataset(DATA)
    rows = [r for r in all_rows if TRAIN_FROM <= r["date"] < HOLDOUT]
    del all_rows
    cols = list(features.FEATURES)
    if variant == "waku":
        vals = waku_values()
        for r in rows:
            r["waku_course_ex"] = vals.get((r["race_id"], int(r["umaban"])), NAN) if r["umaban"] == r["umaban"] else NAN
        filled = sum(1 for r in rows if r["waku_course_ex"] == r["waku_course_ex"])
        print("rows", len(rows), "filled", filled, file=sys.stderr, flush=True)
        cols.append("waku_course_ex")
    from train import PARAMS  # noqa: E402

    X = np.array([[r[f] for f in cols] for r in rows], dtype=np.float64)
    y = np.array([1.0 if r["finish"] is not None and r["finish"] <= n else 0.0 for r in rows])
    year = np.array([r["date"][:4] for r in rows])
    race_id = np.array([r["race_id"] for r in rows])
    res = evaluate(X, y, year, race_id, n, total, PARAMS)
    OUT.mkdir(parents=True, exist_ok=True)
    out = {"variant": variant, "target": target, "added": cols[len(features.FEATURES):], "holdout_from": HOLDOUT, "rows": len(rows), "result": res}
    if variant == "waku":
        out["filled_rows"] = filled
    (OUT / f"{variant}_{target}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
