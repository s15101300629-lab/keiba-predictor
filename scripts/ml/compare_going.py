"""距離を問わない「良」の成績を足す比較（2026-12-02、依頼者の指示）.

    cd scripts/ml && python compare_going.py 今|good|same|good+same   # → data/ml/going/<案>.json

今の本番は、馬場で分けた出走数と3着内率が「稍重以上」（wet_n・wet_top3）だけ。良の成績は「似た条件（距離±200m）」でしか見ていない。
good：同じ芝ダの良の走の出走数と3着内率（今回の馬場に関係なく）
same：同じ芝ダで、今回と同じ馬場の区分（良／稍重以上）の走の出走数と3着内率（馬場が未発表なら良。アプリと同じ）
前年までで学習して 2024〜2026年を予測（compare_d2.evaluate）。2026-11-21 以降は使わない。logloss は合計3にそろえた後。
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import features  # noqa: E402
from compare_d2 import DATA, HOLDOUT, TRAIN_FROM, evaluate  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "data" / "ml" / "going"
NAN = float("nan")
GROUPS = {"good": ["good_n", "good_top3"], "same": ["same_going_n", "same_going_top3"]}


def extras(rows, hist) -> dict[str, list[float]]:
    E = {c: [] for cs in GROUPS.values() for c in cs}
    for r in rows:
        runs = [x for x in hist.horses.get(r["horse"], []) if x["date"] < r["date"] and x["surface"] == r["surface"]]
        g = r["going"]
        wet = not math.isnan(g) and g >= 1
        for name, cond in (("good", lambda x: x["going"] == 0), ("same_going", lambda x: x["going"] is not None and (x["going"] >= 1) == wet)):
            sel = [x for x in runs if cond(x)]
            t = sum(1 for x in sel if x["finish"] is not None and x["finish"] <= 3)
            E[f"{name}_n"].append(float(len(sel)))
            E[f"{name}_top3"].append(t / len(sel) if sel else NAN)
    return E


def main() -> None:
    variant = sys.argv[1]
    all_rows, hist = features.build_dataset(DATA)
    rows = [r for r in all_rows if TRAIN_FROM <= r["date"] < HOLDOUT]
    del all_rows
    print("rows", len(rows), file=sys.stderr, flush=True)
    add = [] if variant == "今" else [c for g in variant.split("+") for c in GROUPS[g]]
    E = extras(rows, hist) if add else {}
    from train import PARAMS  # noqa: E402

    X = np.array([[r[f] for f in features.FEATURES] for r in rows], dtype=np.float64)
    if add:
        X = np.column_stack([X] + [np.array(E[c], dtype=np.float64) for c in add])
    y = np.array([1.0 if r["finish"] is not None and r["finish"] <= 3 else 0.0 for r in rows])
    year = np.array([r["date"][:4] for r in rows])
    race_id = np.array([r["race_id"] for r in rows])
    cover = {c: round(float(np.mean(~np.isnan(np.array(E[c], float)))), 4) for c in add}
    res = evaluate(X, y, year, race_id, 3, 3.0, PARAMS)
    OUT.mkdir(parents=True, exist_ok=True)
    out = {"variant": variant, "added": add, "coverage": cover, "holdout_from": HOLDOUT, "rows": len(rows), "result": res}
    (OUT / f"{variant}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
