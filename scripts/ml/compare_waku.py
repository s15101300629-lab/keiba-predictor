"""馬ごとの枠の得意・苦手を足す比較（2026-12-03、依頼者の指示）.

    cd scripts/ml && python compare_waku.py 今|W1|W2   # → data/ml/waku/<案>.json

過去走を「馬番 ÷ 頭数」で 内（1/3 以下）・中・外（2/3 より大）に分ける（頭数の違いをならすため枠番ではなく馬番）。
同じ芝ダの過去走で、区分ごとの出走数・3着内率と、能力指数の「その区分の走 − ふだん（ab_wmean）」の合計 ÷ (走数 + 2)（条件適性と同じ縮め方。近20走）。
W1：今回の馬番と同じ区分の3つ（wk_n・wk_top3・wk_ab）。W2：内・中・外の全部（9つ）。
過去走の馬番は学習データの行（race_id・馬名）から引く。前年までで学習して 2024〜2026年を予測（compare_d2.evaluate）、3着以内。
2026-11-21 以降は使わない。logloss は合計3にそろえた後。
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

OUT = Path(__file__).resolve().parents[2] / "data" / "ml" / "waku"
NAN = float("nan")
ZONES = ["in", "mid", "out"]
GROUPS = {"W1": ["wk_n", "wk_top3", "wk_ab"], "W2": [f"wk{z}_{k}" for z in ZONES for k in ("n", "top3", "ab")]}


def zone(umaban, field) -> int | None:
    if umaban is None or field is None or math.isnan(umaban) or math.isnan(field) or field <= 0:
        return None
    q = umaban / field
    return 0 if q <= 1 / 3 else 1 if q <= 2 / 3 else 2


def stats(sel, usual) -> tuple[float, float, float]:
    n = len(sel)
    t3 = sum(1 for x in sel if x["finish"] is not None and x["finish"] <= 3)
    ab = [x["ab"] for x in sel[-20:] if x["ab"] is not None]
    abd = NAN if not ab or math.isnan(usual) else sum(a - usual for a in ab) / (len(ab) + features.INDEX_SHRINK)
    return float(n), (t3 / n if n else NAN), abd


def extras(rows, all_rows, hist, add) -> dict[str, list[float]]:
    zmap = {(r["race_id"], r["horse"]): zone(r["umaban"], r["field_size"]) for r in all_rows}
    E = {c: [] for c in add}
    for r in rows:
        runs = [x for x in hist.horses.get(r["horse"], []) if x["date"] < r["date"] and x["surface"] == r["surface"]]
        zs = [zmap.get((x["race_id"], r["horse"])) for x in runs]
        usual = r["ab_wmean"]
        v = {}
        for i, z in enumerate(ZONES):
            v[f"wk{z}_n"], v[f"wk{z}_top3"], v[f"wk{z}_ab"] = stats([x for x, zz in zip(runs, zs) if zz == i], usual)
        cur = zone(r["umaban"], r["field_size"])
        for k in ("n", "top3", "ab"):
            v[f"wk_{k}"] = NAN if cur is None else v[f"wk{ZONES[cur]}_{k}"]
        for c in add:
            E[c].append(v[c])
    return E


def main() -> None:
    variant = sys.argv[1]
    all_rows, hist = features.build_dataset(DATA)
    rows = [r for r in all_rows if TRAIN_FROM <= r["date"] < HOLDOUT]
    print("rows", len(rows), file=sys.stderr, flush=True)
    add = [] if variant == "今" else GROUPS[variant]
    E = extras(rows, all_rows, hist, add) if add else {}
    del all_rows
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
