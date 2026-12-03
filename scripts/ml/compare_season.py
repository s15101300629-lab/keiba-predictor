"""季節（夏競馬・冬）と、ペース別の勝率を足す比較（2026-12-03、依頼者の指示）.

    cd scripts/ml && python compare_season.py 今|S1|S2|S1+S2|PW top3|win   # → data/ml/season/<案>_<目的>.json

季節：冬＝12〜2月、夏＝宝塚記念の翌日〜8月31日（依頼者の選択 B）。宝塚記念の日は成績表から（下の TAKARAZUKA）。
S1：レースの月（sin・cos。12月と1月がつながる）と、今回の季節（0 他・1 夏・2 冬）
S2：今回の季節（夏・冬のときだけ）の本人の成績。同じ芝ダの過去走のうち同じ季節の走の出走数・3着内率・勝率、
    能力指数の「同じ季節の走 − ふだん（ab_wmean）」の合計 ÷ (走数 + 2)（条件適性と同じ縮め方）。季節が「他」なら欠損
PW：ペース別の勝率。今は3着内率（hp_top3・sp_top3・scp_top3）だけ。
    ハイ・スローの走の勝率（hp_win・sp_win）、ミドルの走の数・3着内率・勝率、
    今回の想定ペースと同じペースの走（条件を問わない）の数・3着内率・勝率、似た条件＋想定ペース（scp_*）の勝率
前年までで学習して 2024〜2026年を予測（compare_d2.evaluate）。2026-11-21 以降は使わない。logloss は合計 3・1 にそろえた後。
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import features  # noqa: E402
from compare_d2 import DATA, HOLDOUT, TARGETS, TRAIN_FROM, evaluate  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "data" / "ml" / "season"
NAN = float("nan")
# 成績表の「宝塚記念（ＧⅠ）」の日（2017〜2026年）
TAKARAZUKA = {"2017": "2017-06-25", "2018": "2018-06-24", "2019": "2019-06-23", "2020": "2020-06-28", "2021": "2021-06-27",
              "2022": "2022-06-26", "2023": "2023-06-25", "2024": "2024-06-23", "2025": "2025-06-15", "2026": "2026-06-14"}
GROUPS = {
    "S1": ["month_sin", "month_cos", "season"],
    "S2": ["ssn_n", "ssn_top3", "ssn_win", "ssn_ab"],
    "PW": ["hp_win", "sp_win", "mp_n", "mp_top3", "mp_win", "pc_n", "pc_top3", "pc_win", "scp_win"],
}


def season_of(date: str) -> int:
    """0 他・1 夏（宝塚記念の翌日〜8月末）・2 冬（12〜2月）."""
    m = int(date[5:7])
    if m in (12, 1, 2):
        return 2
    if m <= 8 and date > TAKARAZUKA.get(date[:4], date[:4] + "-06-30"):
        return 1
    return 0


def rates(sel) -> tuple[float, float, float]:
    n = len(sel)
    t3 = sum(1 for x in sel if x["finish"] is not None and x["finish"] <= 3)
    w = sum(1 for x in sel if x["finish"] == 1)
    return float(n), (t3 / n if n else NAN), (w / n if n else NAN)


def extras(rows, hist, add) -> dict[str, list[float]]:
    E = {c: [] for c in add}
    for r in rows:
        runs = [x for x in hist.horses.get(r["horse"], []) if x["date"] < r["date"]]
        cur = season_of(r["date"])
        v: dict[str, float] = {}
        m = int(r["date"][5:7])
        v["month_sin"], v["month_cos"], v["season"] = math.sin(2 * math.pi * m / 12), math.cos(2 * math.pi * m / 12), float(cur)
        if cur:
            sel = [x for x in runs if x["surface"] == r["surface"] and season_of(x["date"]) == cur]
            v["ssn_n"], v["ssn_top3"], v["ssn_win"] = rates(sel)
            usual = r["ab_wmean"]
            ab = [x["ab"] for x in sel[-20:] if x["ab"] is not None]
            v["ssn_ab"] = NAN if not ab or math.isnan(usual) else sum(a - usual for a in ab) / (len(ab) + features.INDEX_SHRINK)
        else:
            v["ssn_n"] = v["ssn_top3"] = v["ssn_win"] = v["ssn_ab"] = NAN
        _, _, v["hp_win"] = rates([x for x in runs if x["pace"] == 2])
        _, _, v["sp_win"] = rates([x for x in runs if x["pace"] == 0])
        v["mp_n"], v["mp_top3"], v["mp_win"] = rates([x for x in runs if x["pace"] == 1])
        pace = features.expected_pace(r["field_nige_cands"], r["field_front_ratio"])
        v["pc_n"], v["pc_top3"], v["pc_win"] = rates([x for x in runs if x["pace"] == pace])
        d, wet = r["distance"], not math.isnan(r["going"]) and r["going"] >= 1
        selp = [x for x in runs if x["surface"] == r["surface"] and x["distance"] and d is not None and not math.isnan(d) and abs(x["distance"] - d) <= 200
                and x["going"] is not None and (x["going"] >= 1) == wet and x["pace"] == pace]
        _, _, v["scp_win"] = rates(selp)
        for c in add:
            E[c].append(v[c])
    return E


def main() -> None:
    variant, target = sys.argv[1], sys.argv[2]
    n, total = TARGETS[target]
    all_rows, hist = features.build_dataset(DATA)
    rows = [r for r in all_rows if TRAIN_FROM <= r["date"] < HOLDOUT]
    del all_rows
    print("rows", len(rows), file=sys.stderr, flush=True)
    add = [] if variant == "今" else [c for g in variant.split("+") for c in GROUPS[g]]
    E = extras(rows, hist, add) if add else {}
    from train import PARAMS  # noqa: E402

    X = np.array([[r[f] for f in features.FEATURES] for r in rows], dtype=np.float64)
    if add:
        X = np.column_stack([X] + [np.array(E[c], dtype=np.float64) for c in add])
    y = np.array([1.0 if r["finish"] is not None and r["finish"] <= n else 0.0 for r in rows])
    year = np.array([r["date"][:4] for r in rows])
    race_id = np.array([r["race_id"] for r in rows])
    cover = {c: round(float(np.mean(~np.isnan(np.array(E[c], float)))), 4) for c in add}
    res = evaluate(X, y, year, race_id, n, total, PARAMS)
    OUT.mkdir(parents=True, exist_ok=True)
    out = {"variant": variant, "target": target, "added": add, "coverage": cover, "holdout_from": HOLDOUT, "rows": len(rows), "result": res}
    (OUT / f"{variant}_{target}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
