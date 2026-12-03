"""展開から見た脚質の有利さを AI の入力に足す比較（2026-12-02、依頼者の指示。案2）.

    cd scripts/ml && python compare_tenkai.py tk   # → data/ml/tenkai/tk.json（基準は data/ml/d2/今_top3.json。同じ評価）

「このコース（競馬場・芝ダ・距離）で、想定ペースがこうなるとき、この脚質の馬は何%3着以内に来たか」を、過去のレースから作る。
- 脚質：その馬のレース前の、近5走の最初のコーナーの位置÷頭数の平均（pos_first_mean）で4つに分ける
  逃げ ≦0.15・先行 ≦0.40・差し ≦0.70・追込 それより後ろ（区切りはこの比較で決めた。結果を見て変えてはいない）
- 想定ペース：出走馬の逃げ候補の数・先行馬の割合から（features.expected_pace。スロー・ミドル・ハイ）
- 表は、そのレースの日より前の日のレースだけで作る（同じ日の他のレースは使わない）。2017年〜のレース
足す項目：
  tk_n：同じコース・同じ想定ペース・同じ脚質の過去の出走数
  tk_rate：その3着内率（同じコース・想定ペースの全脚質の率に、30走分寄せる）
  tk_adv：tk_rate ÷ 同じコース・想定ペースの全脚質の3着内率（その脚質がどれだけ有利か）
  tk_rate_all：コースを問わず、同じ芝ダ・想定ペース・脚質の3着内率（÷ 同じ芝ダ・想定ペースの全脚質の率）
前年までで学習して 2024〜2026年を予測。2026-11-21 以降は使わない。logloss は合計3にそろえた後。
"""

from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import features  # noqa: E402
from compare_d2 import DATA, HOLDOUT, TRAIN_FROM, evaluate  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "data" / "ml" / "tenkai"
NAN = float("nan")
COLS = ["tk_n", "tk_rate", "tk_adv", "tk_rate_all"]
K = 30.0


def style_of(pos: float) -> int | None:
    if math.isnan(pos):
        return None
    return 0 if pos <= 0.15 else 1 if pos <= 0.40 else 2 if pos <= 0.70 else 3


def ok(v) -> bool:
    return v is not None and not (isinstance(v, float) and math.isnan(v))


def extras(all_rows: list[dict]) -> dict[tuple, dict[str, float]]:
    """(race_id, 馬) → 足す項目。日付順に、前の日までの表で計算してから、その日の分を表に足す."""
    by_date = defaultdict(list)
    for r in all_rows:
        by_date[r["date"]].append(r)
    cnt: dict[tuple, list[float]] = defaultdict(lambda: [0.0, 0.0])  # キー → [出走数, 3着以内]
    out: dict[tuple, dict[str, float]] = {}
    for d in sorted(by_date):
        todays = []
        for r in by_date[d]:
            st = style_of(r["pos_first_mean"])
            nige, front = r["field_nige_cands"], r["field_front_ratio"]
            pace = features.expected_pace(nige, front) if ok(nige) and ok(front) else None
            course = (r["venue"], r["surface"], r["distance"])
            v = {c: NAN for c in COLS}
            if st is not None and pace is not None and ok(r["distance"]):
                n, t = cnt[("c", course, pace, st)]
                an, at = cnt[("c", course, pace, None)]
                base = at / an if an else NAN
                v["tk_n"] = n
                if an:
                    rate = (t + K * base) / (n + K)
                    v["tk_rate"] = rate
                    v["tk_adv"] = rate / base if base > 0 else NAN
                sn, stt = cnt[("s", r["surface"], pace, st)]
                san, sat = cnt[("s", r["surface"], pace, None)]
                if sn and san and sat:
                    v["tk_rate_all"] = (stt / sn) / (sat / san)
                todays.append((("c", course, pace, st), ("c", course, pace, None), ("s", r["surface"], pace, st), ("s", r["surface"], pace, None), r["label"]))
            out[(r["race_id"], r["horse"])] = v
        for *keys, y in todays:
            for k in keys:
                cnt[k][0] += 1
                cnt[k][1] += y
    return out


def main() -> None:
    variant = sys.argv[1]
    assert variant == "tk"
    all_rows, _ = features.build_dataset(DATA)
    E = extras(all_rows)
    rows = [r for r in all_rows if TRAIN_FROM <= r["date"] < HOLDOUT]
    del all_rows
    print("rows", len(rows), file=sys.stderr, flush=True)
    from train import PARAMS  # noqa: E402

    X0 = np.array([[r[f] for f in features.FEATURES] for r in rows], dtype=np.float64)
    add = np.array([[E[(r["race_id"], r["horse"])][c] for c in COLS] for r in rows], dtype=np.float64)
    X = np.column_stack([X0, add])
    cover = {c: round(float(np.mean(~np.isnan(add[:, k]))), 4) for k, c in enumerate(COLS)}
    adv = add[:, 2]
    good = ~np.isnan(adv)
    summary = {"coverage": cover, "tk_adv_p05_p50_p95": [round(float(q), 3) for q in np.quantile(adv[good], [0.05, 0.5, 0.95])]}
    print(summary, file=sys.stderr, flush=True)
    y = np.array([1.0 if r["finish"] is not None and r["finish"] <= 3 else 0.0 for r in rows])
    year = np.array([r["date"][:4] for r in rows])
    race_id = np.array([r["race_id"] for r in rows])
    res = evaluate(X, y, year, race_id, 3, 3.0, PARAMS)
    OUT.mkdir(parents=True, exist_ok=True)
    out = {"variant": variant, "added": COLS, "holdout_from": HOLDOUT, "rows": len(rows), "summary": summary, "result": res}
    (OUT / f"{variant}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
