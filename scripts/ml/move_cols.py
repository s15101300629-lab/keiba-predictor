"""通過順の動き（2026-12-11、依頼者の指示）の新しい列を作り、学習用の表に足した表を作る.

    cd scripts/ml && python move_cols.py   # data/ml/cache/dataset.npz → data/ml/cache/dataset_move.npz（git には入れない）

2026-11 の compare_position.py（1本の比較で4年中1年）と同じ定義を、今の252項目・seed 3本で比べ直す。新しく まくりの回数・レース内の順位 を足す。
features.py は触らない。列は行の鍵「race_id-馬番」で dataset.npz に合わせる。そのレースの日より前の走だけ（同じ日の他のレースは使わない）。
走ごと（通過順位がある走だけ。位置はどれも頭数で割る）：change＝最初のコーナー − 最後のコーナー（前に上がるほど +）、
late＝最後のコーナー − 着順（ゴールまでに抜いたほど +）、front＝最初のコーナーで前3分の1、hold＝最後のコーナーでも前3分の1

列（MOVE_COLS）：近5走で
- mv_change_mean5, mv_late_mean5, mv_late_last1, mv_hold_n, mv_hold_rate, mv_front_late（前と同じ）
- mv_makuri_n5：change が 0.25 以上の走の数（3〜4角までに大きく上がった）
- mv_late_rank：mv_late_mean5 の出走馬の中の順位 ÷ 頭数（大きいほど抜く。欠損は数えない）
"""

from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import load_races  # noqa: E402
from train import DATA, OUT  # noqa: E402

NAN = float("nan")
MOVE_COLS = ["mv_change_mean5", "mv_late_mean5", "mv_late_last1", "mv_hold_n", "mv_hold_rate", "mv_front_late", "mv_makuri_n5", "mv_late_rank"]
MAKURI = 0.25


def mean(xs):
    return sum(xs) / len(xs) if xs else NAN


def main() -> None:
    src = OUT / "cache" / "dataset.npz"
    dst = OUT / "cache" / "dataset_move.npz"
    races = load_races(DATA)
    horses: dict[str, list[dict]] = defaultdict(list)
    out: dict[str, list[float]] = {}
    i = 0
    while i < len(races):
        day = races[i]["date"]
        same = []
        while i < len(races) and races[i]["date"] == day:
            same.append(races[i])
            i += 1
        for r in same:
            rows = []
            for h in r["runners"]:
                past = horses.get(h["horse"], [])
                last5 = past[-5:]
                fronts = [p for p in last5 if p["front"]]
                rows.append((f"{r['race_id']}-{h['umaban']}", [
                    mean([p["change"] for p in last5]), mean([p["late"] for p in last5]),
                    past[-1]["late"] if past else NAN, len(fronts) if last5 else NAN,
                    mean([1.0 if p["hold"] else 0.0 for p in fronts]), mean([p["late"] for p in fronts]),
                    sum(1 for p in last5 if p["change"] >= MAKURI) if last5 else NAN, NAN]))
            vals = [v[1] for _, v in rows if v[1] == v[1]]
            for k, v in rows:
                if v[1] == v[1]:
                    v[7] = (1 + sum(1 for x in vals if x > v[1])) / len(rows)
                out[k] = v
        for r in same:
            n = r["field_size"]
            for h in r["runners"]:
                cps = [x for x in (h.get("corner_positions") or []) if x]
                if not cps or h["finish"] is None or n < 2:
                    continue
                first, last = cps[0] / n, cps[-1] / n
                horses[h["horse"]].append({"change": first - last, "late": (cps[-1] - h["finish"]) / n,
                                           "front": first <= 1 / 3, "hold": last <= 1 / 3})

    d = dict(np.load(src))
    names = [str(x) for x in d["features"]]
    um = d["X"][:, names.index("umaban")].astype(int)
    keys = [f"{rid}-{u}" for rid, u in zip(d["race_id"].astype(str), um)]
    miss = sum(k not in out for k in keys)
    if miss:
        raise SystemExit(f"列のない行：{miss}")
    add = np.array([out[k] for k in keys], dtype=d["X"].dtype)
    d["X"] = np.hstack([d["X"], add])
    d["features"] = np.array(names + MOVE_COLS)
    np.savez_compressed(dst, **d)
    print(f"wrote {dst} rows {len(keys)}", file=sys.stderr)
    for j, c in enumerate(MOVE_COLS):
        v = add[:, j]
        print(c, "欠損", round(float(np.isnan(v).mean()), 3), "平均", round(float(np.nanmean(v)), 4), file=sys.stderr)


if __name__ == "__main__":
    main()
