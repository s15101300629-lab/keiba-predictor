"""相手のその後を秒差・能力指数で見る（2026-12-14、依頼者の指示）の新しい列を作り、学習用の表に足した表を作る.

    cd scripts/ml && python aft_cols.py   # data/ml/cache/dataset.npz → data/ml/cache/dataset_aft.npz（git には入れない）

features.py は触らない（採用が決まってから features.py/ts に移す）。列は行の鍵「race_id-馬番」で dataset.npz に合わせる。
今ある rl_after_top3_5・lv_after_top3 は相手のその後の3着内率だけ。ここでは同じ相手の「その後の走の能力指数・勝ち馬との秒差」を見る。

今回の馬 A の近5走（成績表にある走）ごとに、その走の相手 C（A 以外）について、その走の翌日から今回の前日までの C の走
（最大 AFTER_RUNS 走。古い順＝その走に近い方から）を取り、C ごとに平均してから相手どうしで平均する（相手1頭ずつ同じ重み）。
同じ相手と何度も戦っていれば、その分だけ数える。

列（AFT_COLS）
- aft_n：その後の走がある相手の数（近5走の合計）
- aft_ab：相手のその後の能力指数の平均
- aft_td：相手のその後の勝ち馬との秒差（0〜3秒で切る）の平均（小さいほど相手が強い）
- aft_beaten_ab：A が先着した相手の、その後の能力指数の平均（強い相手に勝っていたか）
- aft_lost_ab：A に先着した相手の、その後の能力指数の平均
- aft_ab_rank・aft_beaten_ab_rank：aft_ab・aft_beaten_ab の出走馬の中の順位 ÷ 頭数（大きい方が1位。欠損は欠損）
"""

from __future__ import annotations

import bisect
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import FORM_RUNS, load_races  # noqa: E402
from train import DATA, OUT  # noqa: E402

NAN = float("nan")
AFT_COLS = ["aft_n", "aft_ab", "aft_td", "aft_beaten_ab", "aft_lost_ab", "aft_ab_rank", "aft_beaten_ab_rank"]
AFTER_RUNS = 5
TD_MAX = 3.0


def mean(xs):
    xs = [x for x in xs if x == x]
    return sum(xs) / len(xs) if xs else NAN


def rank_of(vals: list[float]) -> list[float]:
    n = len(vals)
    ok = sorted((v for v in vals if v == v), reverse=True)
    return [NAN if v != v else (ok.index(v) + 1) / n for v in vals]


def main() -> None:
    src = OUT / "cache" / "dataset.npz"
    dst = OUT / "cache" / "dataset_aft.npz"
    races = load_races(DATA)
    print("races", len(races), file=sys.stderr)
    # 馬 → 走の列（古い順）：dates, ab, td。race_id → [(馬, 着順)]
    hd: dict[str, list[str]] = defaultdict(list)
    hab: dict[str, list[float]] = defaultdict(list)
    htd: dict[str, list[float]] = defaultdict(list)
    hrace: dict[str, list[tuple[str, str]]] = defaultdict(list)  # 馬 → [(race_id, 日付)]
    by_race: dict[str, list[tuple[str, int | None]]] = {}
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
                a = h["horse"]
                past = hrace.get(a, [])[-FORM_RUNS:]
                per_all, per_td, beaten, lost, n = [], [], [], [], 0
                for rid, d in past:
                    lst = by_race[rid]
                    fa = next((f for o, f in lst if o == a), None)
                    for c, fc in lst:
                        if c == a:
                            continue
                        ds = hd[c]
                        lo = bisect.bisect_right(ds, d)
                        hi = min(bisect.bisect_left(ds, day), lo + AFTER_RUNS)
                        if hi <= lo:
                            continue
                        n += 1
                        abm = mean(hab[c][lo:hi])
                        per_all.append(abm)
                        per_td.append(mean(htd[c][lo:hi]))
                        if fa is not None and (fc is None or fa < fc):
                            beaten.append(abm)
                        elif fc is not None and (fa is None or fc < fa):
                            lost.append(abm)
                rows.append([float(n), mean(per_all), mean(per_td), mean(beaten), mean(lost)])
            r1 = rank_of([x[1] for x in rows])
            r2 = rank_of([x[3] for x in rows])
            for h, x, a1, a2 in zip(r["runners"], rows, r1, r2):
                out[f"{r['race_id']}-{h['umaban']}"] = x + [a1, a2]
        for r in same:
            by_race[r["race_id"]] = [(h["horse"], h["finish"]) for h in r["runners"]]
            for h in r["runners"]:
                a = h["horse"]
                hrace[a].append((r["race_id"], day))
                hd[a].append(day)
                hab[a].append(NAN if h.get("ab") is None else h["ab"])
                htd[a].append(NAN if h["time_diff"] is None else min(TD_MAX, h["time_diff"]))

    if not src.exists():
        print("dataset.npz がないので集計だけ", file=sys.stderr)
        v = np.array(list(out.values()))
        for j, c in enumerate(AFT_COLS):
            print(c, "欠損", round(float(np.isnan(v[:, j]).mean()), 3), "平均", round(float(np.nanmean(v[:, j])), 4), file=sys.stderr)
        return
    d = dict(np.load(src))
    names = [str(x) for x in d["features"]]
    um = d["X"][:, names.index("umaban")].astype(int)
    keys = [f"{rid}-{u}" for rid, u in zip(d["race_id"].astype(str), um)]
    miss = sum(k not in out for k in keys)
    if miss:
        raise SystemExit(f"列のない行：{miss}")
    add = np.array([out[k] for k in keys], dtype=d["X"].dtype)
    d["X"] = np.hstack([d["X"], add])
    d["features"] = np.array(names + AFT_COLS)
    np.savez_compressed(dst, **d)
    print(f"wrote {dst} rows {len(keys)}", file=sys.stderr)
    y = d["label"].astype(float)
    for j, c in enumerate(AFT_COLS):
        v = add[:, j]
        ok = ~np.isnan(v)
        print(c, "欠損", round(float((~ok).mean()), 3), "平均", round(float(np.nanmean(v)), 4),
              "3着以内との相関", round(float(np.corrcoef(v[ok], y[ok])[0, 1]), 4), file=sys.stderr)


if __name__ == "__main__":
    main()
