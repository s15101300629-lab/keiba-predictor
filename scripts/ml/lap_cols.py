"""ラップの形（2026-12-11、依頼者の指示）の新しい列を作り、学習用の表に足した表を作る.

    cd scripts/ml && python lap_cols.py   # data/ml/cache/dataset.npz → data/ml/cache/dataset_lap.npz（git には入れない）

features.py は触らない（採用が決まってから features.py/ts に移す）。列は行の鍵「race_id-馬番」で dataset.npz に合わせる。
どの列も、そのレースの日より前の情報だけで作る（同じ日の他のレースは使わない）。

レースの形（ラップ xs。距離が200で割り切れないときの最初の端数ラップは除く。5本未満は形なし）
- 瞬発度 Q = 残り5〜4F の2本の平均 − 残り3F の中の一番速いラップ（大きいほど、中盤がゆるくて最後に速いラップが出た＝瞬発力勝負）
- 消耗度 F = 最後のラップ − 残り3F の中の一番速いラップ（大きいほど、最後に止まった＝消耗戦）
- 芝ダ×距離帯（pace_group）ごとに Q・F の上3分の1を「瞬発戦」「消耗戦」とする（ペースの3等分と同じ。結果は使わない）

列（LAP_COLS）
- lq_ab, lq_n：同じ芝ダの指数がある走（新しい順に最大20走）のうち瞬発戦での（能力指数 − ふだんの能力）の合計 ÷ (走数 + 2)、走数（pace_hi と同じ形）
- lf_ab, lf_n：消耗戦で同じ
- lq_top3, lf_top3：瞬発戦・消耗戦での3着内率（同じ芝ダ、最大20走。走がなければ欠損）
- last1_q, last1_f：前走の Q・F（芝ダ×距離帯の中央値との差）
- course_q, course_f：今回と同じ競馬場・芝ダ・距離の、前日までの過去レースの Q・F の平均（中央値との差。10レース未満は欠損）
"""

from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import features  # noqa: E402
from features import INDEX_RUNS, INDEX_SHRINK, lap_list, load_races, pace_group  # noqa: E402
from train import DATA, OUT  # noqa: E402

NAN = float("nan")
LAP_COLS = ["lq_ab", "lq_n", "lf_ab", "lf_n", "lq_top3", "lf_top3", "last1_q", "last1_f", "course_q", "course_f"]
COURSE_MIN = 10


def shape(laps, distance) -> tuple[float, float] | None:
    xs = lap_list(laps)
    if distance and distance % 200 != 0 and xs:
        xs = xs[1:]
    if len(xs) < 5:
        return None
    best = min(xs[-3:])
    return (xs[-5] + xs[-4]) / 2 - best, xs[-1] - best


def med(xs):
    xs = sorted(xs)
    n = len(xs)
    return xs[n // 2] if n % 2 else (xs[n // 2 - 1] + xs[n // 2]) / 2


def main() -> None:
    src = OUT / "cache" / "dataset.npz"
    dst = OUT / "cache" / "dataset_lap.npz"
    races = load_races(DATA)
    # load_races はラップを持たないので、成績表から取り直す（race_id → (laps, distance)）
    import json
    laps = {}
    for path in sorted((DATA / "json").glob("*/*.json")):
        if path.parent.name < features.HISTORY_FROM:
            continue
        for r in json.loads(path.read_text(encoding="utf-8"))["races"]:
            if r.get("race_id"):
                laps[r["race_id"]] = r.get("laps")
    groups = defaultdict(lambda: ([], []))
    for r in races:
        s = shape(laps.get(r["race_id"]), r["distance"])
        r["qf"] = s
        if s:
            g = groups[pace_group(r["surface"], r["distance"])]
            g[0].append(s[0])
            g[1].append(s[1])
    cut = {}
    for k, (q, f) in groups.items():
        qs, fs = sorted(q), sorted(f)
        cut[k] = (qs[2 * len(qs) // 3], fs[2 * len(fs) // 3], med(q), med(f))
    for r in races:
        s = r["qf"]
        c = cut.get(pace_group(r["surface"], r["distance"]))
        if s and c:
            r["q_hi"], r["f_hi"] = s[0] > c[0], s[1] > c[1]
            r["qz"], r["fz"] = s[0] - c[2], s[1] - c[3]
        else:
            r["q_hi"] = r["f_hi"] = None
            r["qz"] = r["fz"] = None
    print("瞬発戦・消耗戦の割合", np.mean([bool(r["q_hi"]) for r in races if r["q_hi"] is not None]),
          np.mean([bool(r["f_hi"]) for r in races if r["f_hi"] is not None]),
          "両方", np.mean([bool(r["q_hi"] and r["f_hi"]) for r in races if r["q_hi"] is not None]), file=sys.stderr)

    horses: dict[str, list[dict]] = defaultdict(list)
    course: dict[tuple, list[tuple[float, float]]] = defaultdict(list)
    out: dict[str, list[float]] = {}
    i = 0
    while i < len(races):
        day = races[i]["date"]
        same = []
        while i < len(races) and races[i]["date"] == day:
            same.append(races[i])
            i += 1
        for r in same:
            cl = course.get((r["venue"], r["surface"], r["distance"]), [])
            cq = sum(x for x, _ in cl) / len(cl) if len(cl) >= COURSE_MIN else NAN
            cf = sum(y for _, y in cl) / len(cl) if len(cl) >= COURSE_MIN else NAN
            for h in r["runners"]:
                runs = horses.get(h["horse"], [])
                same_s = [x for x in runs if x["surface"] == r["surface"] and x["ab"] is not None][::-1][:INDEX_RUNS]
                ab = [x["ab"] for x in same_s]
                usual = sum(ab) / len(ab) if ab else NAN

                def fit(sel):
                    return (NAN if not sel or usual != usual else sum(x - usual for x in sel) / (len(sel) + INDEX_SHRINK)), len(sel)

                lq = fit([x["ab"] for x in same_s if x["q_hi"]])
                lf = fit([x["ab"] for x in same_s if x["f_hi"]])
                s20 = [x for x in runs if x["surface"] == r["surface"]][::-1][:INDEX_RUNS]
                tq = [x["top3"] for x in s20 if x["q_hi"]]
                tf = [x["top3"] for x in s20 if x["f_hi"]]
                last = runs[-1] if runs else None
                out[f"{r['race_id']}-{h['umaban']}"] = [
                    lq[0], lq[1], lf[0], lf[1],
                    sum(tq) / len(tq) if tq else NAN, sum(tf) / len(tf) if tf else NAN,
                    NAN if last is None or last["qz"] is None else last["qz"],
                    NAN if last is None or last["fz"] is None else last["fz"],
                    cq, cf]
        for r in same:
            if r["qz"] is not None:
                course[(r["venue"], r["surface"], r["distance"])].append((r["qz"], r["fz"]))
            for h in r["runners"]:
                horses[h["horse"]].append({"surface": r["surface"], "ab": h.get("ab"), "q_hi": r["q_hi"], "f_hi": r["f_hi"],
                                           "qz": r["qz"], "fz": r["fz"],
                                           "top3": 1 if h["finish"] is not None and h["finish"] <= 3 else 0})

    d = dict(np.load(src))
    names = [str(x) for x in d["features"]]
    um = d["X"][:, names.index("umaban")].astype(int)
    keys = [f"{rid}-{u}" for rid, u in zip(d["race_id"].astype(str), um)]
    miss = sum(k not in out for k in keys)
    if miss:
        raise SystemExit(f"列のない行：{miss}")
    add = np.array([out[k] for k in keys], dtype=d["X"].dtype)
    d["X"] = np.hstack([d["X"], add])
    d["features"] = np.array(names + LAP_COLS)
    np.savez_compressed(dst, **d)
    print(f"wrote {dst} rows {len(keys)}", file=sys.stderr)
    for j, c in enumerate(LAP_COLS):
        v = add[:, j]
        print(c, "欠損", round(float(np.isnan(v).mean()), 3), "平均", round(float(np.nanmean(v)), 4), file=sys.stderr)


if __name__ == "__main__":
    main()
