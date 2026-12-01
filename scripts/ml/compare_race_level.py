"""出走レースレベルを、そのレースに出た馬たちの強さで定義する比較（2026-12-01、依頼者の案）.

    cd scripts/ml && python compare_race_level.py 今|A|B|C|D|A+C など   # → data/ml/race_level/<名前>.json
    cd scripts/ml && python compare_race_level.py --check [年]            # 学習せず、付く割合と分布だけ

前年までで学習して 2024〜2026年を予測（tune_params.evaluate）。2026-11-21 以降のレースは使わない（HOLDOUT）。
どの案も今の本番（229項目）に列を足すだけ。今の前走レベル（lv_*）は前走だけで、相手の調子・タイム指数で見ている。

各レースのレベルは、その走の他の出走馬の「そのレースの前の」値から作る（答えは使わない）。近5走（芝ダを問わない）で集める。
地方・海外の走は成績表にないので入らない（学習データと同じ）。
A 相手のレーティング：他の馬のレース前のレーティング（elom）の平均・上位3頭の平均。
  → 近5走の平均・最高（平均と上位3頭それぞれ）、近5走の平均の、今回の出走馬の中での順位÷頭数・偏差
B 相手の能力指数：他の馬のレース前の能力指数（ab_wmean）の平均・上位3頭の平均。まとめ方は A と同じ
C 相手のその後の成績：近5走それぞれの他の馬が、その走のあと今回の前日までに走った数と3着以内の割合（近5走の合計）
D 結果と合わせる：近5走それぞれで、先着した相手のレーティングの最高・平均と、先着された相手のレーティングの平均
  → 近5走の平均・最高（最高は先着した相手の最高だけ）
"""

from __future__ import annotations

import bisect
from datetime import date
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import features  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "data" / "jra-seiseki"
OUT = REPO / "data" / "ml"
HOLDOUT = "2026-11-21"
TRAIN_FROM = "2018-01-01"  # train.py と同じ
NAN = float("nan")
RUNS = 5

A = ["rl_elo_mean5", "rl_elo_max5", "rl_elo3_mean5", "rl_elo3_max5", "rl_elo_mean5_rank", "rl_elo_mean5_z"]
B = ["rl_ab_mean5", "rl_ab_max5", "rl_ab3_mean5", "rl_ab3_max5", "rl_ab_mean5_rank", "rl_ab_mean5_z"]
C = ["rl_after_n5", "rl_after_top3_5"]
D = ["rl_beat_max_mean5", "rl_beat_max_max5", "rl_beat_mean5", "rl_lost_mean5"]
# 2026-12-01 追加（依頼者の案）
# Aw・Bw：A・B を全部の過去走に広げる（古いほど軽く。1年ごとに重みを半分）
AW = ["rl_elo_wall", "rl_elo3_wall", "rl_elo_wall_rank", "rl_elo_wall_z"]
BW = ["rl_ab_wall", "rl_ab3_wall", "rl_ab_wall_rank", "rl_ab_wall_z"]
# E：重みを付けた直接対決（全部の過去走で、今回の出走馬と同じレースを走ったもの）
#   重み＝古さ（1年ごとに半分）× 条件の近さ（芝ダが違えば 0.3、距離の差 600m ごとに 1/e）
#   e_w：重みの合計、e_ahead：重み付きの先着率、e_margin：重み付きの着差（相手の勝ち馬との差 − 自分、±2秒で頭打ち）、
#   e_adj：重み付きの「先着 − 当時の調子から見た見込み」、e_ahead_lv：さらにそのレースの相手のレーティング（上位3頭）で重くした先着率
#   e_opp_net：今回の相手ごとの（重み付きの先着率 − 0.5）の合計（多くの相手に先着しているか）
E_COLS = ["e_w", "e_ahead", "e_margin", "e_adj", "e_ahead_lv", "e_opp_net"]
GROUPS = {"A": A, "B": B, "C": C, "D": D, "Aw": AW, "Bw": BW, "E": E_COLS}
HALF_LIFE = 365.0


def ok(v) -> bool:
    return v is not None and not (isinstance(v, float) and math.isnan(v))


def mean(xs):
    xs = [x for x in xs if ok(x)]
    return sum(xs) / len(xs) if xs else NAN


def top3_mean(xs):
    xs = sorted([x for x in xs if ok(x)], reverse=True)[:3]
    return sum(xs) / len(xs) if xs else NAN


def days(a: str, b: str) -> float:
    return (date.fromisoformat(b) - date.fromisoformat(a)).days


def order(f):
    return f if f is not None else 99


def extras(all_rows: list[dict], hist, rows: list[dict]) -> dict[str, list[float]]:
    # (race_id, 馬) → レース前のレーティング・能力指数（行の値＝そのレースより前の情報だけ）
    pre = {(r["race_id"], r["horse"]): (r["elom"], r["ab_wmean"]) for r in all_rows}
    # 馬ごとの走の日付と3着以内の累積（C 用）
    cum: dict[str, tuple[list[str], list[int]]] = {}
    for h, runs in hist.horses.items():
        ds, c = [], [0]
        for x in runs:
            ds.append(x["date"])
            c.append(c[-1] + (1 if x["finish"] is not None and x["finish"] <= 3 else 0))
        cum[h] = (ds, c)
    # 走ごとのレベル（A・B・D）。(race_id, 馬) ごとに1回だけ計算する
    cache: dict[tuple, tuple] = {}

    def level(rid, h, my_finish):
        key = (rid, h)
        if key in cache:
            return cache[key]
        others = [(o, run) for o, run in hist.by_race.get(rid, []) if o != h]
        elo = [pre.get((rid, o), (NAN, NAN))[0] for o, _ in others]
        ab = [pre.get((rid, o), (NAN, NAN))[1] for o, _ in others]
        beat = [e for (o, run), e in zip(others, elo) if ok(e) and order(run["finish"]) > order(my_finish)]
        lost = [e for (o, run), e in zip(others, elo) if ok(e) and order(run["finish"]) < order(my_finish)]
        v = (mean(elo), top3_mean(elo), mean(ab), top3_mean(ab), max(beat) if beat else NAN, mean(beat), mean(lost))
        cache[key] = v
        return v

    today: dict[str, set] = defaultdict(set)
    for r in rows:
        today[r["race_id"]].add(r["horse"])
    E: dict[str, list[float]] = defaultdict(list)
    for i, r in enumerate(rows):
        runs = [x for x in hist.horses.get(r["horse"], []) if x["date"] < r["date"]][-RUNS:]
        L = [level(x["race_id"], r["horse"], x["finish"]) for x in runs]
        col = lambda k: [v[k] for v in L if ok(v[k])]  # noqa: E731
        for name, k in (("elo", 0), ("elo3", 1), ("ab", 2), ("ab3", 3)):
            xs = col(k)
            E[f"rl_{name}_mean5"].append(sum(xs) / len(xs) if xs else NAN)
            E[f"rl_{name}_max5"].append(max(xs) if xs else NAN)
        bm = col(4)
        E["rl_beat_max_mean5"].append(sum(bm) / len(bm) if bm else NAN)
        E["rl_beat_max_max5"].append(max(bm) if bm else NAN)
        E["rl_beat_mean5"].append(mean(col(5)))
        E["rl_lost_mean5"].append(mean(col(6)))
        n = t = 0
        for x in runs:
            for o, _ in hist.by_race.get(x["race_id"], []):
                if o == r["horse"] or o not in cum:
                    continue
                ds, c = cum[o]
                a, b = bisect.bisect_right(ds, x["date"]), bisect.bisect_left(ds, r["date"])
                if b > a:
                    n += b - a
                    t += c[b] - c[a]
        # Aw・Bw：全部の過去走、古いほど軽く
        allruns = [x for x in hist.horses.get(r["horse"], []) if x["date"] < r["date"]]
        acc = {k: [0.0, 0.0] for k in ("elo", "elo3", "ab", "ab3")}
        for x in allruns:
            w = 0.5 ** (days(x["date"], r["date"]) / HALF_LIFE)
            v = level(x["race_id"], r["horse"], x["finish"])
            for name, kk in (("elo", 0), ("elo3", 1), ("ab", 2), ("ab3", 3)):
                if ok(v[kk]):
                    acc[name][0] += w * v[kk]
                    acc[name][1] += w
        for name in acc:
            E[f"rl_{name}_wall"].append(acc[name][0] / acc[name][1] if acc[name][1] else NAN)
        # E：重みを付けた直接対決
        field = today.get(r["race_id"], set())
        sw = sa = sm = smw = sj = slw = sla = 0.0
        per_opp: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])
        for x in allruns:
            others = [(o, run) for o, run in hist.by_race.get(x["race_id"], []) if o != r["horse"] and o in field]
            if not others:
                continue
            w = 0.5 ** (days(x["date"], r["date"]) / HALF_LIFE)
            w *= (1.0 if x["surface"] == r["surface"] else 0.3) * math.exp(-abs((x["distance"] or 0) - (r["distance"] or 0)) / 600.0)
            lv = level(x["race_id"], r["horse"], x["finish"])[1]
            lw = min(2.0, max(0.5, 1.0 + ((lv - 1520.0) / 40.0 if ok(lv) else 0.0)))
            for o, run in others:
                if x["finish"] is None and run["finish"] is None:
                    continue
                won = 1.0 if order(x["finish"]) < order(run["finish"]) else 0.0
                fh, fo = x.get("form_at"), run.get("form_at")
                exp_ = 0.5 if fh is None or fo is None else 1 / (1 + math.exp(-features.FORM_SCALE * (fh - fo)))
                sw += w
                sa += w * won
                sj += w * (won - exp_)
                slw += w * lw
                sla += w * lw * won
                if x["time_diff"] is not None and run["time_diff"] is not None:
                    sm += w * max(-2.0, min(2.0, run["time_diff"] - x["time_diff"]))
                    smw += w
                per_opp[o][0] += w * won
                per_opp[o][1] += w
        E["e_w"].append(sw)
        E["e_ahead"].append(sa / sw if sw else NAN)
        E["e_margin"].append(sm / smw if smw else NAN)
        E["e_adj"].append(sj / sw if sw else NAN)
        E["e_ahead_lv"].append(sla / slw if slw else NAN)
        E["e_opp_net"].append(sum(a / b - 0.5 for a, b in per_opp.values() if b > 0) if per_opp else 0.0)
        E["rl_after_n5"].append(float(n))
        E["rl_after_top3_5"].append(t / n if n else NAN)
        if i % 50000 == 0:
            print("rows", i, file=sys.stderr, flush=True)
    # 今回の出走馬の中での順位÷頭数・偏差（近5走の平均）
    by_race = defaultdict(list)
    for i, r in enumerate(rows):
        by_race[r["race_id"]].append(i)
    for base in ("rl_elo_mean5", "rl_ab_mean5", "rl_elo_wall", "rl_ab_wall"):
        rank, z = [NAN] * len(rows), [NAN] * len(rows)
        for idx in by_race.values():
            vals = [E[base][i] for i in idx if ok(E[base][i])]
            if not vals:
                continue
            m = sum(vals) / len(vals)
            sd = math.sqrt(sum((v - m) * (v - m) for v in vals) / len(vals))
            for i in idx:
                v = E[base][i]
                if ok(v):
                    rank[i] = (1 + sum(1 for o in vals if o > v)) / len(idx)
                    z[i] = (v - m) / sd if sd > 0 else 0.0
        E[base + "_rank"], E[base + "_z"] = rank, z
    return E


def summarize(E):
    s = {}
    for k, v in E.items():
        a = np.array(v, float)
        good = ~np.isnan(a)
        s[k] = {"coverage": round(float(good.mean()), 4)}
        if good.any():
            q = np.quantile(a[good], [0.01, 0.5, 0.99])
            s[k].update({"p01": round(float(q[0]), 4), "median": round(float(q[1]), 4), "p99": round(float(q[2]), 4)})
    return s


def main() -> None:
    global TRAIN_FROM
    arg = sys.argv[1]
    if arg == "--check" and len(sys.argv) > 2:  # 試し：過去走を短くして軽く動かす（例 --check 2025）
        features.HISTORY_FROM = str(int(sys.argv[2]) - 1)
        TRAIN_FROM = f"{sys.argv[2]}-01-01"
    all_rows, hist = features.build_dataset(DATA)
    rows = [r for r in all_rows if TRAIN_FROM <= r["date"] < HOLDOUT]
    print("rows", len(rows), file=sys.stderr, flush=True)
    cols = [] if arg in ("今", "--check") else [c for g in arg.split("+") for c in GROUPS[g]]
    E = extras(all_rows, hist, rows) if arg == "--check" or cols else {}
    summary = summarize({k: E[k] for k in (cols or (A + B + C + D + AW + BW + E_COLS))}) if E else {}
    if arg == "--check":
        print(json.dumps(summary, ensure_ascii=False, indent=1))
        return
    from train import PARAMS  # noqa: E402  （lightgbm が要るので、ここで読む）
    from tune_params import evaluate  # noqa: E402

    X0 = np.array([[r[f] for f in features.FEATURES] for r in rows], dtype=np.float64)
    X = np.column_stack([X0] + [np.array(E[c], dtype=np.float64) for c in cols]) if cols else X0
    del all_rows
    y = np.array([r["label"] for r in rows], float)
    year = np.array([r["date"][:4] for r in rows])
    race_id = np.array([r["race_id"] for r in rows])
    finish = np.array([r["finish"] if r["finish"] is not None else 99 for r in rows])
    res = evaluate(X, y, year, race_id, finish, PARAMS)
    out = {"variant": arg, "columns": cols, "holdout_from": HOLDOUT, "rows": len(rows), "summary": summary, "result": res}
    d = OUT / "race_level"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{arg}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
