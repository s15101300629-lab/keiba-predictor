"""コースと脚質の相性（2026-11-29、依頼者の案）. 今の本番（229項目）に列を足して比べる.

    cd scripts/ml && python compare_style_fit.py 今|A|B|C        # → data/ml/style_fit/<名前>.json
    cd scripts/ml && python compare_style_fit.py --check [年]    # 学習せず、付く割合・分布・テスト用レースの値だけ出す（年：過去走をその前の年からにして軽くする）
    cd scripts/ml && python compare_style_fit.py A --small 2023  # 保存の手順の試し（過去走 2022〜・学習 2023〜。style_fit_small/ に書く）
    cd scripts/ml && python compare_style_fit.py --merge         # style_fit/*.json → feature_comparison_style_fit.json

前年までで学習して 2024〜2026年を予測（tune_params.evaluate）。2026-11-21 以降のレースは使わない（HOLDOUT）。

定義（依頼者と決めたもの）
- コース：競馬場×芝ダ×距離×内外回り（直線も別。c4_ は内外を分けていない）。内外は course_info の直線距離・一周の組で見分ける
- 予測する馬の脚質（レース前に分かる値）
  - 位置取りの帯：近5走の最後のコーナーの位置÷頭数の平均を5つの帯に（c4_features と同じ）
  - 末脚の帯：ag_dev_wmean（同じ芝ダの近5走の推定上がりの偏差の直近加重平均）の、出走馬の中で値がある馬での順位を3つの帯に（速い順に 0・1・2）
- 今回の想定ペース：expected_pace（出走馬の逃げ候補の数・先行馬の割合）
- 集計の元（そのレースの日より前の走だけ。日ごとに積み上げる）
  - ペース：その過去レースの想定ペース（結果のペースではない）
  - 位置取り・末脚の帯：その走の実際の値（最後のコーナーの位置の帯は c4_ と同じ (位置−1)÷頭数×5、末脚はその走の推定上がりの出走馬の中の順位の帯）
- 少ない組は「全コースの同じ組」に 30走分寄せる。比べる平均も同じように寄せる
  - 案A sa_rate：コース×想定ペース×位置の帯の3着内率（全コースの 想定ペース×位置の帯 に寄せる）
        sa_adv：sa_rate − コース×想定ペースの3着内率（全コースの想定ペースに寄せる）。sa_n：その組の走の数
  - 案B sb_rate：コース×位置の帯×末脚の帯の3着内率（全コースの 位置×末脚 に寄せる）
        sb_adv：sb_rate − コースの3着内率（全コースの平均に寄せる）。sb_n：その組の走の数
  - 案C：A と B の両方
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

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "data" / "jra-seiseki"
OUT = REPO / "data" / "ml"
HOLDOUT = "2026-11-21"
TRAIN_FROM = "2018-01-01"  # train.py と同じ（--check を lightgbm なしで動かすため、ここにも書く）
TEST_RACE = "202608050411"
K = 30.0
NAN = float("nan")
PB, GB = features.C4_BINS, 3

A = ["sa_rate", "sa_adv", "sa_n"]
B = ["sb_rate", "sb_adv", "sb_n"]
VARIANTS = {"今": [], "A": A, "B": B, "C": A + B}


def _key(v):
    return -1.0 if v is None or (isinstance(v, float) and math.isnan(v)) else float(v)


def course_key(r: dict) -> tuple:
    return (r["venue"], r["surface"], r["distance"], _key(r["c_straight"]), _key(r["c_lap"]))


def speed_bands(vals: list[float]) -> list[int | None]:
    """値（大きいほど速い）→ 値がある馬の中での順位を3つの帯に（0=速い）。同じ値は同じ順位."""
    known = [v for v in vals if v is not None and not math.isnan(v)]
    n = len(known)
    out = []
    for v in vals:
        if v is None or math.isnan(v) or n == 0:
            out.append(None)
            continue
        k = 1 + sum(1 for x in known if x > v)
        out.append(min(GB - 1, int((k - 1) * GB / n)))
    return out


def horse_pos_band(runs: list[dict]) -> int | None:
    """c4_features と同じ：近5走のうち最後のコーナーの位置がある走の 位置÷頭数 の平均 → 5つの帯."""
    pos = [x["pos_last"] / x["field"] for x in runs[-5:] if x["pos_last"] and x["field"]]
    if not pos:
        return None
    pm = sum(pos) / len(pos)
    return min(PB - 1, int(max(pm - 1e-9, 0) * PB))


def style_fit(rows: list[dict], hist) -> dict[str, list[float]]:
    by_race: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        by_race[r["race_id"]].append(i)
    # レースごとの コース・想定ペース・今回の各馬の帯
    race_info: dict[str, tuple] = {}
    pb_now: list[int | None] = [None] * len(rows)
    gb_now: list[int | None] = [None] * len(rows)
    for rid, idx in by_race.items():
        r0 = rows[idx[0]]
        race_info[rid] = (course_key(r0), features.expected_pace(r0["field_nige_cands"], r0["field_front_ratio"]), r0["date"])
        for i, g in zip(idx, speed_bands([rows[i]["ag_dev_wmean"] for i in idx])):
            gb_now[i] = g
        for i in idx:
            r = rows[i]
            runs = [x for x in hist.horses.get(r["horse"], []) if x["date"] < r["date"]]
            pb_now[i] = horse_pos_band(runs)

    cnt: dict[tuple, list[int]] = defaultdict(lambda: [0, 0])

    def rate(key):
        c = cnt.get(key)
        return c[1] / c[0] if c and c[0] else NAN

    def shrunk(key, prior):
        c = cnt.get(key) or [0, 0]
        return (c[1] + K * prior) / (c[0] + K), c[0]

    out = {k: [NAN] * len(rows) for k in A + B}
    days: dict[str, list[str]] = defaultdict(list)
    for rid, (_, _, d) in race_info.items():
        days[d].append(rid)
    for d in sorted(days):
        # その日の行を、前の日までの集計で計算
        for rid in days[d]:
            ck, pace, _ = race_info[rid]
            for i in by_race[rid]:
                pb, gb = pb_now[i], gb_now[i]
                if pb is None:
                    continue
                g = rate(("Ag", pace, pb))
                if not math.isnan(g):
                    s, n = shrunk(("A", ck, pace, pb), g)
                    cp, _ = shrunk(("Acp", ck, pace), rate(("Ap", pace)))
                    out["sa_rate"][i], out["sa_adv"][i], out["sa_n"][i] = s, s - cp, float(n)
                if gb is None:
                    continue
                g = rate(("Bg", pb, gb))
                if not math.isnan(g):
                    s, n = shrunk(("B", ck, pb, gb), g)
                    ca, _ = shrunk(("Bc", ck), rate(("all",)))
                    out["sb_rate"][i], out["sb_adv"][i], out["sb_n"][i] = s, s - ca, float(n)
        # その日の走を足す（実際の位置・推定上がりの帯）
        for rid in days[d]:
            ck, pace, _ = race_info[rid]
            runs = [run for _, run in hist.by_race.get(rid, [])
                    if run["pos_last"] and run["field"] and run["field"] > 1 and run["finish"] is not None]
            gbs = speed_bands([run["ag_dev"] if run["ag_dev"] is not None else NAN for run in runs])
            for run, gb in zip(runs, gbs):
                top3 = 1 if run["finish"] <= 3 else 0
                pb = min(PB - 1, int((run["pos_last"] - 1) / run["field"] * PB))
                keys = [("A", ck, pace, pb), ("Ag", pace, pb), ("Acp", ck, pace), ("Ap", pace), ("Bc", ck), ("all",)]
                if gb is not None:
                    keys += [("B", ck, pb, gb), ("Bg", pb, gb)]
                for key in keys:
                    c = cnt[key]
                    c[0] += 1
                    c[1] += top3
    out["_pb"] = [NAN if v is None else float(v) for v in pb_now]
    out["_gb"] = [NAN if v is None else float(v) for v in gb_now]
    out["_pace"] = [float(race_info[r["race_id"]][1]) for r in rows]
    return out


def summarize(E: dict, cols: list[str]) -> dict:
    s = {}
    for k in cols:
        a = np.array(E[k], float)
        ok = ~np.isnan(a)
        s[k] = {"coverage": round(float(ok.mean()), 4)}
        if ok.any():
            q = np.quantile(a[ok], [0.01, 0.5, 0.99])
            s[k].update({"p01": round(float(q[0]), 4), "median": round(float(q[1]), 4), "p99": round(float(q[2]), 4)})
    return s


def test_race(rows: list[dict], E: dict) -> list[dict]:
    out = []
    for i, r in enumerate(rows):
        if r["race_id"] != TEST_RACE:
            continue
        rec = {"horse": r["horse"], "umaban": r.get("umaban"), "finish": r["finish"], "pace": E["_pace"][i],
               "pos_band": E["_pb"][i], "agari_band": E["_gb"][i], "pos_last_mean": r.get("pos_last_mean"),
               "ag_dev_wmean": r.get("ag_dev_wmean"), "c4_adv": r.get("c4_adv")}
        rec.update({k: E[k][i] for k in A + B})
        out.append({k: (None if isinstance(v, float) and math.isnan(v) else (round(v, 5) if isinstance(v, float) else v)) for k, v in rec.items()})
    return sorted(out, key=lambda x: x["umaban"] or 0)


def merge(small: bool = False) -> None:
    d = OUT / ("style_fit_small" if small else "style_fit")
    res = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted(d.glob("*.json"))}
    base = res.get("今", {}).get("result")
    out = {"holdout_from": HOLDOUT, "variants": {}}
    for name in ("今", "A", "B", "C"):
        if name not in res:
            continue
        r = res[name]["result"]
        v = {"columns": res[name]["columns"], "summary": res[name]["summary"], "result": r}
        if base and name != "今":
            v["years_logloss_better"] = sum(r[t]["logloss_sum3"] < base[t]["logloss_sum3"] for t in ("2024", "2025", "2026"))
        out["variants"][name] = v
    any_ = next(iter(res.values()))
    out["test_race"] = any_.get("test_race")
    (d / "merged.json" if small else OUT / "feature_comparison_style_fit.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def main() -> None:
    global TRAIN_FROM
    arg = sys.argv[1]
    if arg == "--merge":
        merge("--small" in sys.argv)
        return
    small = "--small" in sys.argv
    if small:
        y0 = sys.argv[sys.argv.index("--small") + 1]
        features.HISTORY_FROM = str(int(y0) - 1)
        TRAIN_FROM = f"{y0}-01-01"
    if arg == "--check" and len(sys.argv) > 2:
        features.HISTORY_FROM = str(int(sys.argv[2]) - 1)
        TRAIN_FROM = f"{sys.argv[2]}-01-01"
    rows, hist = features.build_dataset(DATA)
    print("built", len(rows), file=sys.stderr, flush=True)
    E = style_fit(rows, hist)  # 全期間の行で積み上げてから、学習に使う行だけ残す
    keep = [i for i, r in enumerate(rows) if TRAIN_FROM <= r["date"] < HOLDOUT]
    rows = [rows[i] for i in keep]
    E = {k: [v[i] for i in keep] for k, v in E.items()}
    print("rows", len(rows), file=sys.stderr, flush=True)
    summary = summarize(E, A + B)
    tr = test_race(rows, E)
    if arg == "--check":
        print(json.dumps({"summary": summary, "test_race": tr}, ensure_ascii=False, indent=1))
        return
    from train import PARAMS  # noqa: E402  （lightgbm が要るので、ここで読む）
    from tune_params import evaluate  # noqa: E402

    X0 = np.array([[r[f] for f in features.FEATURES] for r in rows], dtype=np.float64)
    cols = VARIANTS[arg]
    X = np.column_stack([X0] + [np.array(E[c], dtype=np.float64) for c in cols]) if cols else X0
    y = np.array([r["label"] for r in rows], float)
    year = np.array([r["date"][:4] for r in rows])
    race_id = np.array([r["race_id"] for r in rows])
    finish = np.array([r["finish"] if r["finish"] is not None else 99 for r in rows])
    res = evaluate(X, y, year, race_id, finish, PARAMS)
    out = {"variant": arg, "columns": cols, "n_features": X.shape[1], "holdout_from": HOLDOUT, "rows": len(rows),
           "summary": summary, "test_race": tr, "result": res}
    d = OUT / ("style_fit_small" if small else "style_fit")
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{arg}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
