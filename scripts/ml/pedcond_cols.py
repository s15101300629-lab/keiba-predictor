"""条件別の血統（2026-12-11、依頼者の指示）の新しい列を作り、学習用の表に足した表を作る.

    cd scripts/ml && python pedcond_cols.py   # data/ml/cache/dataset.npz → data/ml/cache/dataset_pedc.npz（git には入れない）

features.py は触らない（採用が決まってから features.py/ts に移す）。列は行の鍵「race_id-馬番」で dataset.npz に合わせる。
父・母父は data/pedigree/all（2019年〜のレースの出走馬）。産駒の成績は成績表の平地の全レースで、そのレースの日より前の分だけ
（同じ日の他のレースは使わない）。2018年の行・血統の分からない馬は欠損。

条件（7つ。トラック以外は今回の芝ダの中で分ける）
- trk：芝ダ
- dst：距離区分（〜1400・〜1800・〜2200・〜2600・2601〜）
- crn：コーナー（一周の長さ。芝 〜1700m 小回り・〜1900m 中・1900m〜 大、ダート 〜1480m・〜1550m・1550m〜。直線コースは別）
- slp：坂（高低差 〜2.0m 平坦・〜3.5m 中・3.5m〜 急。features.elev と同じ区分）
- str：直線（〜300m・〜400m・400m〜。features.course_info の sband）
- age：馬齢（2・3・4歳以上）
- cls：クラス（新馬・未勝利・1勝・2勝・3勝・オープン。レース名から）

列（PEDC_COLS。f＝父、mf＝母父）
- pc_{f,mf}_{条件}：その条件での産駒の3着内率（全馬のその条件の3着内率に K=30走分寄せた値）÷ 全馬のその条件の3着内率
- pc_{f,mf}_mean：7つの値の、出走馬の中の順位（1が最高。÷頭数）の平均
- pc_mean：父 2：母父 1 で pc_f_mean・pc_mf_mean を平均（キャプチャの「血統評価」に当たる1つの値）
"""

from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import course_info, is_jump_as_turf  # noqa: E402
from train import DATA, OUT  # noqa: E402

NAN = float("nan")
K = 30.0
CONDS = ["trk", "dst", "crn", "slp", "str", "age", "cls"]
SIDES = ["f", "mf"]
PEDC_COLS = [f"pc_{s}_{c}" for s in SIDES for c in CONDS] + ["pc_f_mean", "pc_mf_mean", "pc_mean"]
SURF = {"芝": 0, "ダート": 1}


def dist_band(d) -> int | None:
    if not d:
        return None
    for i, cut in enumerate((1400, 1800, 2200, 2600)):
        if d <= cut:
            return i
    return 4


def corner_band(surface: int, lap, turn) -> int | None:
    if turn == 2:
        return 3
    if lap is None or lap != lap:
        return None
    a, b = (1700, 1900) if surface == 0 else (1480, 1550)
    return 0 if lap < a else 1 if lap < b else 2


def slope_band(e) -> int | None:
    if e is None or e != e:
        return None
    return 0 if e < 2.0 else 1 if e < 3.5 else 2


def class_of(name: str) -> int:
    n = name or ""
    if "新馬" in n:
        return 0
    if "未勝利" in n:
        return 1
    if re.search(r"1勝|500万", n):
        return 2
    if re.search(r"2勝|1000万", n):
        return 3
    if re.search(r"3勝|1600万", n):
        return 4
    return 5


def cond_keys(race: dict, age) -> dict[str, tuple | None]:
    s = race["surface"]
    ag = None if not age else min(int(age), 4)
    return {
        "trk": (s,),
        "dst": None if race["dst"] is None else (s, race["dst"]),
        "crn": None if race["crn"] is None else (s, race["crn"]),
        "slp": None if race["slp"] is None else (s, race["slp"]),
        "str": None if race["str"] is None else (s, race["str"]),
        "age": None if ag is None else (s, ag),
        "cls": (s, race["cls"]),
    }


def load() -> list[dict]:
    rh = json.loads((DATA.parent / "pedigree" / "all" / "race_horses.json").read_text(encoding="utf-8"))
    horses = json.loads((DATA.parent / "pedigree" / "all" / "horses.json").read_text(encoding="utf-8"))
    races = []
    for path in sorted((DATA / "json").glob("*/*.json")):
        day = json.loads(path.read_text(encoding="utf-8"))
        venue = int(day["venue_code"])
        for r in day["races"]:
            if r.get("surface") not in SURF or not r.get("race_id") or not r.get("date") or is_jump_as_turf(r):
                continue
            s = SURF[r["surface"]]
            ci = course_info(venue, s, r.get("course"))
            ids = rh.get(r["race_id"], {})
            runners = []
            for h in r["results"]:
                if h.get("status") in ("取消", "除外") or h.get("umaban") is None:
                    continue
                hid = ids.get(str(int(h["umaban"])))
                ped = horses.get(hid) if hid else None
                fin = h.get("finish") if h.get("status") != "中止" else None
                runners.append({"umaban": int(h["umaban"]), "age": h.get("age"), "top3": 1 if fin and fin <= 3 else 0,
                                "f": (ped.get("F") or [None])[0] if ped else None,
                                "mf": (ped.get("MF") or [None])[0] if ped else None})
            if len(runners) < 2:
                continue
            races.append({"race_id": r["race_id"], "date": r["date"], "surface": s, "dst": dist_band(r.get("distance")),
                          "crn": corner_band(s, ci["c_lap"], ci["turn"]), "slp": slope_band(ci["c_elev"]), "str": ci["sband"],
                          "cls": class_of(r.get("race_name")), "runners": runners})
    races.sort(key=lambda x: (x["date"], x["race_id"]))
    return races


def compute(races: list[dict]) -> dict[str, list[float]]:
    allc: dict[tuple, list[int]] = defaultdict(lambda: [0, 0])  # (条件, キー) → [走, 3着以内]
    sire: dict[tuple, list[int]] = defaultdict(lambda: [0, 0])  # (側, 種牡馬, 条件, キー)
    out: dict[str, list[float]] = {}
    i = 0
    while i < len(races):
        d = races[i]["date"]
        j = i
        while j < len(races) and races[j]["date"] == d:
            j += 1
        day = races[i:j]
        for race in day:
            vals = []
            for h in race["runners"]:
                ks = cond_keys(race, h["age"])
                v = {}
                for side in SIDES:
                    sid = h[side]
                    for c in CONDS:
                        k = ks[c]
                        a = allc.get((c, k)) if k is not None else None
                        if not sid or not a or not a[0] or not a[1]:
                            v[f"pc_{side}_{c}"] = NAN
                            continue
                        e = a[1] / a[0]
                        n, t = sire.get((side, sid, c, k), (0, 0))
                        v[f"pc_{side}_{c}"] = ((t + K * e) / (n + K)) / e
                vals.append(v)
            nf = len(vals)
            for side in SIDES:
                ranks = [[] for _ in vals]
                for c in CONDS:
                    col = f"pc_{side}_{c}"
                    xs = [v[col] for v in vals if v[col] == v[col]]
                    for idx, v in enumerate(vals):
                        x = v[col]
                        if x != x:
                            continue
                        # 同じ値（同じ父など）は平均の順位。並び（成績表は着順）で順位を決めると答えが漏れる（2026-12-13 に直した）
                        gt = sum(1 for y in xs if y > x)
                        eq = sum(1 for y in xs if y == x)
                        ranks[idx].append((1 + gt + (eq - 1) / 2) / nf)
                for idx, v in enumerate(vals):
                    v[f"pc_{side}_mean"] = sum(ranks[idx]) / len(ranks[idx]) if ranks[idx] else NAN
            for v in vals:
                f, m = v["pc_f_mean"], v["pc_mf_mean"]
                v["pc_mean"] = (2 * f + m) / 3 if f == f and m == m else f if f == f else m
            for h, v in zip(race["runners"], vals):
                out[f"{race['race_id']}-{h['umaban']}"] = [v[c] for c in PEDC_COLS]
        for race in day:
            for h in race["runners"]:
                ks = cond_keys(race, h["age"])
                for c in CONDS:
                    k = ks[c]
                    if k is None:
                        continue
                    a = allc[(c, k)]
                    a[0] += 1
                    a[1] += h["top3"]
                    for side in SIDES:
                        if h[side]:
                            e = sire[(side, h[side], c, k)]
                            e[0] += 1
                            e[1] += h["top3"]
        i = j
    return out


def main() -> None:
    races = load()
    out = compute(races)
    print("races", len(races), "rows", len(out), file=sys.stderr)
    src = OUT / "cache" / "dataset.npz"
    if not src.exists():
        # 手元の確かめ用：エリ女の値だけ出す
        for k, v in out.items():
            if k.startswith("202608050411-"):
                print(k, [round(x, 3) for x in v])
        return
    d = dict(np.load(src))
    names = [str(x) for x in d["features"]]
    um = d["X"][:, names.index("umaban")].astype(int)
    keys = [f"{rid}-{u}" for rid, u in zip(d["race_id"].astype(str), um)]
    miss = sum(k not in out for k in keys)
    print("表にない行", miss, "/", len(keys), file=sys.stderr)
    add = np.array([out.get(k, [NAN] * len(PEDC_COLS)) for k in keys], dtype=d["X"].dtype)
    d["X"] = np.hstack([d["X"], add])
    d["features"] = np.array(names + PEDC_COLS)
    dst = OUT / "cache" / "dataset_pedc.npz"
    np.savez_compressed(dst, **d)
    print(f"wrote {dst} rows {len(keys)}", file=sys.stderr)
    year = np.array([s[:4] for s in d["date"].astype(str)])
    for j, c in enumerate(PEDC_COLS):
        v = add[:, j]
        print(c, "欠損", round(float(np.isnan(v).mean()), 3), "2020年〜の欠損", round(float(np.isnan(v[year >= "2020"]).mean()), 3),
              "平均", round(float(np.nanmean(v)), 4), file=sys.stderr)
    print("ADDED", ",".join(PEDC_COLS))


if __name__ == "__main__":
    main()
