"""隊列の形（2026-12-11、依頼者の指示）の新しい列を作り、学習用の表に足した表を作る.

    cd scripts/ml && python formation_cols.py   # data/ml/cache/dataset.npz → data/ml/cache/dataset_form.npz（git には入れない）

成績表の通過順（corners の order。例 "(10,15)(1,16)-12-5,14＝4"）の記号を、推定上がりと同じ係数（data/ml/agari_estimate.json）で
「先頭からの秒」に直す（features.gap_counts）。( ) は横に並んだ馬。features.py は触らない。列は行の鍵「race_id-馬番」で dataset.npz に合わせる。
そのレースの日より前の走だけ（同じ日の他のレースは使わない）。

レースごと
- 隊列の長さ L：推定上がりと同じコーナー（最後から2つ目。1つだけなら最後）での、最後の馬の先頭からの秒。芝ダ×距離帯ごとに上3分の1を縦長、下3分の1を団子（結果は使わない）
走ごと
- 包まれ：最後のコーナーで3頭以上の横並び（( ) の中）にいて、先頭集団でも最後方の集団でもない
- 逃げの差：最初のコーナーで先頭（先頭集団に1頭だけ）のとき、2番手の先頭からの秒。先頭が横並びなら0

列（FORM_COLS）
- tl_hi, tl_hi_n, tl_sl, tl_sl_n：同じ芝ダの指数がある走（新しい順に最大20走）の、縦長・団子のレースでの（能力指数 − ふだんの能力）の合計 ÷ (走数 + 2)、走数（pace_hi と同じ形）
- box_n5：近5走で包まれた走の数、box_late：近10走の包まれた走での（最後のコーナーの位置 − 着順）÷頭数の平均、last1_box：前走で包まれたか
- nige_margin：近10走で逃げた走の逃げの差の平均、nige_big_n10：逃げの差 0.5秒以上の走の数（近10走）、last1_margin：前走の逃げの差（逃げていなければ欠損）
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import features  # noqa: E402
from features import INDEX_RUNS, INDEX_SHRINK, gap_counts, load_races, pace_group  # noqa: E402
from train import DATA, OUT  # noqa: E402

NAN = float("nan")
FORM_COLS = ["tl_hi", "tl_hi_n", "tl_sl", "tl_sl_n", "box_n5", "box_late", "last1_box", "nige_margin", "nige_big_n10", "last1_margin"]
BIG = 0.5


def groups_of(order: str) -> dict[int, int]:
    """馬番 → その馬のいる横並びの頭数（( ) の外は1）."""
    out: dict[int, int] = {}
    depth = 0
    num = ""
    cur: list[int] = []
    for ch in order.replace(" ", "") + "#":
        if ch.isdigit():
            num += ch
            continue
        if num:
            u = int(num)
            num = ""
            if depth:
                cur.append(u)
            else:
                out[u] = 1
        if ch == "(":
            depth += 1
            cur = []
        elif ch == ")":
            depth -= 1
            for u in cur:
                out[u] = len(cur)
    return out


def secs(order: str, coef: dict) -> dict[int, float]:
    w = [coef[","], coef["-"], coef["＝"], coef["join"]]
    return {u: sum(a * b for a, b in zip(w, g)) for u, g in gap_counts(order).items()}


def main() -> None:
    src = OUT / "cache" / "dataset.npz"
    dst = OUT / "cache" / "dataset_form.npz"
    est = json.loads((DATA.parent / "ml" / "agari_estimate.json").read_text(encoding="utf-8"))
    c_mid, c_last = est["corner_last-1"]["sec_per_symbol"], est["corner_last"]["sec_per_symbol"]
    corners = {}
    for path in sorted((DATA / "json").glob("*/*.json")):
        if path.parent.name < features.HISTORY_FROM:
            continue
        for r in json.loads(path.read_text(encoding="utf-8"))["races"]:
            if r.get("race_id") and r.get("corners"):
                corners[r["race_id"]] = [c["order"] for c in r["corners"] if c.get("order")]
    races = load_races(DATA)
    tls = defaultdict(list)
    for r in races:
        cs = corners.get(r["race_id"]) or []
        r["cs"] = cs
        r["tl"] = None
        if cs:
            s = secs(cs[-2] if len(cs) >= 2 else cs[-1], c_mid if len(cs) >= 2 else c_last)
            if len(s) >= 5:
                r["tl"] = max(s.values())
                tls[pace_group(r["surface"], r["distance"])].append(r["tl"])
    cut = {k: (sorted(v)[len(v) // 3], sorted(v)[2 * len(v) // 3]) for k, v in tls.items()}
    for r in races:
        c = cut.get(pace_group(r["surface"], r["distance"]))
        r["tl_cls"] = None if r["tl"] is None or c is None else (0 if r["tl"] < c[0] else 2 if r["tl"] > c[1] else 1)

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
            for h in r["runners"]:
                runs = horses.get(h["horse"], [])
                s20 = [x for x in runs if x["surface"] == r["surface"] and x["ab"] is not None][::-1][:INDEX_RUNS]
                ab = [x["ab"] for x in s20]
                usual = sum(ab) / len(ab) if ab else NAN

                def fit(sel):
                    return (NAN if not sel or usual != usual else sum(x - usual for x in sel) / (len(sel) + INDEX_SHRINK)), len(sel)

                hi = fit([x["ab"] for x in s20 if x["tl_cls"] == 2])
                sl = fit([x["ab"] for x in s20 if x["tl_cls"] == 0])
                l5, l10 = runs[-5:], runs[-10:]
                boxed = [x for x in l10 if x["box"] and x["late"] is not None]
                nige = [x["margin"] for x in l10 if x["margin"] is not None]
                last = runs[-1] if runs else None
                out[f"{r['race_id']}-{h['umaban']}"] = [
                    hi[0], hi[1], sl[0], sl[1],
                    sum(1 for x in l5 if x["box"]) if l5 else NAN,
                    sum(x["late"] for x in boxed) / len(boxed) if boxed else NAN,
                    NAN if last is None else float(last["box"]),
                    sum(nige) / len(nige) if nige else NAN,
                    sum(1 for m in nige if m >= BIG) if l10 else NAN,
                    NAN if last is None or last["margin"] is None else last["margin"]]
        for r in same:
            cs = r["cs"]
            n = r["field_size"]
            first = secs(cs[0], c_mid if len(cs) >= 2 else c_last) if cs else {}
            fg = groups_of(cs[0]) if cs else {}
            lg = groups_of(cs[-1]) if cs else {}
            ls = secs(cs[-1], c_last) if cs else {}
            lead = [u for u, v in first.items() if v == 0]
            second = min((v for v in first.values() if v > 0), default=None)
            for h in r["runners"]:
                u = h.get("umaban")
                cps = [x for x in (h.get("corner_positions") or []) if x]
                margin = None
                if u in first and first[u] == 0:
                    margin = 0.0 if len(lead) > 1 else (second if second is not None else None)
                box = u in lg and lg[u] >= 3 and 0 < ls.get(u, 0) < max(ls.values())
                late = (cps[-1] - h["finish"]) / n if cps and h["finish"] is not None and n >= 2 else None
                horses[h["horse"]].append({"surface": r["surface"], "ab": h.get("ab"), "tl_cls": r["tl_cls"],
                                           "box": box, "late": late, "margin": margin})

    d = dict(np.load(src))
    names = [str(x) for x in d["features"]]
    um = d["X"][:, names.index("umaban")].astype(int)
    keys = [f"{rid}-{u}" for rid, u in zip(d["race_id"].astype(str), um)]
    miss = sum(k not in out for k in keys)
    if miss:
        raise SystemExit(f"列のない行：{miss}")
    add = np.array([out[k] for k in keys], dtype=d["X"].dtype)
    d["X"] = np.hstack([d["X"], add])
    d["features"] = np.array(names + FORM_COLS)
    np.savez_compressed(dst, **d)
    print(f"wrote {dst} rows {len(keys)}", file=sys.stderr)
    for j, c in enumerate(FORM_COLS):
        v = add[:, j]
        print(c, "欠損", round(float(np.isnan(v).mean()), 3), "平均", round(float(np.nanmean(v)), 4), file=sys.stderr)


if __name__ == "__main__":
    main()
