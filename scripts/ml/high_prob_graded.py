"""買い目「確率が高い」の重賞の形（2026-12-05、依頼者の方針）の過去成績。検証のためで、採否の基準ではない.

    cd scripts/ml && python high_prob_graded.py   # high_prob_bets.ts の記録を読む → data/ml/high_prob_graded.json

重賞（G1・G2・G3。J・G は除く。成績表のレース名の（ＧⅠ）など）で、「確率が高い」のしきい値以上の組が1つもない券種は、
確率順の一番上の1点を「基準未満」として出す（app/lib/raceBets.ts の betLists の graded）。画面と同じ計算（high_prob_bets.ts）。
- 年（2023〜2026。2026 は 11-21 以降も含む）・重賞全体と G1 だけ
- 「確率が高い」で買い目が1点も出なかったレースの数と割合（券種ごと・全券種）
- 「基準未満」の1点だけの的中率・回収率、重賞の形の全体、確率順（同じレース）との比較
- 1点100円・確定オッズ・確定の払戻。95% はレースを選び直すブートストラップ（2,000回）
"""

from __future__ import annotations

import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ML = Path(__file__).resolve().parents[2] / "data" / "ml"
TYPES = ["ワイド", "馬連", "馬単", "3連複", "3連単"]
BOOT = 2000


def ci(v) -> list[float]:
    v = np.asarray(v)
    v = v[~np.isnan(v)]
    return [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)] if len(v) else [None, None]


def main() -> None:
    recs = json.loads(gzip.open(ML / "high_prob_bets_recs.json.gz").read())
    graded = json.loads((ML / "high_prob_graded_races.json").read_text(encoding="utf-8"))
    info = {g["race"]: g for g in graded}
    # race → mode → type → [points, hits, pay, below, belowHits, belowPay]
    tab: dict = defaultdict(lambda: defaultdict(dict))
    for r in recs:
        if r["race"] in info:
            tab[r["race"]][r["mode"]][r["type"]] = [r["points"], r["hits"], r["pay"], r.get("below", 0), r.get("belowHits", 0), r.get("belowPay", 0)]
    rng = np.random.default_rng(0)
    out = {"note": __doc__.strip(), "groups": {}}
    groups = {}
    for y in ["2023", "2024", "2025", "2026"]:
        groups[f"{y}｜重賞"] = [g["race"] for g in graded if g["date"][:4] == y]
        groups[f"{y}｜G1"] = [g["race"] for g in graded if g["date"][:4] == y and g["grade"] == "G1"]
    groups["2023〜2026｜重賞"] = [g["race"] for g in graded]
    groups["2023〜2026｜G1"] = [g["race"] for g in graded if g["grade"] == "G1"]
    for name, races in groups.items():
        n = len(races)
        idx = rng.integers(0, n, (BOOT, n)) if n else None

        def arr(mode, t, k):
            """レースごとの値（券種 t、全券種は合計）。記録がないレース（買い目の計算なし）は0."""
            ts = TYPES if t == "全券種" else [t]
            return np.array([sum(tab[r][mode].get(x, [0] * 6)[k] for x in ts) for r in races], float)

        g = {"races": n, "no_bet_high": {}, "below_only": {}, "graded_form": {}, "prob": {}, "high_now": {}, "graded_minus_prob": {}}
        for t in [*TYPES, "全券種"]:
            pts_high = arr("high", t, 0)
            g["no_bet_high"][t] = {"races": int((pts_high == 0).sum()), "share": round(float((pts_high == 0).mean()), 4) if n else None}

            def stat(points, hits, pay):
                P, H, V = points.sum(), hits.sum(), pay.sum()
                s = {"points": int(P), "hits": int(H), "hit_races": int(((hits > 0)).sum()), "bought_races": int((points > 0).sum())}
                if P:
                    s.update({"hit_per_point": round(float(H / P), 4), "roi": round(float(V / (100 * P)), 4)})
                    bp = points[idx].sum(1)
                    with np.errstate(invalid="ignore", divide="ignore"):
                        s["roi_95"] = ci(pay[idx].sum(1) / (100 * bp))
                return s

            g["below_only"][t] = stat(arr("high_g", t, 3), arr("high_g", t, 4), arr("high_g", t, 5))
            g["graded_form"][t] = stat(arr("high_g", t, 0), arr("high_g", t, 1), arr("high_g", t, 2))
            g["prob"][t] = stat(arr("prob", t, 0), arr("prob", t, 1), arr("prob", t, 2))
            g["high_now"][t] = stat(pts_high, arr("high", t, 1), arr("high", t, 2))
            a, b = g["graded_form"][t], g["prob"][t]
            if a.get("roi") is not None and b.get("roi") is not None:
                pa, va, pb, vb = arr("high_g", t, 0), arr("high_g", t, 2), arr("prob", t, 0), arr("prob", t, 2)
                with np.errstate(invalid="ignore", divide="ignore"):
                    d = va[idx].sum(1) / (100 * pa[idx].sum(1)) - vb[idx].sum(1) / (100 * pb[idx].sum(1))
                g["graded_minus_prob"][t] = {"roi_diff": round(a["roi"] - b["roi"], 4), "roi_diff_95": ci(d)}
        out["groups"][name] = g
    (ML / "high_prob_graded.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    for name, g in out["groups"].items():
        print(name, g["races"], "買い目なし（全券種）", g["no_bet_high"]["全券種"], "基準未満", {k: g["below_only"]["全券種"].get(k) for k in ("points", "hits", "roi", "roi_95")},
              "重賞の形", {k: g["graded_form"]["全券種"].get(k) for k in ("roi", "roi_95")}, "確率順", {k: g["prob"]["全券種"].get(k) for k in ("roi", "roi_95")})


if __name__ == "__main__":
    main()
