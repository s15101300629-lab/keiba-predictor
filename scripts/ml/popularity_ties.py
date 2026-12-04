"""同じ単勝オッズの馬の数と、人気の決め方を直して人気が変わった馬の数（2026-12-04）.

    cd scripts/ml && python popularity_ties.py   # → data/ml/popularity_ties.json

- 前：行の並び（成績表の並び＝着順）で同じオッズの馬を並べた。今：馬番の小さい順（popularity.py）
- 成績表の JSON から直接数える（全馬に単勝オッズがあるレース。障害を除く）
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from popularity import odds_popularity  # noqa: E402
from train import DATA, OUT  # noqa: E402

YEARS = ["2022", "2023", "2024", "2025", "2026"]


def main() -> None:
    out = {"note": "前＝同じオッズは行の並び（着順）、今＝馬番の小さい順。全馬に単勝オッズがある平地のレース", "years": {}}
    for y in YEARS:
        c = defaultdict(int)
        for path in sorted((DATA / "json" / y).glob("*.json")):
            for race in json.loads(path.read_text(encoding="utf-8")).get("races", []):
                if not isinstance(race, dict) or "障害" in (race.get("race_name") or "") + (race.get("course") or "") + (race.get("conditions") or ""):
                    continue
                rs = race.get("results") or []
                if len(rs) < 2 or any(r.get("odds") is None or not r.get("umaban") for r in rs):
                    continue
                odds = np.array([float(r["odds"]) for r in rs])
                uma = np.array([int(r["umaban"]) for r in rs])
                fin = np.array([r.get("finish") or 99 for r in rs])
                g = [np.arange(len(rs))]
                old = np.zeros(len(rs), int)
                old[np.argsort(odds, kind="stable")] = np.arange(1, len(rs) + 1)
                new = odds_popularity(odds, uma, g)
                tied = np.array([(odds == o).sum() > 1 for o in odds])
                ch = old != new
                c["races"] += 1
                c["runners"] += len(rs)
                c["tied_runners"] += int(tied.sum())
                c["races_with_tie"] += int(tied.any())
                c["changed"] += int(ch.sum())
                # ☆（6番人気以下）・消（3番人気以内）・人気馬の2段目（5番人気以内）の境目をまたいだ馬
                for k, th in (("cross_5_6", 5), ("cross_3_4", 3)):
                    c[k] += int(((old <= th) != (new <= th)).sum())
                # 前の決め方で、同じオッズの中の上の人気に着順の良い馬が来ていた割合（漏れの向き）
                for o in set(odds[tied].tolist()):
                    idx = np.flatnonzero(odds == o)
                    c["tie_groups"] += 1
                    c["tie_group_new_best_first"] += int(fin[idx[np.argmin(new[idx])]] == fin[idx].min())
        out["years"][y] = dict(c)
        print(y, dict(c), file=sys.stderr, flush=True)
    (OUT / "popularity_ties.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
