"""生まれ月の比較（TAG bd）を行の区分ごとに見る（2026-12-18）.

    cd scripts/ml && python bd_segments.py   # → data/ml/seed_compare/bd/segments.json

区分：2歳の行・2歳の初出走（過去走0）・3歳の行（1〜6月のレース）・それ以外。
seed 3本の確率の平均を、レースの合計3にそろえたあと（normalize_sum。レース全体でそろえてから区分の行を選ぶ）の logloss の差（他 − 今）。
95% はレースを選び直すブートストラップ（2,000回）。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from seed_compare import DIR, YEARS, load  # noqa: E402
from tune_params import CACHE, HOLDOUT, normalize_sum  # noqa: E402

TAG, BASE, OTHERS = "bd", "今", ["bd2", "bd23", "bdall"]


def main() -> None:
    X, y, finish, year, race_id, names = load()
    d = np.load(CACHE / "dataset.npz")
    date = d["date"].astype(str)
    date = date[date < HOLDOUT]
    age = X[:, names.index("age")]
    nprior = X[:, names.index("n_prior")]
    month = np.array([int(s[5:7]) for s in date])
    segs = {
        "2歳": age == 2,
        "2歳の初出走": (age == 2) & (nprior == 0),
        "3歳（1〜6月）": (age == 3) & (month <= 6),
        "それ以外": ~((age == 2) | ((age == 3) & (month <= 6))),
    }
    dd = DIR / TAG

    def avg(n):
        return np.mean([np.load(f)["pred"].astype(float) for f in sorted(dd.glob(f"{n}_s*.npz"))], axis=0)

    preds = {n: avg(n) for n in [BASE, *OTHERS]}
    rng = np.random.default_rng(0)
    out = {"note": __doc__, "years": {}}
    for ty in YEARS:
        te = year == ty
        rid = race_id[te]
        norm = {n: np.clip(normalize_sum(rid, np.clip(p[te], 1e-6, 1 - 1e-6)), 1e-6, 1 - 1e-6) for n, p in preds.items()}
        yy = y[te]
        ll = {n: -(yy * np.log(p) + (1 - yy) * np.log(1 - p)) for n, p in norm.items()}
        yr = {}
        for sname, smask in segs.items():
            m = smask[te]
            r = rid[m]
            uniq, inv = np.unique(r, return_inverse=True)
            B = rng.integers(0, len(uniq), (2000, len(uniq)))
            row = {"rows": int(m.sum()), "races": int(len(uniq)), "base_logloss": round(float(ll[BASE][m].mean()), 5)}
            cnt = np.bincount(inv, minlength=len(uniq))
            for n in OTHERS:
                diff = np.bincount(inv, weights=ll[n][m] - ll[BASE][m], minlength=len(uniq))
                boot = diff[B].sum(1) / cnt[B].sum(1)
                lo, hi = np.percentile(boot, [2.5, 97.5])
                row[n] = {"diff": round(float(diff.sum() / cnt.sum()), 5), "95": [round(float(lo), 5), round(float(hi), 5)]}
            yr[sname] = row
        out["years"][ty] = yr
    (dd / "segments.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out["years"], ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
