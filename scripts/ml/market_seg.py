"""市場との合わせ方を区分ごとに変える比較（精度を上げる案 ④、2026-12-07）.

    cd scripts/ml && python market_seg.py TAG NAME   # data/ml/seed_compare/TAG/NAME_s*.npz（2023〜2026年の予測）→ TAG/market_seg.json

- AI の確率：NAME の seed の平均（idea_compare.py fit … --years 2023,2024,2025,2026 で作ったもの）
- 今の形（backtest_value.py と同じ）：AI 3着以内に T（前の年で決める）→ 合計3にそろえる（掛け算）。市場は確定単勝オッズの逆数を合計1 → ハービル。
  logit(p) = a·logit(AI) + b·logit(市場) + c を前の年で当てはめ、その年に使う
- 比べる形（どれも前の年で当てはめ）
  - newbie：新馬戦とそれ以外で別々に a・b・c
  - class：新馬戦・未勝利など1着賞金の区分（features.class_band を 新馬／〜600万／〜1100万／〜1600万／それ以上 にまとめる）ごと
  - class_field：class に、頭数（〜12・13〜）も分ける
- 評価：合わせた3着以内の logloss（合計3にそろえた後）・上位3頭の3着内率。差は 今 との差、レースを選び直す 95%（2,000回）
- 確定オッズでの計算（買う時点のオッズではない）。2026-11-21 以降は使わない
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))
import idea_cols  # noqa: E402
from backtest_value import apply_temperature, fit_temperature, harville_top3  # noqa: E402
from features import class_band  # noqa: E402
from seed_compare import DIR, ci, race_groups  # noqa: E402
from tune_params import CACHE, HOLDOUT, normalize_sum  # noqa: E402

YEARS = ["2024", "2025", "2026"]
BOOT = 2000


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def main(tag: str, name: str) -> None:
    d = np.load(CACHE / "dataset.npz")
    ic = np.load(idea_cols.OUT_FILE)
    if not (ic["race_id"].astype(str) == d["race_id"].astype(str)).all():
        raise SystemExit("行が一致しない")
    date = d["date"].astype(str)
    files = sorted((DIR / tag).glob(f"{name}_s*.npz"))
    if not files:
        raise SystemExit("予測がない")
    keep = date < HOLDOUT
    pred = np.mean([np.load(f)["pred"].astype(float) for f in files], axis=0)
    year_all = np.array([s[:4] for s in date[keep]])
    race_id = d["race_id"].astype(str)[keep]
    y = d["label"][keep].astype(float)
    odds, newbie, prize, field = (ic[k][keep] for k in ("aux_odds", "aux_newbie", "aux_prize", "aux_field"))
    sel = np.isin(year_all, ["2023", *YEARS]) & ~np.isnan(pred)
    # オッズのないレースは除く
    bad = set(race_id[sel & np.isnan(odds)])
    sel &= ~np.isin(race_id, list(bad))
    race_id, y, pred, odds, newbie, prize, field, year = (a[sel] for a in (race_id, y, pred, odds, newbie, prize, field, year_all))
    # T（前の年で決める）→ 合計3（掛け算）、市場（ハービル）
    ai = np.empty(len(y))
    for yy in ["2023", *YEARS]:
        m = year == yy
        prev = year == str(int(yy) - 1)
        T = fit_temperature(pred[prev], y[prev], race_id[prev], 3.0) if prev.any() else 1.0
        ai[m] = apply_temperature(pred[m], T)
    mkt = np.empty(len(y))
    for g in race_groups(race_id):
        t = ai[g]
        ai[g] = np.clip(t * min(3, len(g)) / t.sum(), 1e-4, 1 - 1e-4)
        w = 1 / odds[g]
        mkt[g] = np.clip(harville_top3(w / w.sum()), 1e-4, 1 - 1e-4)
    Z = np.column_stack([logit(ai), logit(mkt)])
    cb = np.array([class_band(p) for p in prize])
    cls = np.where(newbie == 1, 0, np.select([cb <= 0, cb <= 2, cb <= 3], [1, 2, 3], 4))
    segs = {"今": np.zeros(len(y), int), "newbie": newbie.astype(int), "class": cls, "class_field": cls * 2 + (field >= 13)}

    def combine(seg, yy):
        tr, te = year == str(int(yy) - 1), year == yy
        out = np.empty(te.sum())
        coefs = {}
        s_te = seg[te]
        for k in np.unique(s_te):
            mtr = tr & (seg == k)
            if mtr.sum() < 2000:  # 少ない区分は全体の当てはめ
                mtr = tr
            lr = LogisticRegression(C=1e6, max_iter=1000).fit(Z[mtr], y[mtr])
            out[s_te == k] = lr.predict_proba(Z[te][s_te == k])[:, 1]
            coefs[int(k)] = {"ai": round(float(lr.coef_[0][0]), 4), "market": round(float(lr.coef_[0][1]), 4),
                             "intercept": round(float(lr.intercept_[0]), 4), "n_fit": int(mtr.sum())}
        return out, coefs

    rng = np.random.default_rng(0)
    res = {"note": "合わせた3着以内（AI＋市場）の比較。logloss は合計3にそろえた後。差は 形 − 今（負＝良い）。確定オッズ。区分：0新馬 1〜600万 2〜1100万 3〜1600万 4それ以上（class_field は ×2＋13頭以上）",
           "tag": tag, "name": name, "seeds": len(files), "years": {}, "summary": {}}
    for yy in YEARS:
        te = year == yy
        rid = race_id[te]
        gs = race_groups(rid)
        B = rng.integers(0, len(gs), (BOOT, len(gs)))
        yt = y[te]
        per = {}
        out = {}
        for sname, seg in segs.items():
            p, coefs = combine(seg, yy)
            p = np.clip(normalize_sum(rid, np.clip(p, 1e-6, 1 - 1e-6)), 1e-6, 1 - 1e-6)
            ll = -(yt * np.log(p) + (1 - yt) * np.log(1 - p))
            s = np.array([(ll[g].sum(), len(g), yt[g[np.argsort(-p[g], kind="stable")[:3]]].sum()) for g in gs])
            nb = newbie[te]
            per[sname] = s
            out[sname] = {"logloss": round(float(s[:, 0].sum() / s[:, 1].sum()), 5), "top3_hit": round(float(s[:, 2].sum() / (3 * len(gs))), 4),
                          "logloss_newbie": round(float(ll[nb == 1].mean()), 5), "coefs": coefs}
        for sname in segs:
            if sname == "今":
                continue
            a, b = per[sname], per["今"]
            dll = (a[:, 0].sum() - b[:, 0].sum()) / a[:, 1].sum()
            bll = (a[B][:, :, 0].sum(1) - b[B][:, :, 0].sum(1)) / a[B][:, :, 1].sum(1)
            lo, hi = ci(bll)
            out[f"{sname} − 今"] = {"logloss_diff": round(float(dll), 5), "logloss_diff_95": [lo, hi],
                                    "verdict": "良い" if hi < 0 else ("悪い" if lo > 0 else "分からない"),
                                    "top3_hit_diff": round(float((a[:, 2].sum() - b[:, 2].sum()) / (3 * len(gs))), 4)}
        res["years"][yy] = out
    for sname in segs:
        if sname == "今":
            continue
        k = f"{sname} − 今"
        res["summary"][k] = {"logloss_diff": [res["years"][yy][k]["logloss_diff"] for yy in YEARS],
                             "verdict": [res["years"][yy][k]["verdict"] for yy in YEARS]}
    (DIR / tag / "market_seg.json").write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(res["summary"], ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
