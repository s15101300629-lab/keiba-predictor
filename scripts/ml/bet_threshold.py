"""券種ごとに「当たる確率が高い買い目」だけを出すときのしきい値を決める（2026-11-30、依頼者の案 c）.

    cd scripts/ml && python bet_threshold.py   # → data/ml/bet_threshold.json

印は今のまま（backtest_marks の B）。印の馬（消を除く）の全部の組み合わせについて、画面と同じ確率（合わせた3着以内確率から逆算した強さ・ハービル）
を出し、確率の帯ごとに 点数・実際の的中率・回収率 を出す（予測の当たり方の確かめも兼ねる）。
しきい値は前の年で決める：候補のうち、前の年に1年 300点以上残り、回収率が一番高いもの。それを次の年に当てて的中率・回収率と 95% の範囲を出す。
2024〜2026年（2023年はしきい値を決めるためだけ）、確定の払戻・1点100円、新馬と 2026-11-21 以降は除く。
"""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))
import backtest_value as bv  # noqa: E402
from backtest_bets2 import invert_strength, load_classes, top3_from_strength  # noqa: E402
from backtest_mark_bets import TYPES, USE, key, load_payouts  # noqa: E402
from backtest_marks import assign  # noqa: E402
from backtest_value import benter, fit_benter, prepare  # noqa: E402
from compare_marks_v2 import HOLDOUT, load_extra  # noqa: E402
from train import OUT  # noqa: E402
from train_longshot import MIN_POP, fit_market_cal, fit_stage2, popularity, stage2_matrix  # noqa: E402
from tune_params import normalize_sum  # noqa: E402

YEARS = ["2024", "2025", "2026"]
MIN_P = {"ワイド": 0.05, "馬連": 0.02, "馬単": 0.01, "3連複": 0.01, "3連単": 0.003}  # これより低い組は記録しない
GRID = {t: [round(x, 3) for x in np.r_[np.arange(0.05, 0.30, 0.01), np.arange(0.30, 0.81, 0.05)]] for t in ("ワイド",)}
GRID.update({t: [round(x, 3) for x in np.r_[np.arange(0.02, 0.20, 0.01), np.arange(0.20, 0.61, 0.05)]] for t in ("馬連",)})
GRID.update({t: [round(x, 3) for x in np.r_[np.arange(0.01, 0.10, 0.005), np.arange(0.10, 0.41, 0.025)]] for t in ("馬単", "3連複")})
GRID.update({"3連単": [round(x, 4) for x in np.r_[np.arange(0.003, 0.05, 0.0025), np.arange(0.05, 0.21, 0.01)]]})
BANDS = {"ワイド": [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 1.01], "馬連": [0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 1.01],
         "馬単": [0.01, 0.03, 0.05, 0.1, 0.15, 0.2, 0.3, 1.01], "3連複": [0.01, 0.03, 0.05, 0.1, 0.15, 0.2, 0.3, 1.01],
         "3連単": [0.003, 0.01, 0.02, 0.03, 0.05, 0.1, 1.01]}
MIN_POINTS = 300


def combos(sv, marked, t):
    _, p12, p123 = top3_from_strength(sv, 1.0, 1.0)
    if t == "馬単":
        return {(i, j): p12[i, j] for i, j in itertools.permutations(marked, 2)}
    if t == "馬連":
        return {(i, j): p12[i, j] + p12[j, i] for i, j in itertools.combinations(marked, 2)}
    if t == "3連単":
        return {c: p123[c] for c in itertools.permutations(marked, 3)}
    tri = sum(p123.transpose(q) for q in itertools.permutations(range(3)))
    if t == "3連複":
        return {c: tri[c] for c in itertools.combinations(marked, 3)}
    n = len(sv)
    return {(i, j): float(sum(tri[i, j, m] for m in range(n) if m not in (i, j))) for i, j in itertools.combinations(marked, 2)}


def summarize(rows, rng) -> dict:
    """rows：(race_no, p, 払戻)。95% の範囲はレースを選び直す."""
    if not rows:
        return {"points": 0}
    a = np.array(rows, dtype=float)
    races, inv = np.unique(a[:, 0], return_inverse=True)
    pts, ret = np.bincount(inv), np.bincount(inv, a[:, 2])
    idx = rng.integers(0, len(races), (1000, len(races)))
    boot = ret[idx].sum(1) / (100 * pts[idx].sum(1))
    return {"points": int(len(a)), "races": int(len(races)), "points_per_race": round(len(a) / len(races), 2),
            "pred_hit": round(float(a[:, 1].mean()), 4), "hit": round(float((a[:, 2] > 0).mean()), 4),
            "roi": round(float(a[:, 2].sum() / (100 * len(a))), 4),
            "roi_95": [round(float(np.percentile(boot, 2.5)), 3), round(float(np.percentile(boot, 97.5)), 3)]}


def main() -> None:
    bv.PRED_YEARS = ["2022", "2023", "2024", "2025", "2026"]
    cal = (OUT / "calibration.json").read_bytes()  # prepare() は本番の calibration.json を書き直すので、元に戻す
    d = prepare()
    (OUT / "calibration.json").write_bytes(cal)
    year, gs, odds = d["year"], d["gs"], d["odds"]
    logit = lambda p: np.log(np.clip(p, 1e-9, 1 - 1e-9) / (1 - np.clip(p, 1e-9, 1 - 1e-9)))  # noqa: E731
    pop = popularity(d)
    X2 = stage2_matrix(d, pop)
    y3 = d["is_top3"].astype(float)
    yrs = ["2023", *YEARS]
    pay = load_payouts(yrs)
    classes = load_classes(yrs)
    _, dates = load_extra(yrs)
    recs: dict[str, dict[str, list]] = {y: {t: [] for t in TYPES} for y in yrs}
    race_no = 0
    for y in yrs:
        prev = str(int(y) - 1)
        mt, mp = year == y, year == prev
        a, b = fit_benter([g for g in gs if year[g[0]] == prev], d["la"], d["lm"], d["is_win"])
        cw = benter(gs, d["la"], d["lm"], a, b, d["n"])
        X = np.column_stack([logit(d["ai_top3"]), logit(d["mkt_top3"])])
        comb3 = LogisticRegression(C=1e6, max_iter=1000).fit(X[mp], d["is_top3"][mp]).predict_proba(X)[:, 1]
        lr_m = LogisticRegression(C=1e6, max_iter=1000).fit(logit(d["mkt_top3"][mp])[:, None], d["is_top3"][mp])
        ratio = comb3 / lr_m.predict_proba(logit(d["mkt_top3"])[:, None])[:, 1]
        star = np.zeros(d["n"])
        if y != "2023":  # 2023年は☆なし（しきい値を決めるためだけ）
            before = np.isin(year, [x for x in bv.PRED_YEARS if x < y])
            m2, _ = fit_stage2(X2, y3, year, before & (pop >= MIN_POP), max(x for x in bv.PRED_YEARS if x < y))
            star[mt] = m2.predict(X2[mt]) / fit_market_cal(d["mkt_top3"], y3, before).predict_proba(logit(d["mkt_top3"][mt])[:, None])[:, 1]
        for g in gs:
            rid = str(d["race_id"][g[0]])
            if year[g[0]] != y or rid not in pay or not (d["umaban"][g] > 0).all():
                continue
            if classes.get(rid) == "新馬" or dates.get(rid, "") >= HOLDOUT:
                continue
            mark = assign(g, d["ai_win"], d["ai_top3"], cw * odds, ratio, pop, "B", star)
            marked = [i for i, m in enumerate(mark) if m in USE]
            if len(marked) < 3:
                continue
            race_no += 1
            nums = [int(x) for x in d["umaban"][g]]
            sv = invert_strength(normalize_sum(np.zeros(len(g)), comb3[g], 3.0), 1.0, 1.0)
            for t in TYPES:
                for c, p in combos(sv, marked, t).items():
                    if p >= MIN_P[t]:
                        recs[y][t].append((race_no, float(p), pay[rid].get(t, {}).get(key(t, [nums[i] for i in c]), 0)))
        print(y, race_no, {t: len(v) for t, v in recs[y].items()}, file=sys.stderr, flush=True)
    rng = np.random.default_rng(0)
    out = {"note": __doc__.strip(), "min_points_per_year": MIN_POINTS, "bands": {}, "chosen": {}, "total": {}}
    for t in TYPES:
        allr = [r for y in YEARS for r in recs[y][t]]
        e = BANDS[t]
        out["bands"][t] = {f"{e[k]:.3g}〜{e[k + 1]:.3g}": summarize([r for r in allr if e[k] <= r[1] < e[k + 1]], rng) for k in range(len(e) - 1)}
        out["chosen"][t] = {}
        tot = []
        for y in YEARS:
            prev = str(int(y) - 1)
            ok = [th for th in GRID[t] if sum(r[1] >= th for r in recs[prev][t]) >= MIN_POINTS]
            th = max(ok, key=lambda th: summarize([r for r in recs[prev][t] if r[1] >= th], rng)["roi"]) if ok else GRID[t][0]
            sel = [r for r in recs[y][t] if r[1] >= th]
            tot += sel
            out["chosen"][t][y] = {"threshold": th, **summarize(sel, rng)}
        out["total"][t] = summarize(tot, rng)
        # 参考：しきい値を固定したとき（3年）
        out["chosen"][t]["fixed"] = {str(th): summarize([r for r in allr if r[1] >= th], rng) for th in GRID[t][::3]}
    (OUT / "bet_threshold.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
