"""☆の付け方の比べ（2026-12-10、依頼者の質問「どちらの方があたるか」）.

    cd scripts/ml && python star_compare.py   # → data/ml/star_compare.json（backtest_marks.py と同じ準備。前年までで学習して 2024〜2026年を予測）

現行：残りで 6番人気以下かつ「2段目の3着以内確率 ÷ 補正した市場」≧1.2（オッズを使う）
オッズなしの案（◎○▲＝AI の勝率1・2・3位を除いた残りの馬を、AI の3着以内確率の高い順に並べて）
  m1＝残りの1位の1頭／m12＝残りの1〜2位／m123＝残りの1〜3位／m2＝残りの2位の1頭／m3＝残りの3位の1頭（残り＝◎○▲を除いた馬）
比べるもの：付く頭数、3着内率、単勝・複勝回収率、市場の確率の帯をそろえた複勝回収率（人気の偏りを除いた基準）。確定オッズ・確定の払戻
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))
import backtest_value as bv  # noqa: E402
from backtest_marks import _order, assign, stats  # noqa: E402
from backtest_value import TEST_YEARS, fit_benter  # noqa: E402
from train import OUT  # noqa: E402
from train_longshot import MIN_POP, THRESHOLD, fit_market_cal, fit_stage2_avg, popularity, stage2_matrix  # noqa: E402

VARIANTS = {"m1": [0], "m12": [0, 1], "m123": [0, 1, 2], "m2": [1], "m3": [2]}  # 残り（◎○▲を除く）の中の AI 3着以内確率の順位（0 始まり）


def main() -> None:
    d = bv.prepare()
    year, gs = d["year"], d["gs"]
    logit = lambda p: np.log(p / (1 - p))  # noqa: E731
    pop = popularity(d)
    X2 = stage2_matrix(d, pop)
    y3 = d["is_top3"].astype(float)
    num = d["umaban"]
    out = {"variants": {k: "◎○▲を除いた残りの中で、AI の3着以内確率が %s 位" % "・".join(str(i + 1) for i in v) for k, v in VARIANTS.items()}, "years": {}}
    for y in TEST_YEARS:
        prev = str(int(y) - 1)
        mp, mt = year == prev, year == y
        gt = [g for g in gs if year[g[0]] == y]
        X = np.column_stack([logit(d["ai_top3"]), logit(d["mkt_top3"])])
        lr = LogisticRegression(C=1e6, max_iter=1000).fit(X[mp], d["is_top3"][mp])
        lr_m = LogisticRegression(C=1e6, max_iter=1000).fit(logit(d["mkt_top3"][mp])[:, None], d["is_top3"][mp])
        ratio = lr.predict_proba(X)[:, 1] / lr_m.predict_proba(logit(d["mkt_top3"])[:, None])[:, 1]
        mkt_cal = lr_m.predict_proba(logit(d["mkt_top3"])[:, None])[:, 1]
        before = np.isin(year, [x for x in bv.PRED_YEARS if x < y])
        m2, _ = fit_stage2_avg(X2, y3, year, before & (pop >= MIN_POP), max(x for x in bv.PRED_YEARS if x < y))
        star = np.zeros(d["n"])
        p = np.clip(d["mkt_top3"][mt], 1e-6, 1 - 1e-6)
        star[mt] = m2.predict(X2[mt]) / fit_market_cal(d["mkt_top3"], y3, before).predict_proba(np.log(p / (1 - p))[:, None])[:, 1]
        marks = np.empty(d["n"], dtype=object)
        alt = {k: np.zeros(d["n"], bool) for k in VARIANTS}
        for g in gt:
            mk, _, _ = assign(d["ai_win"][g], d["ai_top3"][g], ratio[g], pop[g], star[g], num[g])
            marks[g] = mk
            top = set(_order(d["ai_win"][g], num[g])[:3].tolist())
            rest = [i for i in _order(d["ai_top3"][g], num[g]).tolist() if i not in top]
            for k, ranks in VARIANTS.items():
                for j in ranks:
                    if j < len(rest):
                        alt[k][g[rest[j]]] = True
        res = {"races": len(gt), "現行（オッズあり）": stats(mt & (marks == "☆"), d, mkt_cal, mt)}
        for k in VARIANTS:
            res[k] = stats(mt & alt[k], d, mkt_cal, mt)
        res["比べる基準：残りの全馬"] = stats(mt & ~np.isin(marks, ["◎", "○", "▲"]), d, mkt_cal, mt)
        for k, sel in [("現行（オッズあり）", mt & (marks == "☆"))] + [(k, mt & alt[k]) for k in VARIANTS]:
            res[k]["mean_pop"] = float(pop[sel].mean())
        out["years"][y] = res
        print(y, {k: (v["n"], round(v.get("top3_rate", 0), 3), round(v.get("place_roi", 0), 3)) for k, v in res.items() if isinstance(v, dict)}, file=sys.stderr, flush=True)
    (OUT / "star_compare.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
