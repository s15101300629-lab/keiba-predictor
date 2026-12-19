"""☆の基準（1.2）の確かめ用に、過去3年の☆の候補を1頭ずつ書き出す（2026-12-18、依頼者「基準の妥当性をもう一度確認したい」）.

    cd scripts/ml && python star_threshold.py   # → data/ml/star_threshold/cand.csv.gz・pool.csv.gz

検証だけ。本番の model_longshot.json・画面は変えない。☆の倍率は backtest_marks.py と同じ作り（その年より前の年だけで学習した
人気薄専用の2段目 10本の平均 ÷ その年より前の年で当てはめた補正した市場）。確定オッズ・確定の払戻。
- cand：☆の候補（6番人気以下で、◎○▲ではない馬）。年・レース・日付・頭数・人気・倍率・3着以内・勝ち・複勝と単勝の払戻・補正した市場の3着以内
- pool：その年の全馬の補正した市場の3着以内と複勝の払戻（市場の確率の帯をそろえた基準の計算用）
基準値ごと・1レースの上限ごと・頭数ごとの集計は、この2つから手元で出す（学習をやり直さずに何通りも比べられるように）。
"""

from __future__ import annotations

import csv
import gzip
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import backtest_value as bv  # noqa: E402
from backtest_value import TEST_YEARS, prepare  # noqa: E402
from star_combos import race_dates  # noqa: E402
from train import OUT  # noqa: E402
from train_longshot import MIN_POP, fit_market_cal, fit_stage2_avg, popularity, stage2_matrix  # noqa: E402

DIR = OUT / "star_threshold"


def main() -> None:
    d = prepare()
    year, gs = d["year"], d["gs"]
    pop = popularity(d)
    X2 = stage2_matrix(d, pop)
    y3 = d["is_top3"].astype(float)
    num = d["umaban"]
    dates = race_dates(TEST_YEARS)
    lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))  # noqa: E731
    DIR.mkdir(parents=True, exist_ok=True)
    with gzip.open(DIR / "cand.csv.gz", "wt", encoding="utf-8", newline="") as fc, gzip.open(DIR / "pool.csv.gz", "wt", encoding="utf-8", newline="") as fp:
        wc, wp = csv.writer(fc), csv.writer(fp)
        wc.writerow(["year", "race_id", "date", "field", "num", "pop", "star", "top3", "win", "place_ret", "win_ret", "mkt_cal", "odds"])
        wp.writerow(["year", "race_id", "mkt_cal", "place_ret"])
        for y in TEST_YEARS:
            mt = year == y
            before = np.isin(year, [x for x in bv.PRED_YEARS if x < y])
            m2, _ = fit_stage2_avg(X2, y3, year, before & (pop >= MIN_POP), max(x for x in bv.PRED_YEARS if x < y))
            cal = fit_market_cal(d["mkt_top3"], y3, before)
            mkt_cal = np.zeros(d["n"])
            mkt_cal[mt] = cal.predict_proba(lg(d["mkt_top3"][mt])[:, None])[:, 1]
            star = np.zeros(d["n"])
            star[mt] = m2.predict(X2[mt]) / mkt_cal[mt]
            for g in [g for g in gs if year[g[0]] == y]:
                rid = str(d["race_id"][g[0]])
                top = set(np.asarray(g)[np.lexsort((num[g], -d["ai_win"][g]))[:3]].tolist())  # ◎○▲（勝率1〜3位、同じなら馬番の小さい順）
                for i in g:
                    wp.writerow([y, rid, f"{mkt_cal[i]:.6f}", int(d["place_ret"][i])])
                    if pop[i] >= MIN_POP and i not in top:
                        wc.writerow([y, rid, dates.get(rid, ""), len(g), int(num[i]), int(pop[i]), f"{star[i]:.6f}", int(d["is_top3"][i]), int(d["is_win"][i]),
                                     int(d["place_ret"][i]), int(d["win_ret"][i]), f"{mkt_cal[i]:.6f}", float(d["odds"][i])])
            print(y, "done", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
