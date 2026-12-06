"""買い目「確率が高い」の過去成績（2026-12-04、依頼者の指示。検証だけ）の入力を作る.

    cd scripts/ml && python high_prob_inputs.py && npx tsx high_prob_bets.ts   # → data/ml/high_prob_bets.json

画面と同じ計算（app/lib/raceBets.ts。day_bets.ts と同じ形）を過去の年に当てるため、年ごとに次を data/ml/cache/high_prob/{年}.json.gz に書く
（大きいので commit しない。high_prob_bets.ts が読む）。
- 各レース：馬番・着順・確定の単勝オッズ・本体の確率（その年より前で学習したモデル。backtest_value.prepare。T は前の年で決めてかけ済み）・本体の入力（239項目）・払戻
- 係数：合わせる係数（単勝の条件付きロジット・3着以内のロジスティック回帰・市場だけの補正）は前の年で当てはめ（backtest_marks.py と同じ）
- ☆の2段目：その年より前の年（2020年〜）の6番人気以下で、seed 1〜10 の10本（本番と同じ形。fit_stage2_avg）。市場の補正もその年より前で
- 2023〜2026年。2023年は、しきい値を決めるときに見ていない年として出す
組み合わせの確定オッズ（data/jra-odds）は 2026-09-26 からしかないので、馬連・3連複を実際のオッズと合わせる部分は使わない（画面ではオッズがあると合わせる）。
"""

from __future__ import annotations

import csv
import gzip
import json
import re
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_longshot import EXTRA, MIN_POP, THRESHOLD, fit_market_cal, fit_stage2_avg, popularity, stage2_matrix  # noqa: E402  （PRED_YEARS を 2020年からにする）
import backtest_value as bv  # noqa: E402
from backtest_mark_bets import TYPES, load_payouts  # noqa: E402
from backtest_bets2 import load_classes  # noqa: E402
from backtest_value import fit_benter  # noqa: E402
from features import FEATURES  # noqa: E402
from train import DATA, OUT, export_model  # noqa: E402

YEARS = ["2023", "2024", "2025", "2026"]


def load_dates(years) -> tuple[dict[str, str], dict[str, str]]:
    """日付と、重賞の格（G1・G2・G3。成績表のレース名の（ＧⅠ）など。Ｊ・Ｇ は除く。2026-12-05）."""
    out, grade = {}, {}
    for y in years:
        with (DATA / "csv" / y / "races.csv").open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                out[r["race_id"]] = r["date"]
                m = re.search(r"[（(]([ＪJ]・)?[ＧG]([ⅠⅡⅢ])[）)]", r["race_name"])
                if m and not m.group(1):
                    grade[r["race_id"]] = "G" + {"Ⅰ": "1", "Ⅱ": "2", "Ⅲ": "3"}[m.group(2)]
    return out, grade


def main() -> None:
    cal = (OUT / "calibration.json").read_bytes()  # prepare() は本番の calibration.json を書き直すので、元に戻す
    d = bv.prepare()
    (OUT / "calibration.json").write_bytes(cal)
    bands = json.loads((OUT / "value_combine.json").read_text(encoding="utf-8"))["bands"]
    year, gs = d["year"], d["gs"]
    logit = lambda p: np.log(np.clip(p, 1e-9, 1 - 1e-9) / (1 - np.clip(p, 1e-9, 1 - 1e-9)))  # noqa: E731
    pop = popularity(d)
    X2 = stage2_matrix(d, pop)
    y3 = d["is_top3"].astype(float)
    pay = load_payouts(YEARS, TYPES + ["単勝", "複勝"])  # 単勝・複勝は印の成績（marks_compare.ts）用。2026-12-06
    classes = load_classes(YEARS)
    dates, grades = load_dates(YEARS)
    dst = OUT / "cache" / "high_prob"
    dst.mkdir(parents=True, exist_ok=True)
    feats = FEATURES + EXTRA
    for y in YEARS:
        prev = str(int(y) - 1)
        mp = year == prev
        a, b = fit_benter([g for g in gs if year[g[0]] == prev], d["la"], d["lm"], d["is_win"])
        X = np.column_stack([logit(d["ai_top3"]), logit(d["mkt_top3"])])
        lr = LogisticRegression(C=1e6, max_iter=1000).fit(X[mp], d["is_top3"][mp])
        lr_m = LogisticRegression(C=1e6, max_iter=1000).fit(logit(d["mkt_top3"][mp])[:, None], d["is_top3"][mp])
        before = np.isin(year, [x for x in bv.PRED_YEARS if x < y])
        m2, rounds = fit_stage2_avg(X2, y3, year, before & (pop >= MIN_POP), max(x for x in bv.PRED_YEARS if x < y))
        mc = fit_market_cal(d["mkt_top3"], y3, before)
        config = {
            "calibration": {"top3": 1.0, "top2": 1.0, "win": 1.0},  # 確率は T をかけ済み
            "valueModel": {"fitted_year": prev, "bands": bands,
                           "combined": {"ai": float(lr.coef_[0][0]), "market": float(lr.coef_[0][1]), "intercept": float(lr.intercept_[0])},
                           "market_only": {"market": float(lr_m.coef_[0][0]), "intercept": float(lr_m.intercept_[0])},
                           "win": {"ai": float(a), "market": float(b), "fitted_year": prev}},
            "longshotModel": {"features": feats, "objective": "binary", "trees": [],
                              "members": [{"features": feats, "objective": "binary", "trees": export_model(m)["trees"]} for m in m2.models],
                              "min_pop": MIN_POP, "threshold": THRESHOLD, "rounds": rounds,
                              "market_cal": {"coef": float(mc.coef_[0][0]), "intercept": float(mc.intercept_[0])}},
        }
        races = []
        for g in gs:
            rid = str(d["race_id"][g[0]])
            if year[g[0]] != y or not (d["umaban"][g] > 0).all():
                continue
            races.append({"race_id": rid, "date": dates.get(rid, ""), "shinba": classes.get(rid) == "新馬", "grade": grades.get(rid), "payouts": pay.get(rid, {}),
                          "horses": [{"n": int(d["umaban"][i]), "finish": int(d["finish"][i]), "odds": float(d["odds"][i]),
                                      "top3": float(d["ptop3_raw"][i]), "top2": float(d["ptop2_raw"][i]), "win": float(d["pwin_raw"][i]),
                                      "x": [None if np.isnan(v) else float(v) for v in d["X"][i]]} for i in g]})
        with gzip.open(dst / f"{y}.json.gz", "wt", encoding="utf-8") as f:
            json.dump({"year": y, "features": FEATURES, "types": TYPES, "config": config, "races": races}, f, ensure_ascii=False, separators=(",", ":"))
        print(y, len(races), "races", "stage2 rounds", rounds, file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
