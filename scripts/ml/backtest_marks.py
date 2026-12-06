"""AI の印（◎○▲☆△消）を過去レースに付けて、印ごとの成績を出す（前年までで学習して、その年を予測する）.

    cd scripts/ml && python backtest_marks.py   # → data/ml/marks_backtest.json

印の決め方（2026-12-06 から。app/lib/marks.ts の assignAiMarks と同じ。一致テスト：npx tsx scripts/ml/parity_marks.ts が data/ml/parity_marks.json を読む）
上から順に。1頭に印は1つ。☆△消は複数頭に付いてよい。同じ確率なら馬番の小さい順
1. ◎・○・▲：AI の勝率1・2・3位（割高でも外さない。割高＝倍率 0.9 以下なら「割高」の札）
2. ☆：残りで、6番人気以下かつ「人気薄専用の2段目の3着以内確率 ÷ 市場だけを補正した3着以内」が 1.2 以上（train_longshot.py と同じ形を、その年より前の年だけで学習）
3. △：残りで、AI の3着以内確率が6位以内。△の中で一番高い1頭が「推奨」（5〜9番人気なら「推奨・中穴」）
4. 消：残りで、3番人気以内かつ「割高」
2026-12-05 までの決め方（◎＝勝率1位で割高なら次、○＝残りで3着以内確率1位、▲＝勝率上位4頭で単勝の回収見込み1位）は assign_old（old_marks に成績）
- 合わせ方の係数（単勝：条件付きロジット、3着以内：ロジスティック回帰）は、毎年その前の年で決める（backtest_value.py と同じ）
- 印ごとに：頭数、勝率、3着内率、単勝・複勝回収率、市場の確率の帯をそろえた全馬の複勝回収率（人気の偏りを除いた基準）
- 消と比べるため、3番人気以内の馬全体と、そのうち割高な馬全体の成績も出す。確定オッズなので、レース前のオッズでは少し悪くなる
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))
from backtest_value import TEST_YEARS, benter, fit_benter, prepare  # noqa: E402
from train_longshot import MIN_POP, THRESHOLD, fit_market_cal, fit_stage2_avg, popularity, stage2_matrix  # noqa: E402  （PRED_YEARS を 2020年からにする）
import backtest_value as bv  # noqa: E402
from train import OUT  # noqa: E402

MARKS = ["◎", "○", "▲", "☆", "△", "消", "無印"]
EXPENSIVE = 0.9
MIDDLE_POP = (5, 9)  # 推奨・中穴の人気の範囲（app/lib/marks.ts の MIDDLE_POP と同じ）
RULE = "2026-12-06"


def _order(key, num) -> np.ndarray:
    """key の大きい順、同じなら馬番の小さい順（app/lib/marks.ts と同じ）."""
    return np.lexsort((num, -key))


def assign(win, top3, ratio, pop, star, num) -> tuple[list[str], list[bool], list[str]]:
    """1レース分の印（2026-12-06 からの決め方。app/lib/marks.ts の assignAiMarks と同じ）.
    戻り値：印、割高（◎○▲だけ）、推奨（"推奨"・"推奨・中穴"・""）. 引数はレースの馬の並びの配列."""
    k = len(win)
    mark = ["無印"] * k
    ex = [False] * k
    rec = [""] * k
    used = np.zeros(k, bool)
    order_win = _order(win, num)
    order_top3 = _order(top3, num)
    top3_rank = np.empty(k, int)
    top3_rank[order_top3] = np.arange(k)
    for m, i in zip(["◎", "○", "▲"], order_win[:3]):
        mark[i] = m; used[i] = True; ex[i] = bool(ratio[i] <= EXPENSIVE)
    for i in range(k):  # ☆（人気薄専用の2段目）
        if not used[i] and pop[i] >= MIN_POP and star[i] >= THRESHOLD:
            mark[i] = "☆"; used[i] = True
    first = None
    for i in order_top3:  # △（3着以内確率の順。最初の△が推奨）
        if not used[i] and top3_rank[i] < 6:
            mark[i] = "△"; used[i] = True
            if first is None:
                first = i
    if first is not None:
        rec[first] = "推奨・中穴" if MIDDLE_POP[0] <= pop[first] <= MIDDLE_POP[1] else "推奨"
    for i in range(k):  # 消
        if not used[i] and pop[i] <= 3 and ratio[i] <= EXPENSIVE:
            mark[i] = "消"; used[i] = True
    return mark, ex, rec


def assign_old(win, top3, win_ev, ratio, pop, star) -> list[str]:
    """2026-12-05 までの決め方（▲は B）。前→今の比べ用."""
    k = len(win)
    mark = ["無印"] * k
    used = np.zeros(k, bool)
    order_win = np.argsort(-win, kind="stable")
    order_top3 = np.argsort(-top3, kind="stable")
    win_rank = np.empty(k, int)
    win_rank[order_win] = np.arange(k)
    top3_rank = np.empty(k, int)
    top3_rank[order_top3] = np.arange(k)
    for i in order_win:  # ◎
        if ratio[i] > EXPENSIVE:
            mark[i] = "◎"; used[i] = True; break
    for i in order_top3:  # ○
        if not used[i]:
            mark[i] = "○"; used[i] = True; break
    cand = [i for i in range(k) if not used[i] and win_rank[i] < 4]
    if cand:
        i = max(cand, key=lambda j: win_ev[j])
        mark[i] = "▲"; used[i] = True
    for i in range(k):
        if not used[i] and pop[i] >= MIN_POP and star[i] >= THRESHOLD:
            mark[i] = "☆"; used[i] = True
    for i in range(k):
        if not used[i] and top3_rank[i] < 6:
            mark[i] = "△"; used[i] = True
    for i in range(k):
        if not used[i] and pop[i] <= 3 and ratio[i] <= EXPENSIVE:
            mark[i] = "消"; used[i] = True
    return mark


def stats(sel, d, mkt_cal, pool) -> dict:
    n = int(sel.sum())
    if not n:
        return {"n": 0}
    out = {"n": n, "per_race": float(n / len(np.unique(d["race_idx"][pool]))),
           "win_rate": float(d["is_win"][sel].mean()), "top3_rate": float(d["is_top3"][sel].mean()),
           "win_roi": float(d["win_ret"][sel].sum() / (100 * n)), "place_roi": float(d["place_ret"][sel].sum() / (100 * n))}
    edges = np.quantile(mkt_cal[pool], np.linspace(0, 1, 21)[1:-1])
    band = np.searchsorted(edges, mkt_cal)
    all_roi = np.array([d["place_ret"][pool & (band == b)].sum() / (100 * max(1, (pool & (band == b)).sum())) for b in range(20)])
    cnt = np.bincount(band[sel], minlength=20)
    out["place_roi_market_matched"] = float((cnt * all_roi).sum() / cnt.sum())
    return out


def main() -> None:
    d = prepare()
    year, gs, odds = d["year"], d["gs"], d["odds"]
    logit = lambda p: np.log(p / (1 - p))  # noqa: E731
    pop = popularity(d)
    X2 = stage2_matrix(d, pop)
    y3 = d["is_top3"].astype(float)
    out = {"rule": RULE,
           "rules": {"expensive": EXPENSIVE, "middle_pop": list(MIDDLE_POP),
                     "star": {"min_pop": MIN_POP, "threshold": THRESHOLD, "model": "人気薄専用の2段目（train_longshot.py の形）"},
                     "note": "◎○▲＝AI の勝率1・2・3位（割高でも外さない）、☆△消は今までどおり。推奨＝△の中で AI の3着以内確率1位。確定オッズ・確定の払戻"},
           "years": {}}
    num = d["umaban"]
    parity = []
    for y in TEST_YEARS:
        prev = str(int(y) - 1)
        mp, mt = year == prev, year == y
        gp = [g for g in gs if year[g[0]] == prev]
        gt = [g for g in gs if year[g[0]] == y]
        a, b = fit_benter(gp, d["la"], d["lm"], d["is_win"])
        comb_win = benter(gs, d["la"], d["lm"], a, b, d["n"])
        X = np.column_stack([logit(d["ai_top3"]), logit(d["mkt_top3"])])
        lr = LogisticRegression(C=1e6, max_iter=1000).fit(X[mp], d["is_top3"][mp])
        lr_m = LogisticRegression(C=1e6, max_iter=1000).fit(logit(d["mkt_top3"][mp])[:, None], d["is_top3"][mp])
        ratio = lr.predict_proba(X)[:, 1] / lr_m.predict_proba(logit(d["mkt_top3"])[:, None])[:, 1]
        mkt_cal = lr_m.predict_proba(logit(d["mkt_top3"])[:, None])[:, 1]
        win_ev = comb_win * odds
        # ☆：人気薄専用の2段目（その年より前の年だけで学習）÷ 補正した市場（その年より前の年で当てはめ）
        before = np.isin(year, [x for x in bv.PRED_YEARS if x < y])
        m2, _ = fit_stage2_avg(X2, y3, year, before & (pop >= MIN_POP), max(x for x in bv.PRED_YEARS if x < y))  # 2026-12-04 から10本の平均（本番と同じ）
        star = np.zeros(d["n"])
        star[mt] = m2.predict(X2[mt]) / fit_market_cal(d["mkt_top3"], y3, before).predict_proba(np.log(np.clip(d["mkt_top3"][mt], 1e-6, 1 - 1e-6) / (1 - np.clip(d["mkt_top3"][mt], 1e-6, 1 - 1e-6)))[:, None])[:, 1]
        marks = np.empty(d["n"], dtype=object)
        old = np.empty(d["n"], dtype=object)
        ex = np.zeros(d["n"], bool)
        rec = np.empty(d["n"], dtype=object)
        for g in gt:
            mk, e, r = assign(d["ai_win"][g], d["ai_top3"][g], ratio[g], pop[g], star[g], num[g])
            marks[g], ex[g], rec[g] = mk, e, r
            old[g] = assign_old(d["ai_win"][g], d["ai_top3"][g], win_ev[g], ratio[g], pop[g], star[g])
            if y == TEST_YEARS[-1] and len(parity) < 400 and (num[g] > 0).all():  # 一致テストの例（scripts/ml/parity_marks.ts）
                parity.append({"race_id": str(d["race_id"][g[0]]), "horses": [
                    {"num": int(num[i]), "win": float(d["ai_win"][i]), "top3": float(d["ai_top3"][i]), "ratio": float(ratio[i]), "odds": float(odds[i]),
                     "pop": int(pop[i]), "star": float(star[i]), "mark": marks[i], "ex": bool(ex[i]), "rec": rec[i]} for i in g]})
        rec_any = mt & (rec != "")
        tri_other = mt & (marks == "△") & ~rec_any
        top = mt & np.isin(marks, ["◎", "○", "▲"])
        yr = {"races": len(gt), "all": stats(mt, d, mkt_cal, mt), "pop_le3": stats(mt & (pop <= 3), d, mkt_cal, mt),
              "pop_le3_expensive": stats(mt & (pop <= 3) & (ratio <= EXPENSIVE), d, mkt_cal, mt),
              "marks": {m: stats(mt & (marks == m), d, mkt_cal, mt) for m in MARKS},
              "old_marks": {m: stats(mt & (old == m), d, mkt_cal, mt) for m in MARKS},
              "expensive": {m: stats(mt & (marks == m) & ex, d, mkt_cal, mt) for m in ["◎", "○", "▲"]} | {"◎○▲": stats(top & ex, d, mkt_cal, mt)},
              "recommend": stats(rec_any, d, mkt_cal, mt), "recommend_middle": stats(mt & (rec == "推奨・中穴"), d, mkt_cal, mt),
              "triangle_other": stats(tri_other, d, mkt_cal, mt)}
        out["years"][y] = yr
        print(y, json.dumps({m: (v["n"], round(v.get("top3_rate", 0), 3), round(v.get("place_roi", 0), 3))
                             for m, v in yr["marks"].items()}, ensure_ascii=False),
              "推奨", yr["recommend"].get("top3_rate"), "他の△", yr["triangle_other"].get("top3_rate"), file=sys.stderr, flush=True)
    # 同じ確率の扱いも確かめるため、確率を 0.02 刻みに丸めた例（同じ値が多くなる）も足す
    for r in parity[:100]:
        hs = r["horses"]
        w = np.round(np.array([h["win"] for h in hs]) / 0.02) * 0.02
        t3 = np.round(np.array([h["top3"] for h in hs]) / 0.02) * 0.02
        mk, e, rc = assign(w, t3, np.array([h["ratio"] for h in hs]), np.array([h["pop"] for h in hs]), np.array([h["star"] for h in hs]),
                           np.array([h["num"] for h in hs]))
        parity.append({"race_id": r["race_id"] + "_tie", "horses": [h | {"win": float(w[i]), "top3": float(t3[i]), "mark": mk[i], "ex": e[i], "rec": rc[i]}
                                                                  for i, h in enumerate(hs)]})
    (OUT / "parity_marks.json").write_text(json.dumps({"rule": RULE, "expensive": EXPENSIVE, "star": THRESHOLD, "star_min_pop": MIN_POP,
                                                       "middle_pop": list(MIDDLE_POP), "races": parity}, ensure_ascii=False) + "\n", encoding="utf-8")
    (OUT / "marks_backtest.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
