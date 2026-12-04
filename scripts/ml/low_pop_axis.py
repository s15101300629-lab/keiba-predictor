"""「AI が市場より低く見た人気馬」を軸にしない買い方の検証（2026-12-04、依頼者の指示。検証だけ。画面・印・買い目は変えない）.

    cd scripts/ml && python low_pop_axis.py   # → data/ml/low_pop_axis.json

- 低評価の人気馬：1〜5番人気で、人気馬の2段目 A（train_popular.py の形。1〜5番人気まとめて、その年より前で学習）÷ 補正した市場 ≤ 0.85（区切りは前回のまま）
- 人気は popularity.py（同じオッズは馬番の小さい順）
- 今の画面の買い目（確率順）：印（▲は B・☆は人気薄の2段目。backtest_marks.assign）の付いた馬（消を除く）の組み合わせから、
  3着以内の合わせた確率（前の年で当てはめ、合計3）に合う強さを逆算し（ハービル）、確率の高い順に ワイド3・馬連3・3連複5点（backtest_bets2.py の「案1・ハービル」）
- 案1：◎・○が低評価の人気馬なら、その馬を印の馬から外し、AIスコア（3着以内確率）の順で印のない次の馬（消・低評価の人気馬は除く）を入れて選び直す
- 案2：今の買い目のうち、低評価の人気馬を含む組だけ 50円（払戻も半分）
- 案3：低評価の人気馬（どの印でも）を印の馬から外し、代わりは入れない（残りで確率の高い順に同じ点数。足りなければ買える分だけ）
- 単勝・複勝は出さない（依頼者の判断）。新馬（画面は見送りを勧める）と 2026-11-21 以降は除く
- 的中率＝その券種でどれか当たったレースの割合。95% はレースを選び直すブートストラップ（2,000回。今との差も同じ選び直しの中で）
- 確定オッズ・確定の払戻での計算。買う時点のオッズではない
- 採用の基準（結果を見る前に決めた）：全券種の回収率が3年とも今より良く、3年合計で +1pt 以上。かつ的中率の下がり幅が3年とも 5pt 以内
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
from backtest_mark_bets import FIXED_N, USE, key, load_payouts  # noqa: E402
from backtest_marks import assign  # noqa: E402
from backtest_value import TEST_YEARS, benter, fit_benter, prepare  # noqa: E402
from popularity import popularity  # noqa: E402
from star_combos import HOLDOUT, race_dates  # noqa: E402
from train import OUT  # noqa: E402
from train_longshot import MIN_POP, fit_market_cal, fit_stage2, stage2_matrix  # noqa: E402
from tune_params import normalize_sum  # noqa: E402

bv.PRED_YEARS = ["2022", "2023", "2024", "2025", "2026"]
BET_TYPES = ["ワイド", "馬連", "3連複"]
PLANS = ["今", "案1", "案2", "案3"]
LOW = 0.85
MAX_POP = 5
BOOT = 2000
ROI_MARGIN = 0.01
HIT_DROP = 0.05


def logit(p):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return np.log(p / (1 - p))


def combo_probs(s, horses, t):
    """強さ s（ハービル）で、horses（レース内の添字）の組み合わせの確率."""
    _, p12, p123 = top3_from_strength(s, 1.0, 1.0)
    hs = sorted(horses)
    if t == "馬連":
        return {(i, j): p12[i, j] + p12[j, i] for i, j in itertools.combinations(hs, 2)}
    tri = sum(p123.transpose(q) for q in itertools.permutations(range(3)))
    if t == "3連複":
        return {c: tri[c] for c in itertools.combinations(hs, 3)}
    # ワイド：i・j がどちらも3着以内（3頭の組のうち i・j を含むもの）
    n = len(s)
    return {(i, j): float(sum(tri[tuple(sorted((i, j, k)))] for k in range(n) if k not in (i, j))) for i, j in itertools.combinations(hs, 2)}


def pick(s, horses, t):
    pr = combo_probs(s, horses, t)
    return sorted(pr, key=lambda c: -pr[c])[:FIXED_N[t]]


def stage2_A(d, pop, year, y):
    """人気馬の2段目 A（train_popular.py と同じ入力・作り）の、その年の予測."""
    n = d["n"]
    ai_top2 = np.zeros(n)
    field = np.zeros(n)
    for g in d["gs"]:
        t = d["ptop2_raw"][g]
        ai_top2[g] = np.clip(t * min(2, len(g)) / t.sum(), 1e-4, 1 - 1e-4)
        field[g] = len(g)
    X2 = np.column_stack([d["X"], logit(d["ai_top3"]), logit(d["ai_win"]), logit(ai_top2), logit(d["mkt_top3"]), logit(d["mkt_win"]),
                          np.log(d["odds"]), pop, field])
    y3 = d["is_top3"].astype(float)
    fav = pop <= MAX_POP
    tr = np.isin(year, [x for x in bv.PRED_YEARS if x < y])
    m, _ = fit_stage2(X2, y3, year, tr & fav, str(int(y) - 1))
    out = np.full(n, np.nan)
    te = (year == y) & fav
    out[te] = m.predict(X2[te])
    return out


def main() -> None:
    d = prepare()
    year, gs, odds = d["year"], d["gs"], d["odds"]
    pop = popularity(d)
    X2s = stage2_matrix(d, pop)
    y3 = d["is_top3"].astype(float)
    yrs = TEST_YEARS + [str(int(TEST_YEARS[0]) - 1)]
    pay = load_payouts(yrs)
    classes = load_classes(yrs)
    dates = race_dates(yrs)
    rng = np.random.default_rng(0)
    out = {"note": ("低評価の人気馬（1〜5番人気で、人気馬の2段目A÷補正した市場 ≤ 0.85）を軸にしない買い方。1点100円（案2の低評価の人気馬を含む組は50円）・"
                    "確定オッズ・確定の払戻（買う時点のオッズではない）。新馬と 2026-11-21 以降を除く。95% はレースを選び直すブートストラップ"),
           "low": LOW, "years": {}}
    for y in TEST_YEARS:
        prev = str(int(y) - 1)
        mt, mp = year == y, year == prev
        a, b = fit_benter([g for g in gs if year[g[0]] == prev], d["la"], d["lm"], d["is_win"])
        cw = benter(gs, d["la"], d["lm"], a, b, d["n"])
        X = np.column_stack([logit(d["ai_top3"]), logit(d["mkt_top3"])])
        comb3 = LogisticRegression(C=1e6, max_iter=1000).fit(X[mp], d["is_top3"][mp]).predict_proba(X)[:, 1]
        lr_m = LogisticRegression(C=1e6, max_iter=1000).fit(logit(d["mkt_top3"][mp])[:, None], d["is_top3"][mp])
        mcal = lr_m.predict_proba(logit(d["mkt_top3"])[:, None])[:, 1]
        ratio = comb3 / mcal
        before = np.isin(year, [x for x in bv.PRED_YEARS if x < y])
        m2, _ = fit_stage2(X2s, y3, year, before & (pop >= MIN_POP), max(x for x in bv.PRED_YEARS if x < y))
        star = np.zeros(d["n"])
        mc = fit_market_cal(d["mkt_top3"], y3, before).predict_proba(logit(d["mkt_top3"][mt])[:, None])[:, 1]
        star[mt] = m2.predict(X2s[mt]) / mc
        sA = stage2_A(d, pop, year, y)
        low = (pop <= MAX_POP) & (sA / mcal <= LOW)  # NaN は False

        # recs[plan][type] = レースごとの (賭け金, 払戻)
        recs = {p: {t: [] for t in BET_TYPES} for p in PLANS}
        info = {"races": 0, "low_horses": 0, "low_horses_top3": 0, "races_low_honmei": 0, "low_honmei_top3": 0,
                "races_low_taikou": 0, "low_taikou_top3": 0, "races_low_marked": 0, "races_plan1_changed": 0, "races_plan3_changed": 0}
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
            info["races"] += 1
            lw = low[g]
            fin3 = d["is_top3"][g]
            info["low_horses"] += int(lw.sum())
            info["low_horses_top3"] += int((lw & fin3).sum())
            for m, k1, k2 in (("◎", "races_low_honmei", "low_honmei_top3"), ("○", "races_low_taikou", "low_taikou_top3")):
                i = next((i for i, x in enumerate(mark) if x == m), None)
                if i is not None and lw[i]:
                    info[k1] += 1
                    info[k2] += int(fin3[i])
            info["races_low_marked"] += int(any(lw[i] for i in marked))
            nums = [int(x) for x in d["umaban"][g]]
            s = invert_strength(normalize_sum(np.zeros(len(g)), comb3[g], 3.0), 1.0, 1.0)
            # 案1：低評価の◎・○を外し、AIスコア順で印のない次の馬を入れる
            out1 = [i for i in marked if mark[i] in ("◎", "○") and lw[i]]
            h1 = [i for i in marked if i not in out1]
            cand = [i for i in np.argsort(-d["ai_top3"][g], kind="stable") if mark[i] == "無印" and not lw[i]]
            h1 += [int(i) for i in cand[:len(out1)]]
            # 案3：低評価の人気馬を全部外す
            h3 = [i for i in marked if not lw[i]]
            info["races_plan1_changed"] += int(bool(out1))
            info["races_plan3_changed"] += int(len(h3) < len(marked))
            ret = lambda t, c: pay[rid].get(t, {}).get(key(t, [nums[i] for i in c]), 0.0)  # noqa: E731
            for t in BET_TYPES:
                base = pick(s, marked, t)
                for p, hs in (("今", marked), ("案1", h1), ("案3", h3)):
                    cs = base if p == "今" else pick(s, hs, t) if len(hs) >= (3 if t == "3連複" else 2) else []
                    recs[p][t].append((100.0 * len(cs), float(sum(ret(t, c) for c in cs))))
                st = [50.0 if any(lw[i] for i in c) else 100.0 for c in base]
                recs["案2"][t].append((float(sum(st)), float(sum(ret(t, c) * w / 100.0 for c, w in zip(base, st)))))

        def arr(p, t):
            if t == "全券種":
                return np.sum([np.array(recs[p][u]) for u in BET_TYPES], axis=0)
            return np.array(recs[p][t])

        R = info["races"]
        boot = rng.integers(0, R, (BOOT, R))
        yr = {"info": info, "plans": {}}
        for p in PLANS:
            yr["plans"][p] = {}
            for t in BET_TYPES + ["全券種"]:
                a_ = arr(p, t)
                b_ = arr("今", t)
                if t == "全券種":
                    hit = np.any([np.array(recs[p][u])[:, 1] > 0 for u in BET_TYPES], axis=0)
                    hit0 = np.any([np.array(recs["今"][u])[:, 1] > 0 for u in BET_TYPES], axis=0)
                else:
                    hit, hit0 = a_[:, 1] > 0, b_[:, 1] > 0
                stake, ret_ = a_[:, 0], a_[:, 1]
                roi = ret_.sum() / stake.sum() if stake.sum() else None
                rb = ret_[boot].sum(1) / np.maximum(stake[boot].sum(1), 1)
                r0 = b_[:, 1][boot].sum(1) / np.maximum(b_[:, 0][boot].sum(1), 1)
                yr["plans"][p][t] = {
                    "races": R, "stake": float(stake.sum()), "points_per_race": round(float(stake.sum() / 100 / R), 3),
                    "hit_rate": round(float(hit.mean()), 4), "hit_diff": round(float(hit.mean() - hit0.mean()), 4),
                    "roi": None if roi is None else round(float(roi), 4),
                    "roi_95": [round(float(np.percentile(rb, 2.5)), 4), round(float(np.percentile(rb, 97.5)), 4)],
                    "roi_diff": None if roi is None else round(float(roi - b_[:, 1].sum() / b_[:, 0].sum()), 4),
                    "roi_diff_95": [round(float(np.percentile(rb - r0, 2.5)), 4), round(float(np.percentile(rb - r0, 97.5)), 4)],
                    "_stake": float(stake.sum()), "_ret": float(ret_.sum()),
                }
        out["years"][y] = yr
        print(y, json.dumps(info, ensure_ascii=False), json.dumps({p: yr["plans"][p]["全券種"]["roi"] for p in PLANS}), file=sys.stderr, flush=True)
        (OUT / "low_pop_axis.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    # 3年合計と判定
    tot, verdict = {}, {}
    for p in PLANS:
        tot[p] = {}
        for t in BET_TYPES + ["全券種"]:
            st = sum(out["years"][y]["plans"][p][t]["_stake"] for y in TEST_YEARS)
            rt = sum(out["years"][y]["plans"][p][t]["_ret"] for y in TEST_YEARS)
            tot[p][t] = {"roi": round(rt / st, 4) if st else None}
    for p in PLANS[1:]:
        ys = [out["years"][y]["plans"][p]["全券種"] for y in TEST_YEARS]
        roi_up = all(v["roi_diff"] > 0 for v in ys)
        roi_tot = tot[p]["全券種"]["roi"] - tot["今"]["全券種"]["roi"]
        hit_ok = all(v["hit_diff"] >= -HIT_DROP for v in ys)
        verdict[p] = {"roi_up_years": sum(v["roi_diff"] > 0 for v in ys), "roi_total_diff": round(roi_tot, 4), "hit_drop_ok": hit_ok,
                      "usable": roi_up and roi_tot >= ROI_MARGIN and hit_ok,
                      "by_type_roi_up_years": {t: sum(out["years"][y]["plans"][p][t]["roi_diff"] > 0 for y in TEST_YEARS) for t in BET_TYPES}}
    out["total_3years"] = tot
    out["verdict"] = verdict
    (OUT / "low_pop_axis.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(verdict, ensure_ascii=False), file=sys.stderr)


if __name__ == "__main__":
    main()
