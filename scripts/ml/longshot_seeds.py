"""☆の2段目の揺れと5本の平均（2026-12-04、依頼者の指示。検証だけ。本番の model_longshot.json・画面は変えない）.

    cd scripts/ml && python longshot_seeds.py base   # ①揺れ（seed 1〜5）②5本の平均（1〜5・6〜10）→ data/ml/longshot_seeds/base.json
    cd scripts/ml && python longshot_seeds.py 2020   # ③学習を 2020年から（5本の平均）。同じ表で②も作り直して比べる → data/ml/longshot_seeds/from2020.json
    cd scripts/ml && python longshot_seeds.py ten [年] # 2020年から・10本の平均（seed 1〜10 と 11〜20 の2組）→ data/ml/longshot_seeds/ten_<年>.json（2026-12-04）

③は依頼では 2019年からだったが、2019年の AI の予測は作れない（それより前が 2018年の1年だけで、木の本数を決める検証の年がない。
backtest_value.predict_years が空の学習データで止まった）。なので 2020年から（2020年の AI は 2018年で学び 2019年で本数を決める）。

作りは train_longshot.py と同じ（P2・前の年で木の本数を決めて学び直す）。seed だけ変える（LightGBM の seed が bagging・feature_fraction の乱数を決める）。
予測する年 2024〜2026。☆の決め方（6番人気以下・÷補正した市場 ≥1.2）・印の決め方は backtest_marks.assign（▲は B）のまま。
数える範囲は star_combos.py と同じ（新馬と 2026-11-21 以降は除く）。確定オッズ・確定の払戻。
5本の平均は確率（2段目の出力）を平均してから ÷市場。
"""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import backtest_value as bv  # noqa: E402
from backtest_bets2 import load_classes  # noqa: E402
from backtest_mark_bets import key, load_payouts  # noqa: E402
from backtest_marks import assign, stats  # noqa: E402
from backtest_value import TEST_YEARS, benter, fit_benter  # noqa: E402
from longshot_eval import P2  # noqa: E402
from star_combos import HOLDOUT, race_dates, summarize, tickets  # noqa: E402
from train import OUT  # noqa: E402
from train_longshot import MIN_POP, fit_market_cal, popularity, stage2_matrix  # noqa: E402

DIR = OUT / "longshot_seeds"
COMBOS = ["ワイド◎-☆", "ワイド○-☆", "3連複◎○-☆（1点）"]
EPS = 1e-6


def lg(p):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return np.log(p / (1 - p))


def logloss(p, y):
    p = np.clip(p, EPS, 1 - EPS)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def fit_seed(X2, y, year, train_mask, last_year, seed):
    """train_longshot.fit_stage2 と同じ。seed だけ変える."""
    P = dict(P2, seed=seed)
    fit, val = train_mask & (year != last_year), train_mask & (year == last_year)
    b = lgb.train(P, lgb.Dataset(X2[fit], y[fit]), 3000, valid_sets=[lgb.Dataset(X2[val], y[val])],
                  callbacks=[lgb.early_stopping(100, verbose=False)])
    rounds = max(b.best_iteration, 50)
    return lgb.train(P, lgb.Dataset(X2[train_mask], y[train_mask]), rounds), rounds


def save(m, name):
    DIR.mkdir(parents=True, exist_ok=True)
    with gzip.open(DIR / f"{name}.txt.gz", "wt", encoding="utf-8") as f:
        f.write(m.model_to_string())


class YearCtx:
    """1年分の印に要るもの（2段目以外）。backtest_marks / star_combos と同じ."""

    def __init__(self, d, y, pop, pay, classes, dates):
        year, gs = d["year"], d["gs"]
        prev = str(int(y) - 1)
        mp = year == prev
        a, b = fit_benter([g for g in gs if year[g[0]] == prev], d["la"], d["lm"], d["is_win"])
        self.win_ev = benter(gs, d["la"], d["lm"], a, b, d["n"]) * d["odds"]
        X = np.column_stack([lg(d["ai_top3"]), lg(d["mkt_top3"])])
        comb3 = LogisticRegression(C=1e6, max_iter=1000).fit(X[mp], d["is_top3"][mp]).predict_proba(X)[:, 1]
        lr_m = LogisticRegression(C=1e6, max_iter=1000).fit(lg(d["mkt_top3"][mp])[:, None], d["is_top3"][mp])
        self.mkt_cal = lr_m.predict_proba(lg(d["mkt_top3"])[:, None])[:, 1]
        self.ratio = comb3 / self.mkt_cal
        self.races = []
        for g in gs:
            rid = str(d["race_id"][g[0]])
            if year[g[0]] != y or rid not in pay or not (d["umaban"][g] > 0).all():
                continue
            if classes.get(rid) == "新馬" or dates.get(rid, "") >= HOLDOUT:
                continue
            self.races.append(g)
        self.pool = np.zeros(d["n"], bool)
        for g in self.races:
            self.pool[g] = True
        self.long = (year == y) & (pop >= MIN_POP)  # logloss を見る行（6番人気以下、その年の全レース）


def evaluate(d, ctx: YearCtx, pop, star, pay, rng) -> tuple[dict, np.ndarray]:
    """star（÷市場の比）で印を付け、☆の成績と組み合わせ。☆の行の印（bool）も返す."""
    is_star = np.zeros(d["n"], bool)
    res = {k: [] for k in COMBOS}
    for g in ctx.races:
        rid = str(d["race_id"][g[0]])
        mark = assign(g, d["ai_win"], d["ai_top3"], ctx.win_ev, ctx.ratio, pop, "B", star)
        nums = [int(x) for x in d["umaban"][g]]
        by: dict[str, list[int]] = {}
        for i, m in enumerate(mark):
            by.setdefault(m, []).append(nums[i])
        for i, m in enumerate(mark):
            if m != "☆":
                continue
            is_star[g[i]] = True
            t_all = tickets(by, nums[i])
            for name in COMBOS:
                t, combos = t_all[name]
                pays = [pay[rid].get(t, {}).get(key(t, c), 0) for c in combos]
                res[name].append((len(combos), sum(pays), sum(p > 0 for p in pays)))
    s = stats(is_star, d, ctx.mkt_cal, ctx.pool)
    out = {"stars": s["n"], "star_top3_rate": s.get("top3_rate"), "star_place_roi": s.get("place_roi"),
           "star_place_roi_market_matched": s.get("place_roi_market_matched"),
           "combos": {k: summarize(v, rng) for k, v in res.items()}}
    return out, is_star


def spread(vals) -> dict:
    a = np.array([v for v in vals if v is not None], float)
    return {"values": [round(float(v), 5) for v in a], "min": round(float(a.min()), 5), "max": round(float(a.max()), 5),
            "range": round(float(a.max() - a.min()), 5), "median": round(float(np.median(a)), 5),
            "sd": round(float(a.std(ddof=1)), 5) if len(a) > 1 else 0.0}


def flat(r: dict) -> dict:
    """1本分の結果 → 比べる数字の一覧."""
    o = {k: r[k] for k in ("logloss_pop6", "stars", "star_top3_rate", "star_place_roi", "star_place_roi_market_matched")}
    for k in COMBOS:
        o[f"{k}_roi"] = r["combos"][k].get("roi")
    return o


def ai_quality(d) -> dict:
    out = {}
    for y in sorted(set(d["year"].tolist())):
        m = d["year"] == y
        yt = d["is_top3"][m].astype(float)
        out[y] = {"rows": int(m.sum()), "logloss_top3": round(logloss(d["ai_top3"][m], yt), 5),
                  "auc_top3": round(float(roc_auc_score(yt, d["ai_top3"][m])), 5),
                  "logloss_win": round(logloss(d["ai_win"][m], d["is_win"][m].astype(float)), 5),
                  "auc_win": round(float(roc_auc_score(d["is_win"][m], d["ai_win"][m])), 5)}
    return out


def run(mode: str, only_year: str | None = None) -> None:
    cal_path = OUT / "calibration.json"
    cal_text = cal_path.read_text(encoding="utf-8") if cal_path.exists() else None
    bv.PRED_YEARS = [str(y) for y in range(2020 if mode in ("2020", "ten") else 2022, 2027)]
    d = bv.prepare()
    if cal_text is not None:  # prepare() が書き換えるので元に戻す（本番のファイルは変えない）
        cal_path.write_text(cal_text, encoding="utf-8")
    year = d["year"]
    pop = popularity(d)
    X2 = stage2_matrix(d, pop)
    y3 = d["is_top3"].astype(float)
    yrs = TEST_YEARS + [str(int(TEST_YEARS[0]) - 1)]
    pay, classes, dates = load_payouts(yrs), load_classes(yrs), race_dates(yrs)
    out = {"note": "☆の2段目の seed を変えた比較。確定オッズ・確定の払戻（買う時点のオッズではない）。数える範囲は新馬と 2026-11-21 以降を除く。"
                   "logloss_pop6 はその年の6番人気以下の全行（新馬・11-21以降も含む）", "mode": mode,
           "pred_years": bv.PRED_YEARS, "years": {}}
    if mode == "2020":
        out["ai_quality"] = ai_quality(d)
        variants = {"avg_2022": ("2022", range(1, 6)), "avg_2020": ("2020", range(1, 6))}
    elif mode == "ten":
        out["ai_quality"] = ai_quality(d)
        variants = {"ten": ("2020", range(1, 21))}
    else:
        variants = {"seeds": ("2022", range(1, 11))}
    for y in TEST_YEARS:
        if only_year and y != only_year:
            continue
        rng = np.random.default_rng(0)
        ctx = YearCtx(d, y, pop, pay, classes, dates)
        mt = year == y
        last = str(int(y) - 1)
        mc = fit_market_cal(d["mkt_top3"], y3, np.isin(year, [x for x in bv.PRED_YEARS if x < y])).predict_proba(lg(d["mkt_top3"][mt])[:, None])[:, 1]
        yr: dict = {"races": len(ctx.races)}
        preds: dict[str, dict[int, np.ndarray]] = {}
        for vname, (frm, seeds) in variants.items():
            tr_years = [x for x in bv.PRED_YEARS if frm <= x < y]
            train = np.isin(year, tr_years) & (pop >= MIN_POP)
            preds[vname] = {}
            for s in seeds:
                m, rounds = fit_seed(X2, y3, year, train, last, s)
                if mode != "ten":  # ten は 60本あるので保存しない
                    save(m, f"{mode}_{vname}_{y}_s{s}")
                yr.setdefault("rounds", {})[f"{vname}_s{s}"] = rounds
                p = np.zeros(d["n"])
                p[mt] = m.predict(X2[mt])
                preds[vname][s] = p
                print(y, vname, s, rounds, file=sys.stderr, flush=True)
            yr.setdefault("train_rows", {})[vname] = int(train.sum())

        def judge(p, name):
            star = np.zeros(d["n"])
            star[mt] = p[mt] / mc
            r, is_star = evaluate(d, ctx, pop, star, pay, rng)
            r["logloss_pop6"] = round(logloss(p[ctx.long], y3[ctx.long]), 5)
            yr.setdefault("runs", {})[name] = r
            return is_star

        if mode == "base":
            P = preds["seeds"]
            stars = {s: judge(P[s], f"seed{s}") for s in range(1, 6)}
            singles = [flat(yr["runs"][f"seed{s}"]) for s in range(1, 6)]
            yr["single_spread"] = {k: spread([x[k] for x in singles]) for k in singles[0]}
            cnt = sum(stars[s].astype(int) for s in range(1, 6))
            yr["overlap"] = {"horses_any": int((cnt >= 1).sum()), "in_2plus_seeds": int((cnt >= 2).sum()),
                             "in_1_seed_only": int((cnt == 1).sum()), "in_all_5": int((cnt == 5).sum())}
            a = judge(np.mean([P[s] for s in range(1, 6)], axis=0), "avg1_5")
            b = judge(np.mean([P[s] for s in range(6, 11)], axis=0), "avg6_10")
            ra, rb = yr["runs"]["avg1_5"], yr["runs"]["avg6_10"]
            yr["avg_compare"] = {"star_count_diff": rb["stars"] - ra["stars"], "star_changed_horses": int((a ^ b).sum()),
                                 "combo_roi_diff": {k: round((rb["combos"][k].get("roi") or 0) - (ra["combos"][k].get("roi") or 0), 4) for k in COMBOS},
                                 "logloss_pop6_diff": round(rb["logloss_pop6"] - ra["logloss_pop6"], 5)}
        elif mode == "ten":
            P = preds["ten"]
            # 1本ずつの logloss（参考。印は付けない）
            yr["single_logloss_pop6"] = {f"seed{s}": round(logloss(P[s][ctx.long], y3[ctx.long]), 5) for s in P}
            a = judge(np.mean([P[s] for s in range(1, 11)], axis=0), "avg1_10")
            b = judge(np.mean([P[s] for s in range(11, 21)], axis=0), "avg11_20")
            ra, rb = yr["runs"]["avg1_10"], yr["runs"]["avg11_20"]
            yr["avg_compare"] = {"star_count_diff": rb["stars"] - ra["stars"], "star_changed_horses": int((a ^ b).sum()),
                                 "star_both": int((a & b).sum()),
                                 "combo_roi_diff": {k: round((rb["combos"][k].get("roi") or 0) - (ra["combos"][k].get("roi") or 0), 4) for k in COMBOS},
                                 "logloss_pop6_diff": round(rb["logloss_pop6"] - ra["logloss_pop6"], 5)}
        else:
            for vname in variants:
                judge(np.mean(list(preds[vname].values()), axis=0), vname)
        out["years"][y] = yr
        DIR.mkdir(parents=True, exist_ok=True)
        fname = {"base": "base", "2020": "from2020", "ten": f"ten_{only_year}" if only_year else "ten"}[mode]
        (DIR / f"{fname}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else "base", sys.argv[2] if len(sys.argv) > 2 else None)
