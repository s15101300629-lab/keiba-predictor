"""印の決め方の案（指示3）と、買うレース・券種を絞った場合（指示4）の比較（2026-11-30、第三者レビューの指示）.

    cd scripts/ml && python compare_marks_v2.py   # → data/ml/marks_v2.json（指示3）・data/ml/buy_filter.json（指示4）

共通：前年までで学習したモデルで 2024〜2026年を予測（backtest_value.prepare）。設定（合わせ方の係数・☆の2段目・しきい値）は前の年まで。
確定の払戻・1点100円。新馬と 2026-11-21 以降は除く。画面は変えない。
買い目は画面と同じ「印の馬（消を除く）から、合わせた3着以内確率から逆算した強さ・ハービルで確率の高い順」
（ワイド3・馬連3・馬単3・3連複5・3連単6点）。95% の範囲はレースを選び直したブートストラップ（1,000回）。

指示3（印）
- 今：backtest_marks.assign の B（今の画面と同じ）
- A：○・△を、AI だけの3着以内確率ではなく AI と市場を合わせた3着以内確率（comb3）の順で付ける（◎は今のまま AI の勝率）
- B：▲を「AI の3着以内確率 ÷ 補正した市場の3着以内確率が一番大きい馬（2〜8番人気、AI の3着以内確率の順位6位以内）」にする
- C：△のうち6番人気以下の枠は、今と同じ数だけ☆の2段目の確率の順で選ぶ。距離延長200m以上・芝ダ替わり・連闘〜中1週（14日以内）・
     減量騎手（成績表の騎手の記号あり）・出走2回以下の6番人気以下は△にしない（その枠は空ける）
- ABC：A・B・C を全部
- D：消が付いたレースだけ、消の馬を除いたワイド・3連複を買う（今の印。消は今も買い目に入れていない）
指示4（買い方。印は今のまま）
1 券種をワイドと馬連だけ（各3点）／2 買うレースを絞る（◎が1番人気でない・合わせた◎の勝率が t 以上・消がある・☆がいる。t は前の年で決める）／
3 ☆の買い目だけ（ワイド◎-☆・○-☆、3連複◎○-☆）
"""

from __future__ import annotations

import csv
import itertools
import re
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))
import backtest_value as bv  # noqa: E402
from backtest_bets2 import invert_strength, load_classes, top3_from_strength  # noqa: E402
from backtest_mark_bets import FIXED_N, TYPES, USE, key, load_payouts  # noqa: E402
from backtest_marks import EXPENSIVE, MARKS, assign, stats  # noqa: E402
from backtest_value import benter, fit_benter, prepare  # noqa: E402
from features import FEATURES  # noqa: E402
from train import DATA, OUT  # noqa: E402
from train_longshot import MIN_POP, THRESHOLD, fit_market_cal, fit_stage2, popularity, stage2_matrix  # noqa: E402
from tune_params import normalize_sum  # noqa: E402

HOLDOUT = "2026-11-21"
YEARS = ["2024", "2025", "2026"]
BOOT = 1000


def load_extra(years) -> tuple[dict, dict]:
    """(race_id, 馬番) → 減量騎手か。race_id → 日付."""
    mark, dates = {}, {}
    for y in years:
        with (DATA / "csv" / y / "results.csv").open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["umaban"]:
                    mark[(r["race_id"], int(r["umaban"]))] = bool(r["jockey_mark"])
        with (DATA / "csv" / y / "races.csv").open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                dates[r["race_id"]] = r["date"]
    return mark, dates


def assign_variant(v: str, g, d, cw, odds, ratio, comb3, ai_mkt, pop, star, s2p, danger) -> list[str]:
    """v：base・A・B・C・ABC."""
    top3 = comb3 if "A" in v and v != "base" else d["ai_top3"]
    mark = assign(g, d["ai_win"], top3, cw * odds, ratio, pop, "B", star)
    k = len(g)
    if "B" in v and v != "base":  # ▲を AI÷市場 が一番大きい馬に（2〜8番人気・AI の3着以内の順位6位以内）
        r_ai = np.empty(k, int)
        r_ai[np.argsort(-d["ai_top3"][g], kind="stable")] = np.arange(k)
        cand = [i for i in range(k) if mark[i] not in ("◎", "○", "☆") and 2 <= pop[g][i] <= 8 and r_ai[i] < 6]
        old = [i for i in range(k) if mark[i] == "▲"]
        if cand:
            new = max(cand, key=lambda i: ai_mkt[g][i])
            for i in old:
                mark[i] = "無印"
            mark[new] = "▲"
            # 外れた▲・空いた馬は、△・消の決まりで付け直す
            order = np.argsort(-top3[g], kind="stable")
            rank = np.empty(k, int)
            rank[order] = np.arange(k)
            for i in range(k):
                if mark[i] == "無印" and rank[i] < 6:
                    mark[i] = "△"
            for i in range(k):
                if mark[i] == "△" and rank[i] >= 6:
                    mark[i] = "無印"
            for i in range(k):
                if mark[i] == "無印" and pop[g][i] <= 3 and ratio[g][i] <= EXPENSIVE:
                    mark[i] = "消"
    if "C" in v and v != "base":  # △の6番人気以下の枠：☆の2段目の確率の順、危ない型は外す
        low = [i for i in range(k) if mark[i] == "△" and pop[g][i] >= MIN_POP]
        if low:
            for i in low:
                mark[i] = "無印"
            cand = [i for i in range(k) if mark[i] == "無印" and pop[g][i] >= MIN_POP]
            cand = sorted(cand, key=lambda i: -s2p[g][i])[:len(low)]
            for i in cand:
                if not danger[g][i]:
                    mark[i] = "△"
    return mark


def race_bets(sv, nums, marked, pay_r, types=TYPES) -> dict[str, tuple[int, float, int]]:
    """画面と同じ確率順の買い目：券種 → (点数, 払戻, 的中数)."""
    _, p12, p123 = top3_from_strength(sv, 1.0, 1.0)
    tri = sum(p123.transpose(q) for q in itertools.permutations(range(3)))
    out = {}
    for t in types:
        if t == "馬単":
            probs = {(i, j): p12[i, j] for i, j in itertools.permutations(marked, 2)}
        elif t == "馬連":
            probs = {(i, j): p12[i, j] + p12[j, i] for i, j in itertools.combinations(marked, 2)}
        elif t == "3連単":
            probs = {c: p123[c] for c in itertools.permutations(marked, 3)}
        elif t == "3連複":
            probs = {c: tri[c] for c in itertools.combinations(marked, 3)}
        else:  # ワイド：2頭がどちらも3着以内
            n = len(sv)
            probs = {(i, j): float(sum(tri[tuple(sorted((i, j, m)))] for m in range(n) if m not in (i, j)) / 1.0)
                     for i, j in itertools.combinations(marked, 2)}
        ranked = sorted(probs, key=lambda c: -probs[c])[:FIXED_N[t]]
        pays = [pay_r.get(t, {}).get(key(t, [nums[i] for i in c]), 0) for c in ranked]
        out[t] = (len(ranked), float(sum(pays)), int(sum(p > 0 for p in pays)))
    return out


def summarize(recs: list[tuple[int, float, int]], rng, n_races_all: int | None = None) -> dict:
    a = np.array(recs, dtype=float).reshape(-1, 3)
    a = a[a[:, 0] > 0]
    if not len(a):
        return {"races": 0}
    pts, ret = a[:, 0].sum(), a[:, 1].sum()
    idx = rng.integers(0, len(a), (BOOT, len(a)))
    boot = a[idx, 1].sum(1) / (100 * a[idx, 0].sum(1))
    out = {"races": int(len(a)), "points": int(pts), "points_per_race": round(pts / len(a), 2),
           "race_hit_rate": round(float((a[:, 2] > 0).mean()), 4), "roi": round(ret / (100 * pts), 4),
           "roi_95": [round(float(np.percentile(boot, 2.5)), 3), round(float(np.percentile(boot, 97.5)), 3)]}
    if n_races_all:
        out["share_of_races"] = round(len(a) / n_races_all, 3)
    return out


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
    jmark, dates = load_extra(yrs)
    fi = {f: FEATURES.index(f) for f in ("dist_change", "surface_change", "days_since_last", "n_prior")}
    Xf = d["X"]
    nan0 = lambda v: np.nan_to_num(v, nan=0.0)  # noqa: E731
    apprentice = np.array([jmark.get((str(d["race_id"][i]), int(d["umaban"][i])), False) for i in range(d["n"])])
    danger = ((nan0(Xf[:, fi["dist_change"]]) >= 200) | (nan0(Xf[:, fi["surface_change"]]) == 1)
              | ((Xf[:, fi["days_since_last"]] <= 14) & ~np.isnan(Xf[:, fi["days_since_last"]]))
              | apprentice | (nan0(Xf[:, fi["n_prior"]]) <= 2))
    rng = np.random.default_rng(0)
    variants = ["base", "A", "B", "C", "ABC"]
    marks_out = {"note": __doc__.split("指示4")[0].strip(), "years": {}, "total": {}}
    buy_out = {"note": "指示4。印は今のまま（backtest_marks の B）。" + "1点100円・確定の払戻。新馬と 2026-11-21 以降は除く", "years": {}, "total": {}}
    tot_marks: dict = {v: {"sel": [], "bets": {}} for v in variants}
    tot_buy: dict = {}
    per_year_recs: dict[str, list[dict]] = {}
    for y in yrs:
        prev = str(int(y) - 1)
        mt, mp = year == y, year == prev
        a, b = fit_benter([g for g in gs if year[g[0]] == prev], d["la"], d["lm"], d["is_win"])
        cw = benter(gs, d["la"], d["lm"], a, b, d["n"])
        X = np.column_stack([logit(d["ai_top3"]), logit(d["mkt_top3"])])
        comb3 = LogisticRegression(C=1e6, max_iter=1000).fit(X[mp], d["is_top3"][mp]).predict_proba(X)[:, 1]
        lr_m = LogisticRegression(C=1e6, max_iter=1000).fit(logit(d["mkt_top3"][mp])[:, None], d["is_top3"][mp])
        mkt_cal = lr_m.predict_proba(logit(d["mkt_top3"])[:, None])[:, 1]
        ratio = comb3 / mkt_cal
        ai_mkt = d["ai_top3"] / mkt_cal
        star = np.zeros(d["n"])
        s2p = np.zeros(d["n"])
        before = np.isin(year, [x for x in bv.PRED_YEARS if x < y])
        if y != "2023":  # 2023年は2段目を学べる年が1年しかないので☆なし（指示4のしきい値を決めるためだけに使う）
            m2, _ = fit_stage2(X2, y3, year, before & (pop >= MIN_POP), max(x for x in bv.PRED_YEARS if x < y))
            s2p[mt] = m2.predict(X2[mt])
            star[mt] = s2p[mt] / fit_market_cal(d["mkt_top3"], y3, before).predict_proba(logit(d["mkt_top3"][mt])[:, None])[:, 1]
        sel = np.zeros(d["n"], bool)
        recs = []
        mk_all = {v: np.empty(d["n"], dtype=object) for v in variants}
        bets_v: dict = {v: {} for v in variants}
        for g in gs:
            rid = str(d["race_id"][g[0]])
            if year[g[0]] != y or rid not in pay or not (d["umaban"][g] > 0).all():
                continue
            if classes.get(rid) == "新馬" or dates.get(rid, "") >= HOLDOUT:
                continue
            sel[g] = True
            nums = [int(x) for x in d["umaban"][g]]
            sv = invert_strength(normalize_sum(np.zeros(len(g)), comb3[g], 3.0), 1.0, 1.0)
            for v in variants if y != "2023" else ["base"]:
                mark = assign_variant(v, g, d, cw, odds, ratio, comb3, ai_mkt, pop, star, s2p, danger)
                mk_all[v][g] = mark
                marked = [i for i, m in enumerate(mark) if m in USE]
                if len(marked) < 3:
                    continue
                for t, r in race_bets(sv, nums, marked, pay[rid]).items():
                    bets_v[v].setdefault(t, []).append(r)
                if v == "base":
                    by = {}
                    for i, m in enumerate(mark):
                        by.setdefault(m, []).append(i)
                    bets = {t: bets_v[v][t][-1] for t in TYPES}
                    hon = by.get("◎", [None])[0]
                    stars = by.get("☆", [])
                    sb = {}
                    for st in stars:  # ☆の買い目
                        for m in ("◎", "○"):
                            for x in by.get(m, []):
                                c = [nums[x], nums[st]]
                                p = pay[rid].get("ワイド", {}).get(key("ワイド", c), 0)
                                z = sb.setdefault(f"ワイド{m}-☆", [0, 0.0, 0])
                                z[0] += 1; z[1] += p; z[2] += p > 0
                        top = by.get("◎", []) + by.get("○", [])
                        if len(top) == 2:
                            c = [nums[top[0]], nums[top[1]], nums[st]]
                            p = pay[rid].get("3連複", {}).get(key("3連複", c), 0)
                            z = sb.setdefault("3連複◎○-☆", [0, 0.0, 0])
                            z[0] += 1; z[1] += p; z[2] += p > 0
                    recs.append({"bets": bets, "star_bets": {k2: tuple(v2) for k2, v2 in sb.items()},
                                 "hon_not_fav": hon is not None and pop[g][hon] != 1,
                                 "hon_win": float(cw[g][hon] / cw[g].sum()) if hon is not None else 0.0,
                                 "kesu": "消" in by, "star": bool(stars),
                                 # D：消のあるレースのワイド・3連複（消は今も買い目に入っていない）
                                 })
        per_year_recs[y] = recs
        if y == "2023":
            continue
        # --- 指示3 ---
        ym = {}
        for v in variants:
            ym[v] = {"marks": {m: stats(sel & (mk_all[v] == m), d, mkt_cal, sel) for m in MARKS},
                     "bets": {t: summarize(r, rng) for t, r in bets_v[v].items()}}
            allb = [tuple(np.sum(r, axis=0)) for r in zip(*[bets_v[v][t] for t in TYPES])] if bets_v[v] else []
            ym[v]["bets"]["全券種"] = summarize(allb, rng)
            tot_marks[v]["sel"].append((sel & True, mk_all[v], mkt_cal))
            for t, r in bets_v[v].items():
                tot_marks[v]["bets"].setdefault(t, []).extend(r)
            tot_marks[v]["bets"].setdefault("全券種", []).extend(allb)
        dk = [r for r in recs if r["kesu"]]
        ym["D"] = {"races_with_kesu": len(dk), "bets": {t: summarize([r["bets"][t] for r in dk], rng) for t in ("ワイド", "3連複")},
                   "same_bets_all_races": {t: summarize([r["bets"][t] for r in recs], rng) for t in ("ワイド", "3連複")},
                   "same_bets_no_kesu": {t: summarize([r["bets"][t] for r in recs if not r["kesu"]], rng) for t in ("ワイド", "3連複")}}
        for t in ("ワイド", "3連複"):
            tot_marks.setdefault("D", {}).setdefault(t, []).extend([r["bets"][t] for r in dk])
        marks_out["years"][y] = ym
        # --- 指示4 ---
        buy_out["years"][y] = buy(recs, per_year_recs[prev], rng, tot_buy)
        print(y, len(recs), json.dumps({v: ym[v]["bets"]["全券種"].get("roi") for v in variants}), file=sys.stderr, flush=True)
    # 3年合計
    for v in variants:
        m = {}
        for mk in MARKS:
            n = sum(int((s & (mk_arr == mk)).sum()) for s, mk_arr, _ in tot_marks[v]["sel"])
            if not n:
                continue
            cat = lambda key_: sum(float(stats(s & (mk_arr == mk), d, mc, s).get(key_, 0)) * int((s & (mk_arr == mk)).sum())  # noqa: E731
                                   for s, mk_arr, mc in tot_marks[v]["sel"]) / n
            m[mk] = {"n": n, "top3_rate": round(cat("top3_rate"), 4), "place_roi": round(cat("place_roi"), 4),
                     "place_roi_market_matched": round(cat("place_roi_market_matched"), 4), "win_rate": round(cat("win_rate"), 4)}
        marks_out["total"][v] = {"marks": m, "bets": {t: summarize(r, rng) for t, r in tot_marks[v]["bets"].items()}}
    marks_out["total"]["D"] = {t: summarize(r, rng) for t, r in tot_marks["D"].items()}
    buy_out["total"] = {k: summarize(v, rng) for k, v in tot_buy.items()}
    (OUT / "marks_v2.json").write_text(json.dumps(marks_out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    (OUT / "buy_filter.json").write_text(json.dumps(buy_out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def all_types(r, types=TYPES):
    return tuple(np.sum([r["bets"][t] for t in types], axis=0))


def buy(recs, prev_recs, rng, tot) -> dict:
    n = len(recs)
    out = {"races": n}
    cases = {
        "今（全レース・5券種20点）": [all_types(r) for r in recs],
        "1 ワイド・馬連だけ（各3点）": [all_types(r, ["ワイド", "馬連"]) for r in recs],
        "1 ワイドだけ（3点）": [r["bets"]["ワイド"] for r in recs],
        "1 馬連だけ（3点）": [r["bets"]["馬連"] for r in recs],
    }
    # 合わせた◎の勝率のしきい値：前の年で、買うレースが2割以上残る中で全券種の回収率が一番高いもの
    grid = [round(x, 2) for x in np.arange(0.10, 0.51, 0.02)]

    def roi(rs):
        a = np.array(rs, dtype=float).reshape(-1, 3)
        return a[:, 1].sum() / max(1, 100 * a[:, 0].sum())
    best = max((t for t in grid if sum(r["hon_win"] >= t for r in prev_recs) >= 0.2 * len(prev_recs)),
               key=lambda t: roi([all_types(r) for r in prev_recs if r["hon_win"] >= t]), default=grid[0])
    best_wu = max((t for t in grid if sum(r["hon_win"] >= t for r in prev_recs) >= 0.2 * len(prev_recs)),
                  key=lambda t: roi([all_types(r, ["ワイド", "馬連"]) for r in prev_recs if r["hon_win"] >= t]), default=grid[0])
    out["hon_win_threshold"] = {"全券種": best, "ワイド・馬連": best_wu}
    filters = {"◎が1番人気でない": lambda r: r["hon_not_fav"], f"合わせた◎の勝率≥{best:.2f}": lambda r: r["hon_win"] >= best,
               "消がある": lambda r: r["kesu"], "☆がいる": lambda r: r["star"]}
    for name, f in filters.items():
        cases[f"2 {name}（5券種20点）"] = [all_types(r) for r in recs if f(r)]
    filters_wu = {"◎が1番人気でない": lambda r: r["hon_not_fav"], f"合わせた◎の勝率≥{best_wu:.2f}": lambda r: r["hon_win"] >= best_wu,
                  "消がある": lambda r: r["kesu"], "☆がいる": lambda r: r["star"]}
    for name, f in filters_wu.items():
        cases[f"2 {name}（ワイド・馬連 各3点）"] = [all_types(r, ["ワイド", "馬連"]) for r in recs if f(r)]
    for k in ("ワイド◎-☆", "ワイド○-☆", "3連複◎○-☆"):
        cases[f"3 ☆：{k}"] = [r["star_bets"][k] for r in recs if k in r["star_bets"]]
    cases["3 ☆の買い目全部"] = [tuple(np.sum(list(r["star_bets"].values()), axis=0)) for r in recs if r["star_bets"]]
    for k, v in cases.items():
        key_ = re.sub(r"≥[\d.]+", "≥t", k)  # しきい値の数字は年で変わるので、合計は名前をそろえる（券種の違いは残す）
        tot.setdefault(key_, []).extend(v)
    out["cases"] = {k: summarize(v, rng, n) for k, v in cases.items()}
    return out


if __name__ == "__main__":
    main()
