"""人気馬（1〜5番人気）の「市場とのずれ」を学ぶ2段目モデルの検証（2026-12-03、依頼者の指示。検証だけ。画面・印・本番の model_*.json は変えない）.

    cd scripts/ml && python train_popular.py   # → data/ml/popular/popular_eval.json と、年ごとの2段目モデル（data/ml/popular/*.txt.gz）

- 作りは train_longshot.py・longshot_eval.py（☆の2段目）と同じ：LightGBM（P2）、木の本数は学習年の最後の年を検証にして決め（early stopping 100）、学習年すべてで学び直す
- 予測する年 2024・2025・2026。学習はその年より前（2022年〜）だけ。AI の確率も年ごとに前年までで学習した本体の予測（backtest_value.prepare）
- 入力：本体の239項目 ＋ AI の3着以内・勝率・連対率、市場の3着以内（ハービル）・勝率、log 単勝オッズ、人気、頭数（確率は logit）
- 目的：3着以内（0/1）
- 人気は確定単勝オッズの順位。同じオッズは小さいほうの順位（行の並び＝着順で決まらないように。☆の2段目は stable な並べ替えで決めている）
- A：1〜5番人気まとめて1つ。B：1番人気・2〜3番人気・4〜5番人気で3つ
- 比べるもの：市場（ハービル）・補正した市場（市場の logit だけのロジスティック回帰、前の年の全馬で当てはめ）・AI・合わせたもの（AI と市場の logit、前の年の全馬で当てはめ。backtest_value と同じ）・A・B
- 比＝確率 ÷ 補正した市場（☆・画面の目安と同じ分母。補正前のハービルは人気帯で癖があるため）。区切りは先に決めた 5つ
- 回収率の基準：同じ年の、同じ人気（1〜5番人気それぞれ）の全馬の回収率を、その区切りの馬の人気の配分で平均したもの
- 95% の範囲：その年のレースを選び直すブートストラップ（2,000回）。基準との差も同じ選び直しの中で計算する
- 確定オッズ・確定の払戻での計算。買う時点のオッズではない
- 採用の基準（結果を見る前に決めた）
  - 精度：2段目の logloss（1〜5番人気）が 3年とも 補正した市場・合わせたもの の両方より 0.0003 以上良い
  - 回収率：比 1.15以上の複勝回収率が 3年とも基準 +5pt 以上、かつ 比 0.85以下が 3年とも基準より低い
"""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import backtest_value as bv  # noqa: E402
from longshot_eval import P2, logit  # noqa: E402
from train import OUT  # noqa: E402

bv.PRED_YEARS = ["2022", "2023", "2024", "2025", "2026"]
TEST_YEARS = ["2024", "2025", "2026"]
MAX_POP = 5
B_BANDS = {"1番人気": (1, 1), "2〜3番人気": (2, 3), "4〜5番人気": (4, 5)}
# 比の区切り（先に決めた）：〜0.85（0.85 を含む）・0.85〜0.95・0.95〜1.05・1.05〜1.15・1.15〜（1.15 を含む）
BINS = [("〜0.85", -np.inf, 0.85), ("0.85〜0.95", 0.85, 0.95), ("0.95〜1.05", 0.95, 1.05), ("1.05〜1.15", 1.05, 1.15), ("1.15〜", 1.15, np.inf)]
BOOT = 2000
LL_MARGIN = 0.0003
ROI_MARGIN = 0.05
POP_DIR = OUT / "popular"


def bin_masks(r):
    return {
        "〜0.85": r <= 0.85,
        "0.85〜0.95": (r > 0.85) & (r < 0.95),
        "0.95〜1.05": (r >= 0.95) & (r < 1.05),
        "1.05〜1.15": (r >= 1.05) & (r < 1.15),
        "1.15〜": r >= 1.15,
    }


def popularity_min_rank(d) -> np.ndarray:
    pop = np.zeros(d["n"], int)
    for g in d["gs"]:
        o = d["odds"][g]
        pop[g] = 1 + (o[None, :] < o[:, None]).sum(1)
    return pop


def r4(x):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), 4)


def auc(y, s):
    return r4(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else None


def fit_stage2(X2, y, year, train_mask, last_year):
    fit, val = train_mask & (year != last_year), train_mask & (year == last_year)
    b = lgb.train(P2, lgb.Dataset(X2[fit], y[fit]), 3000, valid_sets=[lgb.Dataset(X2[val], y[val])],
                  callbacks=[lgb.early_stopping(100, verbose=False)])
    rounds = max(b.best_iteration, 50)
    return lgb.train(P2, lgb.Dataset(X2[train_mask], y[train_mask]), rounds), rounds


def save_model(m, name):
    POP_DIR.mkdir(parents=True, exist_ok=True)
    with gzip.open(POP_DIR / f"{name}.txt.gz", "wt", encoding="utf-8") as f:
        f.write(m.model_to_string())


def roi_table(ratio, pop, y, place, win, race_idx, te, rng) -> dict:
    """te：その年の1〜5番人気の行。ratio の区切りごとの成績と、人気の配分をそろえた基準."""
    races = np.unique(race_idx[te])
    n_races = len(races)
    # レースを 0..R-1 に
    pos = np.full(race_idx.max() + 1, -1)
    pos[races] = np.arange(n_races)
    ri = pos[race_idx]
    R = n_races
    # 人気ごとの全馬（基準）：レースごとの頭数・払戻
    base_cnt = np.zeros((R, MAX_POP))
    base_pp = np.zeros((R, MAX_POP))
    base_wp = np.zeros((R, MAX_POP))
    idx = np.flatnonzero(te)
    np.add.at(base_cnt, (ri[idx], pop[idx] - 1), 1)
    np.add.at(base_pp, (ri[idx], pop[idx] - 1), place[idx])
    np.add.at(base_wp, (ri[idx], pop[idx] - 1), win[idx])
    boot = rng.integers(0, R, (BOOT, R))
    bc = base_cnt[boot].sum(1)  # (BOOT, 5)
    bpp = base_pp[boot].sum(1) / np.maximum(bc, 1)
    bwp = base_wp[boot].sum(1) / np.maximum(bc, 1)
    base_place_k = base_pp.sum(0) / np.maximum(base_cnt.sum(0), 1)
    base_win_k = base_wp.sum(0) / np.maximum(base_cnt.sum(0), 1)
    out = {}
    for name, m in bin_masks(ratio).items():
        s = te & m
        k = np.flatnonzero(s)
        n = len(k)
        if n == 0:
            out[name] = {"n": 0}
            continue
        cnt = np.zeros((R, MAX_POP))
        np.add.at(cnt, (ri[k], pop[k] - 1), 1)
        pp = np.bincount(ri[k], weights=place[k], minlength=R)
        wp = np.bincount(ri[k], weights=win[k], minlength=R)
        w = cnt.sum(0)
        base_place = float((w * base_place_k).sum() / w.sum())
        base_win = float((w * base_win_k).sum() / w.sum())
        # ブートストラップ
        cb = cnt[boot].sum(1)  # (BOOT, 5)
        nb = cb.sum(1)
        roi_b = pp[boot].sum(1) / np.maximum(nb, 1)
        wroi_b = wp[boot].sum(1) / np.maximum(nb, 1)
        basep_b = (cb * bpp).sum(1) / np.maximum(nb, 1)
        basew_b = (cb * bwp).sum(1) / np.maximum(nb, 1)
        ok = nb > 0
        dp = roi_b[ok] - basep_b[ok]
        dw = wroi_b[ok] - basew_b[ok]
        roi = place[k].mean()
        out[name] = {
            "n": n, "per_race": r4(n / R), "hit": r4(y[k].mean()),
            "place_roi": r4(roi), "place_roi_95": [r4(np.percentile(roi_b[ok], 2.5)), r4(np.percentile(roi_b[ok], 97.5))],
            "place_base": r4(base_place), "place_diff": r4(roi - base_place),
            "place_diff_95": [r4(np.percentile(dp, 2.5)), r4(np.percentile(dp, 97.5))],
            "win_roi": r4(win[k].mean()), "win_roi_95": [r4(np.percentile(wroi_b[ok], 2.5)), r4(np.percentile(wroi_b[ok], 97.5))],
            "win_base": r4(base_win), "win_diff": r4(win[k].mean() - base_win),
            "win_diff_95": [r4(np.percentile(dw, 2.5)), r4(np.percentile(dw, 97.5))],
            "pop_counts": {str(i + 1): int(w[i]) for i in range(MAX_POP)},
        }
    return out


def main() -> None:
    calib = OUT / "calibration.json"
    calib_text = calib.read_text(encoding="utf-8") if calib.exists() else None
    d = bv.prepare()
    if calib_text is not None:  # prepare は calibration.json を書くので、本番のファイルを元に戻す
        calib.write_text(calib_text, encoding="utf-8")
    n, year, gs = d["n"], d["year"], d["gs"]
    pop = popularity_min_rank(d)
    y = d["is_top3"].astype(float)
    place, win = d["place_ret"] / 100.0, d["win_ret"] / 100.0
    ai, mkt = d["ai_top3"], d["mkt_top3"]
    ai_top2 = np.zeros(n)
    field = np.zeros(n)
    for g in gs:
        t = d["ptop2_raw"][g]
        ai_top2[g] = np.clip(t * min(2, len(g)) / t.sum(), 1e-4, 1 - 1e-4)
        field[g] = len(g)
    EXTRA = ["pp_ai_top3", "pp_ai_win", "pp_ai_top2", "pp_mkt_top3", "pp_mkt_win", "pp_log_odds", "pp_pop", "pp_field"]
    X2 = np.column_stack([d["X"], logit(ai), logit(d["ai_win"]), logit(ai_top2), logit(mkt), logit(d["mkt_win"]),
                          np.log(d["odds"]), pop, field])
    fav = pop <= MAX_POP
    rng = np.random.default_rng(0)
    out = {
        "note": ("1〜5番人気の2段目（検証だけ）。人気は確定単勝オッズの順位（同じオッズは小さいほう）。確定オッズ・確定の払戻での計算で、買う時点のオッズではない。"
                 "比＝確率÷補正した市場（前の年の全馬で、市場の3着以内の logit だけのロジスティック回帰）。回収率は 1.0＝100%。"
                 "基準＝同じ年・同じ人気の全馬の回収率を、区切りの馬の人気の配分で平均したもの。95%はレースを選び直すブートストラップ"),
        "extra_features": EXTRA, "bins": [b[0] for b in BINS], "years": {},
        "criteria": {"logloss": f"A か B の logloss が 3年とも 補正した市場・合わせたもの より {LL_MARGIN} 以上小さい",
                     "roi": f"比 1.15〜 の複勝回収率が 3年とも基準 +{ROI_MARGIN} 以上、かつ 比 〜0.85 が 3年とも基準より低い"},
    }
    for ty in TEST_YEARS:
        prev = str(int(ty) - 1)
        tr_years = [x for x in bv.PRED_YEARS if x < ty]
        tr, te = np.isin(year, tr_years), year == ty
        mp = year == prev
        # 合わせたもの・補正した市場（前の年の全馬で当てはめ。backtest_value と同じ）
        lr = LogisticRegression(C=1e6, max_iter=1000).fit(np.column_stack([logit(ai[mp]), logit(mkt[mp])]), y[mp])
        comb = lr.predict_proba(np.column_stack([logit(ai), logit(mkt)]))[:, 1]
        lr_m = LogisticRegression(C=1e6, max_iter=1000).fit(logit(mkt[mp])[:, None], y[mp])
        mcal = lr_m.predict_proba(logit(mkt)[:, None])[:, 1]
        # 2段目 A
        sA = np.full(n, np.nan)
        mA, rA = fit_stage2(X2, y, year, tr & fav, prev)
        sA[te & fav] = mA.predict(X2[te & fav])
        save_model(mA, f"A_{ty}")
        # 2段目 B
        sB = np.full(n, np.nan)
        rB = {}
        for bname, (lo, hi) in B_BANDS.items():
            bm = (pop >= lo) & (pop <= hi)
            m, r = fit_stage2(X2, y, year, tr & bm, prev)
            sB[te & bm] = m.predict(X2[te & bm])
            rB[bname] = r
            save_model(m, f"B_{ty}_{lo}-{hi}")
        e = te & fav
        scores = {"市場": mkt, "補正した市場": mcal, "AI": ai, "合わせたもの": comb, "2段目A": sA, "2段目B": sB}
        res = {"races": int(len(np.unique(d["race_idx"][e]))), "runners": int(e.sum()), "actual": r4(y[e].mean()),
               "rounds": {"A": rA, "B": rB},
               "combined_coef": {"ai": r4(lr.coef_[0][0]), "market": r4(lr.coef_[0][1]), "intercept": r4(lr.intercept_[0])},
               "logloss": {k: round(float(log_loss(y[e], np.clip(v[e], 1e-6, 1 - 1e-6))), 5) for k, v in scores.items()},
               "auc": {k: auc(y[e], v[e]) for k, v in scores.items()},
               "by_band": {}, "by_pop": {}, "roi": {}}
        for bname, (lo, hi) in B_BANDS.items():
            s = e & (pop >= lo) & (pop <= hi)
            res["by_band"][bname] = {"n": int(s.sum()),
                                     "logloss": {k: round(float(log_loss(y[s], np.clip(v[s], 1e-6, 1 - 1e-6))), 5) for k, v in scores.items()},
                                     "auc": {k: auc(y[s], v[s]) for k, v in scores.items()}}
        for p in range(1, MAX_POP + 1):
            s = e & (pop == p)
            res["by_pop"][str(p)] = {"n": int(s.sum()), "actual": r4(y[s].mean()), **{k: r4(v[s].mean()) for k, v in scores.items()},
                                     "place_roi_all": r4(place[s].mean()), "win_roi_all": r4(win[s].mean())}
        for k, v in (("2段目A÷補正した市場", sA), ("2段目B÷補正した市場", sB), ("合わせたもの÷補正した市場", comb)):
            res["roi"][k] = roi_table(v / mcal, pop, y, place, win, d["race_idx"], e, rng)
        out["years"][ty] = res
        print(ty, json.dumps({"logloss": res["logloss"], "auc": res["auc"]}, ensure_ascii=False), file=sys.stderr, flush=True)
        POP_DIR.mkdir(parents=True, exist_ok=True)
        (POP_DIR / "popular_eval.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    # 3年合わせた区切りの成績（基準は年ごと・人気ごとの全馬の回収率を、区切りの馬の年×人気の配分で平均）
    pooled = {}
    for k in ("2段目A÷補正した市場", "2段目B÷補正した市場", "合わせたもの÷補正した市場"):
        pk = {}
        for bname in [b[0] for b in BINS]:
            n_tot = sum(out["years"][ty]["roi"][k][bname]["n"] for ty in TEST_YEARS)
            if n_tot == 0:
                pk[bname] = {"n": 0}
                continue
            def wavg(f):
                return sum(out["years"][ty]["roi"][k][bname][f] * out["years"][ty]["roi"][k][bname]["n"] for ty in TEST_YEARS
                           if out["years"][ty]["roi"][k][bname]["n"]) / n_tot
            pk[bname] = {"n": n_tot, "hit": r4(wavg("hit")), "place_roi": r4(wavg("place_roi")), "place_base": r4(wavg("place_base")),
                         "win_roi": r4(wavg("win_roi")), "win_base": r4(wavg("win_base")),
                         "place_diff_years_positive": sum(1 for ty in TEST_YEARS if (out["years"][ty]["roi"][k][bname].get("place_diff") or 0) > 0)}
        pooled[k] = pk
    out["pooled_3years"] = pooled

    # 採用の基準
    verdict = {}
    for name in ("2段目A", "2段目B"):
        ll_ok = all(out["years"][ty]["logloss"][name] <= min(out["years"][ty]["logloss"]["補正した市場"], out["years"][ty]["logloss"]["合わせたもの"]) - LL_MARGIN
                    for ty in TEST_YEARS)
        rk = f"{name}÷補正した市場"
        hi_ok = all((out["years"][ty]["roi"][rk]["1.15〜"].get("n", 0) > 0) and out["years"][ty]["roi"][rk]["1.15〜"]["place_diff"] >= ROI_MARGIN
                    for ty in TEST_YEARS)
        lo_ok = all((out["years"][ty]["roi"][rk]["〜0.85"].get("n", 0) > 0) and out["years"][ty]["roi"][rk]["〜0.85"]["place_diff"] < 0
                    for ty in TEST_YEARS)
        verdict[name] = {"logloss_ok": ll_ok, "roi_high_ok": hi_ok, "roi_low_ok": lo_ok, "usable": ll_ok and hi_ok and lo_ok}
    out["verdict"] = verdict
    (POP_DIR / "popular_eval.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(verdict, ensure_ascii=False), file=sys.stderr)


if __name__ == "__main__":
    main()
