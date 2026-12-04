"""取っておいたレース（2026-11-21 以降）での確かめと、2024〜2026年の比較の seed 3本の平均でのやり直し（2026-12-04、依頼者の指示。検証だけ）.

    cd scripts/ml && python holdout_check.py fit 今|noRL|noJL|none 1|2|3   # 1本分 → data/ml/holdout/fit_<形>_s<seed>.json・.npz
    cd scripts/ml && python holdout_check.py nar                            # 地方の交流重賞の走（足す／足さない）→ data/ml/holdout/nar.json
    cd scripts/ml && python holdout_check.py report                         # まとめ → data/ml/holdout/report.json

形（今の本番 239項目から列を外すだけ）
- 今：239項目／noRL：出走レースレベル（RL_FEATURES 12列）なし／noJL：騎手×系統（JK3_FEATURES・LINE_FEATURES 13列）なし／none：両方なし

fit（1つの形・1つの seed）
- 2024〜2026年：前年までで学習して各年を予測（tune_params.evaluate と同じ。木の本数は前年を検証にして決める。2026-11-21 以降は使わない）
- 取っておいたレース用のモデル：2026-11-20 までの全部で学習。木の本数は 2026年の予測と同じ（2024年までで学び 2025年で決めた本数）。
  本番の train.py と同じ決め方（評価する期間を本数の決定に使わない）。今の形だけ勝率のモデルも作る（印に使う）
- seed は PARAMS の seed だけを変える（本番は 42）

report
- 本体：取っておいたレースの全平地（障害は学習データにない）と、新馬を除く分。3着以内の logloss（合計3にそろえた後）・AUC・
  上位3頭の3着内率（人気順と並べる）・1位の勝率（1番人気と並べる）。確率は seed 3本の平均（確率で平均）
- 市場と合わせた確率：係数・メリハリの補正 T・☆の2段目は、本番と同じ形を 2026-11-20 までで当てはめる
  （本番の value_combine.json・calibration.json・model_longshot.json は 2026年の全部を使うので、そのままだと取っておいたレースが入る）
- 印（▲は B）ごとの成績、確率順の買い目（印の馬から、合わせた3着以内確率に合う強さ（ハービル）で ワイド3・馬連3・馬単3・3連複5・3連単6）、
  ☆の買い目（ワイド◎-☆・○-☆・3連複◎○-☆）。確定オッズ・確定の払戻（買う時点のオッズではない）
- 95% の範囲：レースを選び直すブートストラップ（2,000回）。差は同じ選び直しの中で
- 2024〜2026年：形どうしの差を、seed 3本の平均どうし・1本ずつ（seed 1〜3）で。前の1本どうしの比較（race_level・jockey_line）と並べる
- 注意：基準タイム・クラスの中央値などの全期間から作る定数には、取っておいたレースも入っている（ラベルは使わない。前からある限界）
"""

from __future__ import annotations

import gzip
import itertools
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
from sklearn.metrics import log_loss, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import features  # noqa: E402
from train import OUT, PARAMS  # noqa: E402
from tune_params import CACHE, HOLDOUT, normalize_sum  # noqa: E402

DIR = OUT / "holdout"
YEARS = ["2024", "2025", "2026"]
SEEDS = [1, 2, 3]
DROP = {"今": [], "noRL": features.RL_FEATURES, "noJL": features.JK3_FEATURES + features.LINE_FEATURES,
        "none": features.RL_FEATURES + features.JK3_FEATURES + features.LINE_FEATURES}
BOOT = 2000


def load_npz():
    d = np.load(CACHE / "dataset.npz")
    names = list(d["features"])
    assert names == features.FEATURES, "dataset.npz の列が features.FEATURES と違う"
    date = d["date"].astype(str)
    return d["X"], d["label"].astype(float), d["finish"], date, d["race_id"].astype(str), d["popularity"]


def cols(variant: str) -> np.ndarray:
    drop = set(DROP[variant])
    return np.array([i for i, f in enumerate(features.FEATURES) if f not in drop])


def train_rounds(params, X, y, fit, val) -> int:
    dfit = lgb.Dataset(X[fit], y[fit])
    b = lgb.train(params, dfit, 6000, valid_sets=[lgb.Dataset(X[val], y[val], reference=dfit)],
                  callbacks=[lgb.early_stopping(100, verbose=False)])
    return max(b.best_iteration, 50)


# ---------------- fit ----------------
def fit(variant: str, seed: int) -> None:
    X, y, finish, date, race_id, pop = load_npz()
    X = X[:, cols(variant)]
    year = np.array([s[:4] for s in date])
    pre = date < HOLDOUT
    hold = ~pre
    params = dict(PARAMS, seed=seed)
    res = {"variant": variant, "seed": seed, "n_features": int(X.shape[1]), "years": {}}
    pred = np.full(len(y), np.nan, np.float32)
    rounds26 = None
    for ty in YEARS:
        vy = str(int(ty) - 1)
        r = train_rounds(params, X, y, pre & (year < vy), pre & (year == vy))
        m = lgb.train(params, lgb.Dataset(X[pre & (year < ty)], y[pre & (year < ty)]), r)
        te = pre & (year == ty)
        pred[te] = m.predict(X[te])
        res["years"][ty] = {"rounds": r}
        if ty == "2026":
            rounds26 = r
        print(variant, seed, ty, r, file=sys.stderr, flush=True)
    # 取っておいたレース用
    out = {"pred": pred}
    m = lgb.train(params, lgb.Dataset(X[pre], y[pre]), rounds26)
    out["hold_top3"] = m.predict(X[hold]).astype(np.float32)
    res["holdout_rounds"] = {"top3": rounds26}
    DIR.mkdir(parents=True, exist_ok=True)
    if variant == "今":
        with gzip.open(DIR / f"model_top3_s{seed}.txt.gz", "wt", encoding="utf-8") as f:
            f.write(m.model_to_string())
        yw = (finish == 1).astype(float)
        rw = train_rounds(params, X, yw, pre & (year < "2025"), pre & (year == "2025"))
        mw = lgb.train(params, lgb.Dataset(X[pre], yw[pre]), rw)
        out["hold_win"] = mw.predict(X[hold]).astype(np.float32)
        res["holdout_rounds"]["win"] = rw
    np.savez_compressed(DIR / f"fit_{variant}_s{seed}.npz", **out)
    (DIR / f"fit_{variant}_s{seed}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


# ---------------- 共通 ----------------
def race_groups(race_id):
    order = np.argsort(race_id, kind="stable")
    return np.split(order, np.flatnonzero(race_id[order][1:] != race_id[order][:-1]) + 1)


def per_race_stats(gs, y, finish, p, pop):
    """レースごとの (logloss の和, 頭数, AI上位3頭の3着以内の数, 人気上位3頭の3着以内の数, AI1位の勝ち, 1番人気の勝ち)."""
    out = np.zeros((len(gs), 6))
    pc = np.clip(p, 1e-6, 1 - 1e-6)
    ll = -(y * np.log(pc) + (1 - y) * np.log(1 - pc))
    for k, g in enumerate(gs):
        a = g[np.argsort(-p[g], kind="stable")]
        b = g[np.argsort(pop[g], kind="stable")]
        out[k] = (ll[g].sum(), len(g), y[a[:3]].sum(), y[b[:3]].sum(), finish[a[0]] == 1, finish[b[0]] == 1)
    return out


def ci(vals) -> list[float]:
    return [round(float(np.nanpercentile(vals, 2.5)), 5), round(float(np.nanpercentile(vals, 97.5)), 5)]


def boot_idx(n, rng):
    return rng.integers(0, n, (BOOT, n))


def model_metrics(gs, y, finish, p, pop, B=None) -> dict:
    """p は合計3にそろえた後の確率."""
    s = per_race_stats(gs, y, finish, p, pop)
    idx = np.concatenate(gs)
    out = {"races": len(gs), "runners": int(s[:, 1].sum()),
           "logloss": round(float(s[:, 0].sum() / s[:, 1].sum()), 5),
           "auc": round(float(roc_auc_score(y[idx], p[idx])), 5),
           "top3_hit": round(float(s[:, 2].sum() / (3 * len(gs))), 4), "top3_hit_pop": round(float(s[:, 3].sum() / (3 * len(gs))), 4),
           "top1_win": round(float(s[:, 4].mean()), 4), "top1_win_pop": round(float(s[:, 5].mean()), 4)}
    if B is not None:
        bs = s[B]  # (BOOT, races, 6)
        out["logloss_95"] = ci(bs[:, :, 0].sum(1) / bs[:, :, 1].sum(1))
        out["top3_hit_95"] = ci(bs[:, :, 2].sum(1) / (3 * len(gs)))
        out["top3_hit_minus_pop"] = round(out["top3_hit"] - out["top3_hit_pop"], 4)
        out["top3_hit_minus_pop_95"] = ci((bs[:, :, 2] - bs[:, :, 3]).sum(1) / (3 * len(gs)))
        out["top1_win_minus_pop"] = round(out["top1_win"] - out["top1_win_pop"], 4)
        out["top1_win_minus_pop_95"] = ci((bs[:, :, 4] - bs[:, :, 5]).mean(1))
    return out


def diff_metrics(gs, y, finish, pa, pb, pop, B) -> dict:
    """a − b（logloss・上位3頭の3着内率）と 95%."""
    sa, sb = per_race_stats(gs, y, finish, pa, pop), per_race_stats(gs, y, finish, pb, pop)
    n = sa[:, 1].sum()
    d_ll = (sa[:, 0].sum() - sb[:, 0].sum()) / n
    d_hit = (sa[:, 2].sum() - sb[:, 2].sum()) / (3 * len(gs))
    ba, bb = sa[B], sb[B]
    idx = np.concatenate(gs)
    return {"logloss_diff": round(float(d_ll), 5), "logloss_diff_95": ci((ba[:, :, 0].sum(1) - bb[:, :, 0].sum(1)) / ba[:, :, 1].sum(1)),
            "auc_diff": round(float(roc_auc_score(y[idx], pa[idx]) - roc_auc_score(y[idx], pb[idx])), 5),
            "top3_hit_diff": round(float(d_hit), 4), "top3_hit_diff_95": ci((ba[:, :, 2].sum(1) - bb[:, :, 2].sum(1)) / (3 * len(gs)))}


def norm3(race_id, p):
    return normalize_sum(race_id, np.clip(p, 1e-6, 1 - 1e-6), 3.0)


def verdict(d: dict, key="logloss_diff") -> str:
    lo, hi = d[key + "_95"]
    if lo > 0:
        return "悪い（95%の範囲が0より上）"
    if hi < 0:
        return "良い（95%の範囲が0より下）"
    return "分からない（95%の範囲が0をまたぐ）"


# ---------------- report ----------------
def load_fits():
    fits = {}
    for v in DROP:
        for s in SEEDS:
            p = DIR / f"fit_{v}_s{s}.npz"
            if p.exists():
                z = np.load(p)
                fits[(v, s)] = {k: z[k].astype(np.float64) for k in z.files}
    return fits


def years_compare(fits, y, finish, date, race_id, pop, rng) -> dict:
    """2024〜2026年：形どうしの差（今 − 外した形）。seed 3本の平均・1本ずつ."""
    out = {}
    year = np.array([s[:4] for s in date])
    old = {}
    for name, base_f, with_f in (("出走レースレベル", "race_level/今.json", "race_level/Aw+Bw+C.json"),
                                 ("騎手×系統", "jockey_line/今.json", "jockey_line/C.json")):
        try:
            a = json.loads((OUT / with_f).read_text(encoding="utf-8"))["result"]
            b = json.loads((OUT / base_f).read_text(encoding="utf-8"))["result"]
            old[name] = {ty: {"logloss_diff": round(a[ty]["logloss_sum3"] - b[ty]["logloss_sum3"], 5),
                              "auc_diff": round(a[ty]["auc"] - b[ty]["auc"], 5),
                              "top3_hit_diff": round(a[ty]["top3_hit"] - b[ty]["top3_hit"], 4)} for ty in YEARS}
        except (FileNotFoundError, KeyError):
            pass
    pairs = {"出走レースレベル": ("今", "noRL"), "騎手×系統": ("今", "noJL"), "両方": ("今", "none"),
             "出走レースレベル（騎手×系統なしの上で）": ("noJL", "none"), "騎手×系統（出走レースレベルなしの上で）": ("noRL", "none")}
    level = {}
    for ty in YEARS:
        te = (year == ty) & (date < HOLDOUT)
        idx = np.flatnonzero(te)
        gs = [idx[g] for g in race_groups(race_id[te])]
        B = boot_idx(len(gs), rng)
        level[ty] = {}
        avg = {}
        for v in DROP:
            ps = [fits[(v, s)]["pred"] for s in SEEDS if (v, s) in fits]
            if len(ps) == len(SEEDS):
                avg[v] = norm3(race_id, np.mean(ps, axis=0))
                level[ty][v] = model_metrics(gs, y, finish, avg[v], pop)
                level[ty][v]["single_logloss"] = [model_metrics(gs, y, finish, norm3(race_id, p), pop)["logloss"] for p in ps]
        for name, (a, b) in pairs.items():
            if a not in avg or b not in avg:
                continue
            r = {"avg3": diff_metrics(gs, y, finish, avg[a], avg[b], pop, B)}
            r["avg3"]["verdict"] = verdict(r["avg3"])
            r["single"] = {f"seed{s}": diff_metrics(gs, y, finish, norm3(race_id, fits[(a, s)]["pred"]), norm3(race_id, fits[(b, s)]["pred"]), pop, B)
                           for s in SEEDS}
            out.setdefault(name, {})[ty] = r
    for name in out:
        out[name]["summary"] = {
            "avg3_logloss_better_years": sum(out[name][ty]["avg3"]["logloss_diff"] < 0 for ty in YEARS),
            "single_logloss_better_years": {f"seed{s}": sum(out[name][ty]["single"][f"seed{s}"]["logloss_diff"] < 0 for ty in YEARS) for s in SEEDS},
            "avg3_logloss_diff_mean": round(float(np.mean([out[name][ty]["avg3"]["logloss_diff"] for ty in YEARS])), 5)}
        if name in old:
            out[name]["old_single_run"] = old[name]
            out[name]["summary"]["old_single_logloss_better_years"] = sum(old[name][ty]["logloss_diff"] < 0 for ty in YEARS)
    return {"by_variant": level, "diffs": out}


def report() -> None:
    import backtest_value as bv  # noqa: PLC0415
    from backtest_bets2 import invert_strength, load_classes, top3_from_strength  # noqa: PLC0415
    from backtest_mark_bets import FIXED_N, TYPES, USE, key, load_payouts  # noqa: PLC0415
    from backtest_marks import MARKS, assign  # noqa: PLC0415
    from backtest_value import benter, fit_benter, fit_temperature, apply_temperature  # noqa: PLC0415
    from sklearn.linear_model import LogisticRegression  # noqa: PLC0415
    from star_combos import tickets  # noqa: PLC0415
    from train_longshot import MIN_POP, THRESHOLD, fit_market_cal, fit_stage2, popularity, stage2_matrix  # noqa: PLC0415

    rng = np.random.default_rng(0)
    fits = load_fits()
    Xn, y, finish, date, race_id, pop_off = load_npz()
    out = {"note": "取っておいたレース（2026-11-21 以降）での確かめ。確率は seed 1〜3 の平均。logloss は合計3にそろえた後。"
                   "95% はレースを選び直すブートストラップ（2,000回）。確定オッズ・確定の払戻（買う時点のオッズではない）",
           "holdout_from": HOLDOUT, "fits": sorted(f"{v}_s{s}" for v, s in fits)}
    out["years_2024_2026"] = years_compare(fits, y, finish, date, race_id, pop_off, rng)
    (DIR / "report.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("2024〜2026 済み", file=sys.stderr, flush=True)

    # ---- 取っておいたレース：本番の流れ（オッズ・印・買い目）----
    bv.PRED_YEARS = ["2022", "2023", "2024", "2025", "2026"]
    cal_path = OUT / "calibration.json"
    cal_text = cal_path.read_text(encoding="utf-8")
    d = bv.prepare()
    cal_path.write_text(cal_text, encoding="utf-8")  # prepare が書き換えるので戻す（本番のファイルは変えない）
    hold_npz = np.flatnonzero(date >= HOLDOUT)
    keyn = {(race_id[i], Xn[i].tobytes()): k for k, i in enumerate(hold_npz)}
    dyear, n = d["year"], d["n"]
    hold_set = set(race_id[hold_npz].tolist())
    dhold = np.array([str(r) in hold_set for r in d["race_id"]])
    pos = np.full(n, -1)
    for i in np.flatnonzero(dhold):
        pos[i] = keyn.get((str(d["race_id"][i]), np.asarray(d["X"][i], dtype=Xn.dtype).tobytes()), -1)
    assert (pos[dhold] >= 0).all(), f"取っておいたレースの行が dataset.npz と合わない: {(pos[dhold] < 0).sum()}"
    pre26 = (dyear == "2026") & ~dhold
    out["rows"] = {"holdout_rows_with_odds": int(dhold.sum()), "holdout_races_with_odds": int(len({str(r) for r in d["race_id"][dhold]})),
                   "holdout_rows_in_dataset": int(len(hold_npz)), "holdout_races_in_dataset": int(len(set(race_id[hold_npz])))}

    def hold_avg(v, k):
        ps = [fits[(v, s)][k] for s in SEEDS if (v, s) in fits and k in fits[(v, s)]]
        assert len(ps) == len(SEEDS), f"{v} {k} の seed が足りない"
        return np.mean(ps, axis=0)

    # T（メリハリの補正）：2026-11-20 までの 2026年の行（2025年までで学習したモデルの予測）で決める。本番の calibration.json と同じ決め方
    logit = lambda p: np.log(np.clip(p, 1e-9, 1 - 1e-9) / (1 - np.clip(p, 1e-9, 1 - 1e-9)))  # noqa: E731
    T = {}
    for k, raw_key, tgt, lab in (("top3", "ptop3_raw", 3.0, d["is_top3"]), ("win", "pwin_raw", 1.0, d["is_win"])):
        T26 = bv.TEMPS[k]["2026"]
        raw = 1 / (1 + np.exp(-logit(d[raw_key][pre26]) / T26))  # prepare が掛けた T を外す
        T[k] = fit_temperature(raw, lab[pre26].astype(float), d["race_id"][pre26], tgt)
    out["temperature_fit_pre_holdout"] = T
    ai_top3, ai_win = d["ai_top3"].copy(), d["ai_win"].copy()
    raw_top3 = np.zeros(n)
    raw_top3[dhold] = hold_avg("今", "hold_top3")[pos[dhold]]
    raw_win = np.zeros(n)
    raw_win[dhold] = hold_avg("今", "hold_win")[pos[dhold]]
    gs = d["gs"]
    hgs = [g for g in gs if dhold[g[0]]]
    for g in hgs:
        t = apply_temperature(raw_top3[g], T["top3"])
        ai_top3[g] = np.clip(t * min(3, len(g)) / t.sum(), 1e-4, 1 - 1e-4)
        w = apply_temperature(raw_win[g], T["win"])
        ai_win[g] = w / w.sum()
    la = np.log(np.clip(ai_win, 1e-6, 1))
    lm = d["lm"]
    pop = popularity(d)
    y3 = d["is_top3"].astype(float)
    classes = load_classes(["2026"])
    pay = load_payouts(["2026"])

    # 合わせる係数（2026-11-20 までの 2026年）
    gp = [g for g in gs if pre26[g[0]]]
    a_, b_ = fit_benter(gp, d["la"], lm, d["is_win"])
    cw = benter(gs, la, lm, a_, b_, n)
    Xc = np.column_stack([logit(d["ai_top3"]), logit(d["mkt_top3"])])
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(Xc[pre26], d["is_top3"][pre26])
    comb3 = lr.predict_proba(np.column_stack([logit(ai_top3), logit(d["mkt_top3"])]))[:, 1]
    lr_m = LogisticRegression(C=1e6, max_iter=1000).fit(logit(d["mkt_top3"][pre26])[:, None], d["is_top3"][pre26])
    mcal = lr_m.predict_proba(logit(d["mkt_top3"])[:, None])[:, 1]
    ratio = comb3 / mcal
    out["combine_fit_pre_holdout"] = {"win": [float(a_), float(b_)], "top3": {"ai": float(lr.coef_[0][0]), "market": float(lr.coef_[0][1]),
                                                                              "intercept": float(lr.intercept_[0])}}
    # ☆の2段目（本番の train_longshot.py と同じ：2022〜2026-11-20 の6番人気以下、木の本数は 2026年（11-20 まで）で決める）
    dd = dict(d, ai_top3=ai_top3, ai_win=ai_win)
    X2 = stage2_matrix(dd, pop)
    X2_train = stage2_matrix(d, pop)  # 学習の行は prepare の予測（本番と同じ）
    tr = np.isin(dyear, bv.PRED_YEARS) & ~dhold & (pop >= MIN_POP)
    m2, r2 = fit_stage2(X2_train, y3, dyear, tr, "2026")
    mc2 = fit_market_cal(d["mkt_top3"], y3, np.isin(dyear, bv.PRED_YEARS) & ~dhold)
    star = np.zeros(n)
    star[dhold] = m2.predict(X2[dhold]) / mc2.predict_proba(logit(d["mkt_top3"][dhold])[:, None])[:, 1]
    out["stage2_rounds"] = r2

    def combo_probs(s, horses, t):
        _, p12, p123 = top3_from_strength(s, 1.0, 1.0)
        hs = sorted(horses)
        if t == "馬連":
            return {(i, j): p12[i, j] + p12[j, i] for i, j in itertools.combinations(hs, 2)}
        if t == "馬単":
            return {(i, j): p12[i, j] for i, j in itertools.permutations(hs, 2)}
        if t == "3連単":
            return {(i, j, k): p123[i, j, k] for i, j, k in itertools.permutations(hs, 3)}
        tri = sum(p123.transpose(q) for q in itertools.permutations(range(3)))
        if t == "3連複":
            return {c: tri[c] for c in itertools.combinations(hs, 3)}
        nn = len(s)
        return {(i, j): float(sum(tri[tuple(sorted((i, j, k)))] for k in range(nn) if k not in (i, j))) for i, j in itertools.combinations(hs, 2)}

    STAR = ["ワイド◎-☆", "ワイド○-☆", "3連複◎○-☆（1点）"]
    races = []
    for g in hgs:
        rid = str(d["race_id"][g[0]])
        if rid not in pay or not (d["umaban"][g] > 0).all():
            continue
        mark = assign(g, ai_win, ai_top3, cw * d["odds"], ratio, pop, "B", star)
        nums = [int(x) for x in d["umaban"][g]]
        marked = [i for i, m in enumerate(mark) if m in USE]
        rec = {"rid": rid, "g": g, "mark": mark, "shinba": classes.get(rid) == "新馬", "bets": {}, "star": {}}
        if len(marked) >= 3:
            s = invert_strength(normalize_sum(np.zeros(len(g)), comb3[g], 3.0), 1.0, 1.0)
            for t in TYPES:
                pr = combo_probs(s, marked, t)
                cs = sorted(pr, key=lambda c: -pr[c])[:FIXED_N[t]]
                rets = [pay[rid].get(t, {}).get(key(t, [nums[i] for i in c]), 0.0) for c in cs]
                rec["bets"][t] = (100.0 * len(cs), float(sum(rets)))
        by: dict[str, list[int]] = {}
        for i, m in enumerate(mark):
            by.setdefault(m, []).append(nums[i])
        for name in STAR:
            st_ = [0.0, 0.0]
            for i, m in enumerate(mark):
                if m != "☆":
                    continue
                tt, combos = tickets(by, nums[i])[name]
                st_[0] += 100.0 * len(combos)
                st_[1] += float(sum(pay[rid].get(tt, {}).get(key(tt, c), 0) for c in combos))
            rec["star"][name] = tuple(st_)
        races.append(rec)

    def marks_table(sel_races):
        res = {}
        for m in MARKS:
            idx = [g[i] for r in sel_races for g in [r["g"]] for i, x in enumerate(r["mark"]) if x == m]
            idx = np.array(idx, int)
            if not len(idx):
                res[m] = {"n": 0}
                continue
            res[m] = {"n": int(len(idx)), "win_rate": round(float(d["is_win"][idx].mean()), 4), "top3_rate": round(float(d["is_top3"][idx].mean()), 4),
                      "win_roi": round(float(d["win_ret"][idx].sum() / (100 * len(idx))), 4),
                      "place_roi": round(float(d["place_ret"][idx].sum() / (100 * len(idx))), 4),
                      "market_top3_mean": round(float(mcal[idx].mean()), 4)}
        return res

    def bets_table(sel_races):
        R = len(sel_races)
        B = boot_idx(R, rng) if R else None
        res = {}
        for t in TYPES + ["全券種"]:
            if t == "全券種":
                a = np.array([[sum(r["bets"][u][0] for u in TYPES if u in r["bets"]), sum(r["bets"][u][1] for u in TYPES if u in r["bets"])]
                              for r in sel_races])
                hit = np.array([any(r["bets"][u][1] > 0 for u in r["bets"]) for r in sel_races])
            else:
                a = np.array([r["bets"].get(t, (0.0, 0.0)) for r in sel_races])
                hit = a[:, 1] > 0
            m = a[:, 0] > 0
            res[t] = {"races": int(m.sum()), "hit_rate": round(float(hit[m].mean()), 4) if m.any() else None,
                      "roi": round(float(a[:, 1].sum() / a[:, 0].sum()), 4) if a[:, 0].sum() else None,
                      "roi_95": ci(a[B, 1].sum(1) / np.maximum(a[B, 0].sum(1), 1)) if R else None}
        for name in STAR:
            a = np.array([r["star"][name] for r in sel_races])
            res[name] = {"races_bet": int((a[:, 0] > 0).sum()), "points": int(a[:, 0].sum() / 100), "hits_races": int((a[:, 1] > 0).sum()),
                         "roi": round(float(a[:, 1].sum() / a[:, 0].sum()), 4) if a[:, 0].sum() else None,
                         "roi_95": ci(a[B, 1].sum(1) / np.maximum(a[B, 0].sum(1), 1)) if R and a[:, 0].sum() else None}
        return res

    # 本体の精度（取っておいたレースの全部の行。オッズのないレースも含む）
    hy = y[hold_npz]
    hf = finish[hold_npz]
    hrid = race_id[hold_npz]
    hpop = pop_off[hold_npz]
    cls_h = np.array([classes.get(r) == "新馬" for r in hrid])
    loc_gs_all = race_groups(hrid)
    P = {v: norm3(hrid, hold_avg(v, "hold_top3")) for v in DROP if all((v, s) in fits for s in SEEDS)}
    single = {s: norm3(hrid, fits[("今", s)]["hold_top3"]) for s in SEEDS if ("今", s) in fits}
    hold = {}
    for part, keep in (("全体", lambda g: True), ("新馬を除く", lambda g: not cls_h[g[0]])):
        gsp = [g for g in loc_gs_all if keep(g)]
        B = boot_idx(len(gsp), rng)
        h = {"model": model_metrics(gsp, hy, hf, P["今"], hpop, B)}
        h["model"]["single_seed_logloss"] = [model_metrics(gsp, hy, hf, single[s], hpop)["logloss"] for s in single]
        h["model"]["single_seed_top3_hit"] = [model_metrics(gsp, hy, hf, single[s], hpop)["top3_hit"] for s in single]
        h["variants"] = {}
        for v, (a, b) in {"出走レースレベル": ("今", "noRL"), "騎手×系統": ("今", "noJL"), "両方": ("今", "none")}.items():
            if b in P:
                dm = diff_metrics(gsp, hy, hf, P[a], P[b], hpop, B)
                dm["verdict"] = verdict(dm)
                dm["top3_hit_verdict"] = verdict(dm, "top3_hit_diff").replace("悪い", "高い").replace("良い", "低い")
                h["variants"][v] = dm
        hold[part] = h

    # 市場と合わせた確率（オッズのある行）
    for part, keep in (("全体", lambda r: True), ("新馬を除く", lambda r: not (classes.get(r) == "新馬"))):
        gsp = [g for g in hgs if keep(str(d["race_id"][g[0]]))]
        B = boot_idx(len(gsp), rng)
        yy = d["is_top3"].astype(float)
        ai_n = np.zeros(n)
        for g in gsp:
            ai_n[g] = normalize_sum(np.zeros(len(g)), np.clip(ai_top3[g], 1e-6, 1 - 1e-6), 3.0)
        comb_n, mkt_n = np.zeros(n), np.zeros(n)
        for g in gsp:
            comb_n[g] = normalize_sum(np.zeros(len(g)), np.clip(comb3[g], 1e-6, 1 - 1e-6), 3.0)
            mkt_n[g] = normalize_sum(np.zeros(len(g)), np.clip(mcal[g], 1e-6, 1 - 1e-6), 3.0)

        def llr(p):
            pc = np.clip(p, 1e-6, 1 - 1e-6)
            ll = -(yy * np.log(pc) + (1 - yy) * np.log(1 - pc))
            return np.array([[ll[g].sum(), len(g)] for g in gsp])

        L = {k: llr(p) for k, p in (("ai", ai_n), ("market_calibrated", mkt_n), ("combined", comb_n))}
        m = {"races": len(gsp), "logloss": {k: round(float(v[:, 0].sum() / v[:, 1].sum()), 5) for k, v in L.items()}}
        for a, b in (("ai", "market_calibrated"), ("combined", "market_calibrated"), ("combined", "ai")):
            dv = (L[a][B, 0].sum(1) - L[b][B, 0].sum(1)) / L[a][B, 1].sum(1)
            dd_ = {"diff": round(m["logloss"][a] - m["logloss"][b], 5), "diff_95": ci(dv)}
            dd_["verdict"] = verdict({"x_95": dd_["diff_95"]}, "x")
            m[f"{a}_minus_{b}"] = dd_
        hold[part]["market"] = m
        sel = [r for r in races if keep(r["rid"])]
        hold[part]["marks"] = marks_table(sel)
        hold[part]["bets"] = bets_table(sel)
    out["holdout"] = hold
    (DIR / "report.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v["model"] for k, v in hold.items()}, ensure_ascii=False), file=sys.stderr)


# ---------------- 地方の交流重賞 ----------------
def nar() -> None:
    import check_jra_day  # noqa: PLC0415
    from train import DATA, TRAIN_FROM  # noqa: PLC0415
    from check_jra_day import nar_runs  # noqa: PLC0415

    root = Path(__file__).resolve().parents[2]
    hist = json.loads((root / "data/nar/histories.json").read_text(encoding="utf-8"))
    check_jra_day._NAR_ENRICH = check_jra_day.nar_enrich()  # 今の main と同じ（見積もりあり）
    by_name: dict[str, str] = {}
    for hid, v in hist.items():
        by_name.setdefault(features.clean_horse_name(v["name"]), hid)
    runs = {name: rr for name, hid in by_name.items() if (rr := nar_runs(hist[hid]["rows"], hid))}
    first = {name: min(r["date"] for r in rr) for name, rr in runs.items()}
    races = {r["race_id"]: r for r in features.load_races(DATA) if r["date"] >= HOLDOUT}
    target_races = {rid for rid, r in races.items() if any(first.get(h["horse"], "9999") < r["date"] for h in r["runners"])}
    features.EXTRA_RUNS = runs
    features.EXTRA_RUNS_RACES = set(target_races)
    rows, _ = features.build_dataset(DATA)
    rows = [r for r in rows if r["date"] >= TRAIN_FROM]
    Xn, y, finish, date, race_id, _ = load_npz()
    assert len(rows) == len(race_id) and all(r["race_id"] == race_id[i] for i, r in enumerate(rows[-2000:], len(rows) - 2000))
    hold = np.flatnonzero((date >= HOLDOUT) & np.isin(race_id, list(target_races)))
    X1 = np.array([[rows[i][f] for f in features.FEATURES] for i in hold], dtype=np.float64)
    X0 = Xn[hold]
    target = np.array([first.get(rows[i]["horse"], "9999") < rows[i]["date"] for i in hold])
    changed = ~((X0 == X1) | (np.isnan(X0) & np.isnan(X1)))
    p0s, p1s = [], []
    for s in SEEDS:
        with gzip.open(DIR / f"model_top3_s{s}.txt.gz", "rt", encoding="utf-8") as f:
            m = lgb.Booster(model_str=f.read())
        p0s.append(m.predict(X0))
        p1s.append(m.predict(X1))
    rid = race_id[hold]
    yy = y[hold]
    gs = race_groups(rid)
    res = {"note": "取っておいたレース（2026-11-21 以降）で、地方の交流重賞の走（見積もりあり＝今の main）を足す／足さない。"
                   "モデルは 2026-11-20 までで学習した今の形の seed 1〜3 の平均。logloss は合計3にそろえた後",
           "target_races": len(target_races), "target_runners": int(target.sum()), "rows_changed": int(changed.any(axis=1).sum()),
           "target_top3": int(yy[target].sum())}
    p0, p1 = norm3(rid, np.mean(p0s, axis=0)), norm3(rid, np.mean(p1s, axis=0))

    def ll(p, t):
        pc = np.clip(p, 1e-6, 1 - 1e-6)
        return -(yy * np.log(pc) + (1 - yy) * np.log(1 - pc)) * t

    l0, l1 = ll(p0, target), ll(p1, target)
    per = np.array([[l0[g].sum(), l1[g].sum(), target[g].sum()] for g in gs])
    nt = target.sum()
    res["without"] = {"logloss": round(float(l0.sum() / nt), 5), "mean_p": round(float(p0[target].mean()), 4)}
    res["with"] = {"logloss": round(float(l1.sum() / nt), 5), "mean_p": round(float(p1[target].mean()), 4)}
    res["actual_top3_rate"] = round(float(yy[target].mean()), 4)
    rng = np.random.default_rng(0)
    B = boot_idx(len(gs), rng)
    dv = (per[B, 1].sum(1) - per[B, 0].sum(1)) / np.maximum(per[B, 2].sum(1), 1)
    res["with_minus_without"] = {"diff": round(float((l1.sum() - l0.sum()) / nt), 5), "diff_95": ci(dv)}
    res["with_minus_without"]["verdict"] = verdict({"x_95": res["with_minus_without"]["diff_95"]}, "x")
    res["horses"] = [{"race_id": str(rid[k]), "horse": rows[hold[k]]["horse"], "finish": int(finish[hold[k]]),
                      "p_without": round(float(p0[k]), 4), "p_with": round(float(p1[k]), 4)} for k in np.flatnonzero(target)]
    DIR.mkdir(parents=True, exist_ok=True)
    (DIR / "nar.json").write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "horses"}, ensure_ascii=False), file=sys.stderr)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "fit":
        fit(sys.argv[2], int(sys.argv[3]))
    elif cmd == "report":
        report()
    elif cmd == "nar":
        nar()
