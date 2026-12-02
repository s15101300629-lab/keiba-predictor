"""「危ない人気馬」の判定と、印の2通り（的中率重視・回収率重視）の比較（2026-12-02、依頼者の指示）.

    cd scripts/ml && python risky_favorites.py   # → data/ml/risky_favorites.json

危ない人気馬：3番人気以内で、次のどれか（しきい値は下の定数）
- A  ：今の「消」の条件。合わせた3着以内 ÷ 補正した市場の3着以内 ≦ 0.9（app/lib/marks.ts の「割高」）
- A' ：依頼文の書き方の条件。AI と市場を合わせた勝率 × 単勝オッズ ≦ 0.9
- B  ：AI の3着以内確率 ÷ 補正した市場の3着以内確率 ≦ 0.85（補正は☆と同じ fit_market_cal。その年より前の年で当てはめ）
印
- 今：backtest_marks.assign（決め方 B。アプリと同じ）
- 的中率重視：◎○▲☆△は今と同じ。◎○▲△の危ない人気馬には「危」、印のない危ない人気馬は「消」
- 回収率重視：危ない人気馬を先に全部「消」にし、残りの馬だけで◎○▲☆△を今と同じ決め方で付ける（勝率・3着以内確率の順位は残りの馬の中で数える）
買い目：アプリ（app/lib/raceBets.ts）と同じ。合わせた3着以内確率（合計3）から強さを逆算し（ハービル）、印の馬（◎○▲☆△）の組み合わせから
- 確率順：確率の高い順に決まった点数（ワイド3・馬連3・馬単3・3連複5・3連単6）
- 確率しきい値：確率が HIGH_PROB 以上の組だけ（markBets の HIGH_PROB と同じ）
「危」を軸から外す：的中率重視で、買い目を作る馬から「危」の馬を除いて作り直す（ワイド・3連複）
2024・2025・2026年、年ごとに前の年までで決めた設定（star_combos.py と同じ）。確定オッズ・確定の払戻・1点100円。新馬と 2026-11-21 以降は除く。
回収率の 95% の範囲は、レースを選び直すブートストラップ（2,000回）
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
from backtest_mark_bets import FIXED_N, TYPES, key, load_payouts  # noqa: E402
from backtest_marks import EXPENSIVE, assign  # noqa: E402
from backtest_value import TEST_YEARS, benter, fit_benter, prepare  # noqa: E402
from star_combos import HOLDOUT, race_dates  # noqa: E402
from train import OUT  # noqa: E402
from train_longshot import MIN_POP, THRESHOLD, fit_market_cal, fit_stage2, popularity, stage2_matrix  # noqa: E402
from tune_params import normalize_sum  # noqa: E402

# ===== しきい値（仮の値。ここだけ変えればよい） =====
DANGER_MAX_POP = 3  # 何番人気までを「人気馬」とするか
DANGER_A = 0.9  # A：合わせた3着以内 ÷ 補正した市場 ≦ これ（今の「割高」）
DANGER_A2 = 0.9  # A'：合わせた勝率 × 単勝オッズ ≦ これ
DANGER_B = 0.85  # B：AI の3着以内 ÷ 補正した市場 ≦ これ
HIGH_PROB = {"ワイド": 0.4, "馬連": 0.15, "馬単": 0.085, "3連複": 0.1, "3連単": 0.05}  # app/lib/raceBets.ts と同じ
BOOT = 2000

MARKS = ["◎", "○", "▲", "☆", "△", "消"]
USE = ["◎", "○", "▲", "☆", "△"]
CONDS = {"A": ("A",), "A'": ("A'",), "B": ("B",), "A+B": ("A", "B"), "A'+B": ("A'", "B")}
VARIANTS = ["今"] + [f"的中・{c}" for c in CONDS] + [f"回収・{c}" for c in CONDS]


def assign2(g, d, win_ev, ratio, pop, star, danger, mode) -> tuple[list[str], list[bool]]:
    """1レース分の印と「危」. mode：hit（的中率重視）／roi（回収率重視）."""
    k = len(g)
    mark = ["無印"] * k
    kiken = [False] * k
    used = np.zeros(k, bool)
    if mode == "roi":
        for i in range(k):
            if danger[i]:
                mark[i] = "消"; used[i] = True
    pool = [i for i in range(k) if not used[i]]
    aw, at = d["ai_win"][g], d["ai_top3"][g]
    order_win = sorted(pool, key=lambda i: -aw[i])  # sorted は安定（同じ値は並び順）。backtest_marks の argsort(kind="stable") と同じ
    order_top3 = sorted(pool, key=lambda i: -at[i])
    win_rank = {i: r for r, i in enumerate(order_win)}
    top3_rank = {i: r for r, i in enumerate(order_top3)}
    r = ratio[g]
    for i in order_win:  # ◎（割高なら次）
        if r[i] > EXPENSIVE:
            mark[i] = "◎"; used[i] = True; break
    for i in order_top3:  # ○
        if not used[i]:
            mark[i] = "○"; used[i] = True; break
    cand = [i for i in pool if not used[i] and win_rank[i] < 4]  # ▲（決め方 B）
    if cand:
        i = max(cand, key=lambda j: win_ev[g][j])
        mark[i] = "▲"; used[i] = True
    for i in pool:  # ☆
        if not used[i] and pop[g][i] >= MIN_POP and star[g][i] >= THRESHOLD:
            mark[i] = "☆"; used[i] = True
    for i in pool:  # △
        if not used[i] and top3_rank[i] < 6:
            mark[i] = "△"; used[i] = True
    if mode == "hit":
        for i in range(k):
            if danger[i] and used[i] and mark[i] != "☆":  # ☆は6番人気以下なので危ない人気馬にならない
                kiken[i] = True
        for i in range(k):
            if not used[i] and danger[i]:
                mark[i] = "消"; used[i] = True
    return mark, kiken


def race_tickets(t3):
    """強さ（合わせた3着以内から逆算、ハービル）→ 券種ごとの組の確率の表（全馬）."""
    s = invert_strength(t3, 1.0, 1.0)
    _, p12, p123 = top3_from_strength(s, 1.0, 1.0)
    n = len(s)
    tri = sum(p123.transpose(q) for q in itertools.permutations(range(3)))
    pair_in_top3 = tri.sum(2)  # i・j がどちらも3着以内（tri[i,j,k] を k で足す。i<j でも j<i でも同じ値）
    return {"p12": p12, "p123": p123, "tri": tri, "wide": pair_in_top3, "n": n}


def pick(tp, t, horses, mode):
    """馬の添字 horses の中から買い目を選ぶ. mode：prob（確率順・決まった点数）／high（確率しきい値以上）."""
    p12, p123, tri, wide = tp["p12"], tp["p123"], tp["tri"], tp["wide"]
    if t == "馬単":
        probs = {(i, j): p12[i, j] for i, j in itertools.permutations(horses, 2)}
    elif t == "馬連":
        probs = {(i, j): p12[i, j] + p12[j, i] for i, j in itertools.combinations(horses, 2)}
    elif t == "3連単":
        probs = {(i, j, k): p123[i, j, k] for i, j, k in itertools.permutations(horses, 3)}
    elif t == "3連複":
        probs = {c: tri[c] for c in itertools.combinations(horses, 3)}
    else:
        probs = {(i, j): wide[i, j] for i, j in itertools.combinations(horses, 2)}
    ranked = sorted(probs, key=lambda c: -probs[c])
    return ranked[:FIXED_N[t]] if mode == "prob" else [c for c in ranked if probs[c] >= HIGH_PROB[t]]


def boot_idx(n, rng):
    return rng.integers(0, n, (BOOT, n)) if n else np.zeros((BOOT, 0), int)


def roi_ci(stake, ret, idx):
    """stake・ret：レースごとの賭け金（点数）と払戻（100円あたり）."""
    s, r = stake[idx].sum(1), ret[idx].sum(1)
    v = np.where(s > 0, r / np.maximum(s, 1e-9) / 100, np.nan)
    return [round(float(np.nanpercentile(v, 2.5)), 3), round(float(np.nanpercentile(v, 97.5)), 3)]


def main() -> None:
    bv.PRED_YEARS = ["2022", "2023", "2024", "2025", "2026"]
    d = prepare()
    year, gs, odds = d["year"], d["gs"], d["odds"]
    logit = lambda p: np.log(np.clip(p, 1e-9, 1 - 1e-9) / (1 - np.clip(p, 1e-9, 1 - 1e-9)))  # noqa: E731
    pop = popularity(d)
    X2 = stage2_matrix(d, pop)
    y3 = d["is_top3"].astype(float)
    yrs = TEST_YEARS + [str(int(TEST_YEARS[0]) - 1)]
    pay = load_payouts(yrs)
    classes = load_classes(yrs)
    dates = race_dates(yrs)
    rng = np.random.default_rng(0)

    # レースごとの記録：races[i] = {year, graded, n, marks: {variant: [...]}, ...}
    races = []
    for y in TEST_YEARS:
        prev = str(int(y) - 1)
        mt, mp = year == y, year == prev
        a, b = fit_benter([g for g in gs if year[g[0]] == prev], d["la"], d["lm"], d["is_win"])
        cw = benter(gs, d["la"], d["lm"], a, b, d["n"])
        X = np.column_stack([logit(d["ai_top3"]), logit(d["mkt_top3"])])
        comb3 = LogisticRegression(C=1e6, max_iter=1000).fit(X[mp], d["is_top3"][mp]).predict_proba(X)[:, 1]
        lr_m = LogisticRegression(C=1e6, max_iter=1000).fit(logit(d["mkt_top3"][mp])[:, None], d["is_top3"][mp])
        ratio = comb3 / lr_m.predict_proba(logit(d["mkt_top3"])[:, None])[:, 1]
        before = np.isin(year, [x for x in bv.PRED_YEARS if x < y])
        m2, _ = fit_stage2(X2, y3, year, before & (pop >= MIN_POP), max(x for x in bv.PRED_YEARS if x < y))
        mcal = np.zeros(d["n"])
        mcal[mt] = fit_market_cal(d["mkt_top3"], y3, before).predict_proba(logit(d["mkt_top3"][mt])[:, None])[:, 1]
        star = np.zeros(d["n"])
        star[mt] = m2.predict(X2[mt]) / mcal[mt]
        win_ev = cw * odds
        b_ratio = np.zeros(d["n"])
        b_ratio[mt] = d["ai_top3"][mt] / mcal[mt]
        fav = pop <= DANGER_MAX_POP
        dz = {"A": fav & (ratio <= DANGER_A), "A'": fav & (win_ev <= DANGER_A2), "B": fav & (b_ratio <= DANGER_B)}
        nr = 0
        for g in gs:
            rid = str(d["race_id"][g[0]])
            if year[g[0]] != y or rid not in pay or not (d["umaban"][g] > 0).all():
                continue
            if classes.get(rid) == "新馬" or dates.get(rid, "") >= HOLDOUT:
                continue
            nr += 1
            rec = {"year": y, "rid": rid, "graded": classes.get(rid) == "重賞", "g": g, "nums": [int(x) for x in d["umaban"][g]],
                   "pop": pop[g], "mcal": mcal[g], "b_ratio": b_ratio[g], "marks": {}, "kiken": {}, "danger": {}}
            now = assign(g, d["ai_win"], d["ai_top3"], win_ev, ratio, pop, "B", star)
            rec["marks"]["今"], rec["kiken"]["今"] = now, [False] * len(g)
            for cname, parts in CONDS.items():
                dg = np.zeros(len(g), bool)
                for p in parts:
                    dg |= dz[p][g]
                rec["danger"][cname] = dg
                for mode, label in (("hit", "的中"), ("roi", "回収")):
                    m, kk = assign2(g, d, win_ev, ratio, pop, star, dg, mode)
                    rec["marks"][f"{label}・{cname}"], rec["kiken"][f"{label}・{cname}"] = m, kk
            # 確認：的中・A の◎○▲☆△消は今と同じになるはず
            assert [x for x in rec["marks"]["的中・A"]] == list(now), (rid, now, rec["marks"]["的中・A"])
            t3 = normalize_sum(np.zeros(len(g)), comb3[g], 3.0)
            rec["tp"] = race_tickets(t3)
            races.append(rec)
        print(y, "races", nr, file=sys.stderr, flush=True)

    # ===== 集計 =====
    scopes = {"全レース": lambda r: True, "重賞": lambda r: r["graded"]}
    periods = {y: (lambda r, y=y: r["year"] == y) for y in TEST_YEARS} | {"3年合計": lambda r: True}
    sets = {}
    for sn, sf in scopes.items():
        for pn, pf in periods.items():
            ids = [i for i, r in enumerate(races) if sf(r) and pf(r)]
            sets[(sn, pn)] = (ids, boot_idx(len(ids), rng))

    def per_race_mark_arrays(v, m, kiken_only=False):
        """レースごと：頭数・勝ち・3着内・市場の3着以内の見積もりの和・市場の勝率の和・単勝払戻・複勝払戻."""
        arr = np.zeros((len(races), 7))
        for i, r in enumerate(races):
            g = r["g"]
            sel = [j for j, x in enumerate(r["marks"][v]) if (r["kiken"][v][j] if kiken_only else x == m)]
            if not sel:
                continue
            gi = g[sel]
            arr[i] = [len(sel), d["is_win"][gi].sum(), d["is_top3"][gi].sum(), r["mcal"][sel].sum(), d["mkt_win"][gi].sum(),
                      d["win_ret"][gi].sum(), d["place_ret"][gi].sum()]
        return arr

    def mark_stats(arr, ids, idx):
        a = arr[ids]
        n = a[:, 0].sum()
        if not n:
            return {"n": 0}
        return {"n": int(n), "per_race": round(n / len(ids), 3), "win_rate": round(a[:, 1].sum() / n, 4),
                "top3_rate": round(a[:, 2].sum() / n, 4), "market_top3": round(a[:, 3].sum() / n, 4),
                "top3_minus_market_pt": round(100 * (a[:, 2].sum() - a[:, 3].sum()) / n, 2),
                "win_minus_market_pt": round(100 * (a[:, 1].sum() - a[:, 4].sum()) / n, 2),
                "win_roi": round(a[:, 5].sum() / (100 * n), 4), "win_roi_95": roi_ci(a[:, 0], a[:, 5], idx),
                "place_roi": round(a[:, 6].sum() / (100 * n), 4), "place_roi_95": roi_ci(a[:, 0], a[:, 6], idx)}

    def bet_arrays(v, mode, drop_kiken=False, types=TYPES):
        """券種ごと：レースごとの (点数, 払戻, 当たったか)."""
        out = {t: np.zeros((len(races), 3)) for t in types}
        for i, r in enumerate(races):
            mk, kk = r["marks"][v], r["kiken"][v]
            horses = [j for j, x in enumerate(mk) if x in USE and not (drop_kiken and kk[j])]
            if len(horses) < 3:
                continue
            rp = pay[r["rid"]]
            for t in types:
                tk = pick(r["tp"], t, horses, mode)
                ret = [rp.get(t, {}).get(key(t, [r["nums"][j] for j in c]), 0) for c in tk]
                out[t][i] = [len(tk), sum(ret), sum(x > 0 for x in ret) > 0]
        return out

    def bet_stats(arr, ids, idx):
        a = arr[ids]
        bet = a[:, 0] > 0
        pts = a[:, 0].sum()
        if not pts:
            return {"bet_races": 0}
        return {"races": len(ids), "bet_races": int(bet.sum()), "points_per_bet_race": round(pts / bet.sum(), 2),
                "hit_rate": round(float(a[bet, 2].mean()), 4), "roi": round(a[:, 1].sum() / (100 * pts), 4),
                "roi_95": roi_ci(a[:, 0], a[:, 1], idx), "hits": int(a[:, 2].sum())}

    out = {"note": "危ない人気馬の判定と印の2通りの比較。確定オッズ・確定の払戻・1点100円。年ごとに前の年までで決めた設定。新馬と 2026-11-21 以降は除く。"
                   "回収率の95%の範囲はレースを選び直すブートストラップ。hit_rate は買ったレースのうちどれか当たった割合",
           "rules": {"danger_max_pop": DANGER_MAX_POP, "A": f"合わせた3着以内÷補正した市場 ≦ {DANGER_A}（今の消）",
                     "A'": f"合わせた勝率×単勝オッズ ≦ {DANGER_A2}", "B": f"AIの3着以内÷補正した市場 ≦ {DANGER_B}",
                     "high_prob": HIGH_PROB, "fixed_points": FIXED_N},
           "races": {f"{s}・{p}": len(sets[(s, p)][0]) for s, p in sets}, "marks": {}, "kiken": {}, "bets": {}, "kiken_off_axis": {},
           "honmei_not_fav": {}, "danger_counts": {}}
    # 危ない人気馬の頭数（条件ごと）
    for cname in CONDS:
        for (sn, pn), (ids, _) in sets.items():
            n_d = sum(int(races[i]["danger"][cname].sum()) for i in ids)
            out["danger_counts"].setdefault(cname, {}).setdefault(sn, {})[pn] = {"n": n_d, "per_race": round(n_d / max(1, len(ids)), 3)}
    # 印ごと
    for v in VARIANTS:
        for m in MARKS:
            arr = per_race_mark_arrays(v, m)
            for (sn, pn), (ids, idx) in sets.items():
                out["marks"].setdefault(v, {}).setdefault(sn, {}).setdefault(pn, {})[m] = mark_stats(arr, ids, idx)
        if v.startswith("的中"):
            arr = per_race_mark_arrays(v, None, kiken_only=True)
            for (sn, pn), (ids, idx) in sets.items():
                out["kiken"].setdefault(v, {}).setdefault(sn, {})[pn] = mark_stats(arr, ids, idx)
        print("marks", v, file=sys.stderr, flush=True)
    # 買い目（的中率重視の印は◎○▲☆△が今と同じなので、買い目も今と同じ。回収率重視だけ計算する）
    bet_cache = {}
    for v in ["今"] + [x for x in VARIANTS if x.startswith("回収")]:
        for mode in ("prob", "high"):
            ba = bet_arrays(v, mode)
            bet_cache[(v, mode)] = ba
            for (sn, pn), (ids, idx) in sets.items():
                o = out["bets"].setdefault(v, {}).setdefault(mode, {}).setdefault(sn, {}).setdefault(pn, {})
                for t in TYPES:
                    o[t] = bet_stats(ba[t], ids, idx)
                tot = np.zeros((len(races), 3))
                for t in TYPES:
                    tot[:, :2] += ba[t][:, :2]
                    tot[:, 2] = np.maximum(tot[:, 2], ba[t][:, 2])
                o["全券種"] = bet_stats(tot, ids, idx)
        print("bets", v, file=sys.stderr, flush=True)
    # 「危」を軸から外す（的中率重視。ワイド・3連複）
    for v in [x for x in VARIANTS if x.startswith("的中")]:
        for mode in ("prob", "high"):
            ba = bet_arrays(v, mode, drop_kiken=True, types=["ワイド", "3連複"])
            for (sn, pn), (ids, idx) in sets.items():
                o = out["kiken_off_axis"].setdefault(v, {}).setdefault(mode, {}).setdefault(sn, {}).setdefault(pn, {})
                for t in ("ワイド", "3連複"):
                    has = [i for i in ids if any(races[i]["kiken"][v][j] and races[i]["marks"][v][j] in USE for j in range(len(races[i]["g"])))]
                    hidx = boot_idx(len(has), rng)
                    o[t] = {"今（危を外さない）": bet_stats(bet_cache[("今", mode)][t], ids, idx), "危を外す": bet_stats(ba[t], ids, idx),
                            "危がいたレースだけ・今": bet_stats(bet_cache[("今", mode)][t], has, hidx),
                            "危がいたレースだけ・危を外す": bet_stats(ba[t], has, hidx)}
        print("kiken_off", v, file=sys.stderr, flush=True)
    # 回収率重視で◎が1番人気でなくなったレース（今の◎が1番人気で、回収率重視の◎が1番人気でない）
    for v in [x for x in VARIANTS if x.startswith("回収")]:
        for (sn, pn), (ids, _) in sets.items():
            sel = []
            for i in ids:
                r = races[i]
                h_now = [j for j, x in enumerate(r["marks"]["今"]) if x == "◎"]
                h_new = [j for j, x in enumerate(r["marks"][v]) if x == "◎"]
                if h_now and r["pop"][h_now[0]] == 1 and (not h_new or r["pop"][h_new[0]] != 1):
                    sel.append(i)
            sidx = boot_idx(len(sel), rng)
            o = {"races": len(sel)}
            for name, vv in (("今", "今"), ("回収率重視", v)):
                o[f"◎・{name}"] = mark_stats(per_race_mark_arrays(vv, "◎"), sel, sidx)
                o[f"買い目（確率順）・{name}"] = {t: bet_stats(bet_cache[(vv, "prob")][t], sel, sidx) for t in TYPES}
                o[f"買い目（確率しきい値）・{name}"] = {t: bet_stats(bet_cache[(vv, "high")][t], sel, sidx) for t in TYPES}
            out["honmei_not_fav"].setdefault(v, {}).setdefault(sn, {})[pn] = o
    # 的中率と回収率の変化の向き（今との差。買い目の券種ごと・全券種）
    summ = {}
    for v in [x for x in VARIANTS if x.startswith("回収")]:
        for mode in ("prob", "high"):
            for sn in scopes:
                for t in TYPES + ["全券種"]:
                    a0, a1 = out["bets"]["今"][mode][sn]["3年合計"][t], out["bets"][v][mode][sn]["3年合計"][t]
                    if not a0.get("bet_races") or not a1.get("bet_races"):
                        continue
                    dh, dr = a1["hit_rate"] - a0["hit_rate"], a1["roi"] - a0["roi"]
                    arrow = lambda x: "↑" if x > 1e-9 else "↓" if x < -1e-9 else "→"  # noqa: E731
                    kind = {"↑↑": "両方上がる", "↓↓": "両方下がる", "→→": "変わらない"}.get(arrow(dh) + arrow(dr), f"的中率{arrow(dh)}・回収率{arrow(dr)}")
                    summ.setdefault(v, {}).setdefault(mode, {}).setdefault(sn, {})[t] = {"hit_change_pt": round(100 * dh, 2), "roi_change_pt": round(100 * dr, 2), "向き": kind}
    out["bets_change_summary"] = summ
    (OUT / "risky_favorites.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
