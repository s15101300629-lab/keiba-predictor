"""☆の馬を入れた組み合わせの比較（2026-11-29、依頼者の指示）.

    cd scripts/ml && python star_combos.py   # → data/ml/star_combos.json

印の付け方は backtest_bets2.py と同じ（年ごとに前の年までで決めた設定・☆の2段目）。2024・2025・2026年、確定の払戻・1点100円。
新馬は除く（画面は新馬の見送りを勧めているため）。2026-11-21 以降のレースは使わない（最後の確かめ用）。
組み合わせ：☆と ◎・○・▲・△ のワイド・馬連、馬単 ◎→☆・☆→◎、3連複・3連単のいくつかの形。
数字：点数・的中数・回収率、レースを選び直した 95% の範囲、一番高い払戻 1回を除いた回収率。
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))
import backtest_value as bv  # noqa: E402
from backtest_bets2 import load_classes  # noqa: E402
from backtest_mark_bets import key, load_payouts  # noqa: E402
from backtest_marks import assign  # noqa: E402
from backtest_value import TEST_YEARS, benter, fit_benter, prepare  # noqa: E402
from train import DATA, OUT  # noqa: E402
from train_longshot import MIN_POP, fit_market_cal, fit_stage2, popularity, stage2_matrix  # noqa: E402

HOLDOUT = "2026-11-21"


def race_dates(years) -> dict[str, str]:
    out = {}
    for y in years:
        with (DATA / "csv" / y / "races.csv").open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                out[r["race_id"]] = r["date"]
    return out


def tickets(by: dict[str, list[int]], st: int) -> dict[str, tuple[str, list[list[int]]]]:
    """☆ st を入れた買い方 → (券種, 組の一覧)."""
    g = lambda *ms: [x for m in ms for x in by.get(m, [])]  # noqa: E731
    top, sub = g("◎", "○"), g("◎", "○", "▲")
    out = {}
    for m in ("◎", "○", "▲"):
        out[f"ワイド{m}-☆"] = ("ワイド", [[x, st] for x in g(m)])
        out[f"馬連{m}-☆"] = ("馬連", [[x, st] for x in g(m)])
    out["ワイド△-☆（△全部）"] = ("ワイド", [[x, st] for x in g("△")])
    out["ワイド☆-◎○▲（3点）"] = ("ワイド", [[x, st] for x in sub])
    out["ワイド☆-印全部"] = ("ワイド", [[x, st] for x in g("◎", "○", "▲", "△")])
    out["馬連☆-◎○▲（3点）"] = ("馬連", [[x, st] for x in sub])
    out["馬単◎→☆"] = ("馬単", [[x, st] for x in g("◎")])
    out["馬単☆→◎"] = ("馬単", [[st, x] for x in g("◎")])
    out["3連複◎○-☆（1点）"] = ("3連複", [[a, b, st] for i, a in enumerate(top) for b in top[i + 1:]])
    out["3連複◎○▲の2頭-☆（3点）"] = ("3連複", [[a, b, st] for i, a in enumerate(sub) for b in sub[i + 1:]])
    out["3連複◎-☆-○▲△"] = ("3連複", [[a, b, st] for a in g("◎") for b in g("○", "▲", "△")])
    allm = g("◎", "○", "▲", "△")
    out["3連複☆-印全部"] = ("3連複", [[a, b, st] for i, a in enumerate(allm) for b in allm[i + 1:]])
    out["3連単◎○→◎○→☆（2点）"] = ("3連単", [[a, b, st] for a in top for b in top if a != b])
    out["3連単◎○▲→◎○▲→☆（6点）"] = ("3連単", [[a, b, st] for a in sub for b in sub if a != b])
    out["3連単◎→○▲△→☆"] = ("3連単", [[a, b, st] for a in g("◎") for b in g("○", "▲", "△")])
    return out


def summarize(per_race: list[tuple[int, float, int]], rng) -> dict:
    """per_race：レースごとの (点数, 払戻, 的中数)."""
    a = np.array(per_race, dtype=float).reshape(-1, 3)
    a = a[a[:, 0] > 0]
    pts, ret, hit = a[:, 0].sum(), a[:, 1].sum(), int(a[:, 2].sum())
    if pts == 0:
        return {"races": 0, "points": 0}
    boot = []
    for _ in range(2000):
        s = a[rng.integers(0, len(a), len(a))]
        boot.append(s[:, 1].sum() / (100 * s[:, 0].sum()))
    big = a[:, 1].max()
    return {"races": int(len(a)), "points": int(pts), "hits": hit, "hit_rate_per_point": round(hit / pts, 4),
            "race_hit_rate": round(float((a[:, 2] > 0).mean()), 4), "roi": round(ret / (100 * pts), 4),
            "roi_95": [round(float(np.percentile(boot, 2.5)), 3), round(float(np.percentile(boot, 97.5)), 3)],
            "max_payout": int(big), "roi_without_max": round((ret - big) / (100 * pts), 4)}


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
    out = {"note": "☆の馬を入れた組み合わせ。1点100円・確定の払戻。印は年ごとに前の年までで決めた設定。新馬と 2026-11-21 以降は除く。"
                   "roi_95 はレースを選び直した 95% の範囲、roi_without_max は一番高い払戻1回を除いた回収率", "years": {}}
    total: dict[str, list] = {}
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
        star = np.zeros(d["n"])
        mc = fit_market_cal(d["mkt_top3"], y3, before).predict_proba(logit(d["mkt_top3"][mt])[:, None])[:, 1]
        star[mt] = m2.predict(X2[mt]) / mc
        res: dict[str, list] = {}
        n_star, n_star_top3, races = 0, 0, 0
        for g in gs:
            rid = str(d["race_id"][g[0]])
            if year[g[0]] != y or rid not in pay or not (d["umaban"][g] > 0).all():
                continue
            if classes.get(rid) == "新馬" or dates.get(rid, "") >= HOLDOUT:
                continue
            races += 1
            mark = assign(g, d["ai_win"], d["ai_top3"], cw * odds, ratio, pop, "B", star)
            nums = [int(x) for x in d["umaban"][g]]
            by: dict[str, list[int]] = {}
            for i, m in enumerate(mark):
                if m:
                    by.setdefault(m, []).append(nums[i])
            for i, m in enumerate(mark):
                if m != "☆":
                    continue
                n_star += 1
                n_star_top3 += int(d["finish"][g[i]] <= 3)
                for name, (t, combos) in tickets(by, nums[i]).items():
                    pays = [pay[rid].get(t, {}).get(key(t, c), 0) for c in combos]
                    res.setdefault(name, []).append((len(combos), sum(pays), sum(p > 0 for p in pays)))
                res.setdefault("（参考）複勝☆", []).append((1, float(d["place_ret"][g[i]]), int(d["place_ret"][g[i]] > 0)))
        out["years"][y] = {"races": races, "stars": n_star, "star_top3_rate": round(n_star_top3 / max(1, n_star), 4),
                           "bets": {k: summarize(v, rng) for k, v in res.items()}}
        for k, v in res.items():
            total.setdefault(k, []).extend(v)
        print(y, races, n_star, file=sys.stderr, flush=True)
    out["total"] = {k: summarize(v, rng) for k, v in total.items()}
    out["years_all_above_1"] = [k for k in total if all(out["years"][y]["bets"].get(k, {}).get("roi", 0) > 1 for y in TEST_YEARS)]
    (OUT / "star_combos.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
