"""特徴量の比較の新しい決まり（2026-11-30、第三者レビューの指示5）と、採用済みのまとまりを1つずつ外す比較.

    cd scripts/ml && python compare_rules.py run base          # 今の229項目 → data/ml/rules/base.npz
    cd scripts/ml && python compare_rules.py run PEOPLE        # PEOPLE_FEATURES を外す → data/ml/rules/PEOPLE.npz
    cd scripts/ml && python compare_rules.py summary           # → data/ml/rules/summary.json（lightgbm は要らない）

決まり（これからの比較 compare_*.py もこれに合わせる。関数 evaluate_seeds・bootstrap_diff を使う）
1. seed を3つ（42・1・2）変えて学習し、平均で比べる（行ごとの logloss を3本で平均）
2. 2024〜2026年（前年までで学習。2026-11-21 以降は使わない）をレース単位で 1,000回選び直し、logloss の差の 95% の範囲を出す。
   範囲が0をまたがないときだけ「効いた」（外すと悪くなる＝要る、外すと良くなる＝要らない）
木の本数は今までと同じく、前の年を検証にして決める（seed ごと）。logloss は合計3にそろえた後（normalize_sum）
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import features as F  # noqa: E402
from train import OUT  # noqa: E402

RULES = OUT / "rules"
SEEDS = [42, 1, 2]
YEARS = ["2024", "2025", "2026"]
GROUPS = ["PEOPLE", "SIMILAR_COND", "C4", "RATING", "ABDIST", "PEDIGREE2", "BABA", "JOCKEY_DIR", "JK3", "LINE"]
BOOT = 1000


def evaluate_seeds(X, y, year, race_id, params, seeds=SEEDS) -> dict:
    """年ごと・seed ごとに学習し、予測の年の行ごとの logloss（seed の平均）と指標を返す."""
    import lightgbm as lgb
    from sklearn.metrics import roc_auc_score
    from tune_params import normalize_sum, race_top3_hit
    te_all = np.isin(year, YEARS)
    loss = np.zeros(te_all.sum())
    prob = np.zeros(te_all.sum())
    idx_all = np.flatnonzero(te_all)
    per = {}
    for s in seeds:
        p_s = dict(params, seed=s)
        for ty in YEARS:
            vy = str(int(ty) - 1)
            fit, val, tr, te = year < vy, year == vy, year < ty, year == ty
            dfit = lgb.Dataset(X[fit], y[fit])
            b = lgb.train(p_s, dfit, 6000, valid_sets=[lgb.Dataset(X[val], y[val], reference=dfit)],
                          callbacks=[lgb.early_stopping(100, verbose=False)])
            rounds = max(b.best_iteration, 50)
            p = lgb.train(p_s, lgb.Dataset(X[tr], y[tr]), rounds).predict(X[te])
            pn = np.clip(normalize_sum(race_id[te], p), 1e-9, 1 - 1e-9)
            pos = np.searchsorted(idx_all, np.flatnonzero(te))
            ll = -(y[te] * np.log(pn) + (1 - y[te]) * np.log(1 - pn))
            loss[pos] += ll / len(seeds)
            prob[pos] += pn / len(seeds)
            per[f"{s}_{ty}"] = {"rounds": rounds, "logloss_sum3": float(ll.mean()), "auc": float(roc_auc_score(y[te], p)),
                                "top3_hit": race_top3_hit(race_id[te], y[te], p)}
            print(s, ty, per[f"{s}_{ty}"], file=sys.stderr, flush=True)
    return {"loss": loss, "prob": prob, "per": per}


def bootstrap_diff(loss_a, loss_b, race_id, year, n=BOOT, seed=0) -> dict:
    """b − a の logloss の差（マイナスなら b が良い）。レース単位で選び直す。年ごとと3年合わせて."""
    rng = np.random.default_rng(seed)
    out = {}
    for ty in [*YEARS, "all"]:
        m = np.ones(len(year), bool) if ty == "all" else year == ty
        _, inv = np.unique(race_id[m], return_inverse=True)
        da = np.bincount(inv, loss_b[m] - loss_a[m])  # レースごとの差の和
        cnt = np.bincount(inv)
        k = len(cnt)
        draws = rng.integers(0, k, (n, k))
        boot = da[draws].sum(1) / cnt[draws].sum(1)
        diff = float(da.sum() / cnt.sum())
        lo, hi = np.percentile(boot, [2.5, 97.5])
        out[ty] = {"diff": round(diff, 6), "ci95": [round(float(lo), 6), round(float(hi), 6)],
                   "significant": bool(lo > 0 or hi < 0)}
    return out


def run(name: str) -> None:
    from train import PARAMS
    from tune_params import load
    X, y, year, race_id, _ = load()
    feats = list(np.load(OUT / "cache" / "dataset.npz")["features"])
    drop = [] if name == "base" else getattr(F, f"{name}_FEATURES")
    keep = [i for i, f in enumerate(feats) if f not in set(drop)]
    print(name, "features", len(keep), "dropped", len(feats) - len(keep), file=sys.stderr, flush=True)
    r = evaluate_seeds(X[:, keep], y, year, race_id, PARAMS)
    te = np.isin(year, YEARS)
    RULES.mkdir(parents=True, exist_ok=True)
    extra = {"y": y[te].astype(np.int8), "race_id": race_id[te], "year": year[te]} if name == "base" else {}
    np.savez_compressed(RULES / f"{name}.npz", loss=r["loss"].astype(np.float32), prob=r["prob"].astype(np.float32), **extra)
    (RULES / f"{name}.json").write_text(json.dumps({"name": name, "n_features": len(keep), "dropped": drop, "per": r["per"],
                                                    "logloss_sum3_seedmean": float(r["loss"].mean())}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def summary() -> None:
    b = np.load(RULES / "base.npz")
    race_id, year = b["race_id"], b["year"]
    out = {"note": __doc__.split("木の本数")[0].strip(), "base_logloss": round(float(b["loss"].mean()), 6), "groups": {}}
    for g in GROUPS:
        p = RULES / f"{g}.npz"
        if not p.exists():
            continue
        d = np.load(p)
        bd = bootstrap_diff(b["loss"].astype(float), d["loss"].astype(float), race_id, year)
        meta = json.loads((RULES / f"{g}.json").read_text(encoding="utf-8"))
        verdict = ("外すと悪くなる（要る）" if bd["all"]["significant"] and bd["all"]["diff"] > 0 else
                   "外すと良くなる（要らない）" if bd["all"]["significant"] else "差なし（外しても悪くならない）")
        out["groups"][g] = {"n_dropped": len(meta["dropped"]), "logloss_without": round(float(d["loss"].mean()), 6),
                            "diff_without_minus_base": bd, "verdict": verdict}
    out["not_worse_when_dropped"] = [g for g, v in out["groups"].items() if not v["verdict"].startswith("外すと悪く")]
    (RULES / "summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2])
    else:
        summary()
