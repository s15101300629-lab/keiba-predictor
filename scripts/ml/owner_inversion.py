"""馬主・生産者の観点を10段階に切ると、上位の3着内率の順序が逆転する理由を調べる（2026-12-11、依頼者の質問。読むだけ）.

    cd scripts/ml && python owner_inversion.py   → data/ml/owner_inversion.json

training_grade.py と同じ：2023年までで学習した勝率のモデルで 2024-01-01〜2026-11-20 を説明し、観点「馬主・生産者」の SHAP の合計（phi）を10段階に。
段階ごとに次を出す：頭数・3着内率・勝率・モデルの予測の平均（勝率）・ほかの観点の寄与の平均・馬主と生産者の寄与・元の項目の平均、
馬主の寄与×生産者の寄与の表（3×3）、同じ項目だけで作った段階の誤差の幅（ブートストラップ）、年ごとの順序。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from train import OUT, PARAMS  # noqa: E402
from tune_params import CACHE, HOLDOUT  # noqa: E402
from training_grade import LABELS, SHARES  # noqa: E402

OWN = ["owner_n_y", "owner_top3_y", "owner_n_py", "owner_top3_py"]
BRE = ["breeder_n_y", "breeder_top3_y", "breeder_n_py", "breeder_top3_py"]


def main() -> None:
    d = np.load(CACHE / "dataset.npz")
    names = [str(x) for x in d["features"]]
    date = d["date"].astype(str)
    keep = date < HOLDOUT
    X = d["X"][keep]; finish = d["finish"][keep]; year = np.array([s[:4] for s in date[keep]])
    y = (finish == 1).astype(float)
    params = dict(PARAMS, seed=1)
    fit, val = year < "2023", year == "2023"
    b = lgb.train(params, lgb.Dataset(X[fit], y[fit]), 6000, valid_sets=[lgb.Dataset(X[val], y[val])], callbacks=[lgb.early_stopping(100, verbose=False)])
    m = lgb.train(params, lgb.Dataset(X[year < "2024"], y[year < "2024"]), max(b.best_iteration, 50))
    te = year >= "2024"
    Xt, ft, yt, yrt = X[te], finish[te], y[te], year[te]
    C = m.predict(Xt, pred_contrib=True)
    cols = {f: names.index(f) for f in OWN + BRE}
    oc = [cols[f] for f in OWN]; bc = [cols[f] for f in BRE]
    own = C[:, oc].sum(1); bre = C[:, bc].sum(1); phi = own + bre
    other = C[:, :-1].sum(1) - phi
    pred = 1 / (1 + np.exp(-C.sum(1)))  # モデルの勝率（補正なし）
    cuts = np.quantile(phi, 1 - np.cumsum([s for _, s in SHARES[:-1]]))
    g = np.full(len(phi), LABELS[-1], dtype=object)
    for lab, c in zip(reversed(LABELS[:-1]), reversed(cuts)):
        g[phi >= c] = lab
    rng = np.random.default_rng(0)
    out = {"note": __doc__, "n": int(te.sum()), "cutoffs": dict(zip(LABELS[:-1], map(float, cuts))), "bins": {}}
    for lab in LABELS:
        k = g == lab
        n = int(k.sum())
        t3 = (ft[k] <= 3).astype(float)
        boot = [t3[rng.integers(0, n, n)].mean() for _ in range(300)]
        out["bins"][lab] = {
            "n": n, "top3": round(float(t3.mean()), 4), "top3_se": round(float(np.std(boot)), 4), "win": round(float(yt[k].mean()), 4), "pred_win": round(float(pred[k].mean()), 4),
            "phi_owner": round(float(own[k].mean()), 4), "phi_breeder": round(float(bre[k].mean()), 4), "phi_other": round(float(other[k].mean()), 4),
            "by_year_top3": {yy: (round(float((ft[k & (yrt == yy)] <= 3).mean()), 4) if (k & (yrt == yy)).any() else None) for yy in ["2024", "2025", "2026"]},
            "feature_mean": {f: round(float(np.nanmean(Xt[k, cols[f]])), 4) for f in OWN + BRE},
            "feature_nan_share": {f: round(float(np.isnan(Xt[k, cols[f]]).mean()), 4) for f in OWN + BRE},
            "popularity_of_horses_note": None,
        }
    # 馬主の寄与×生産者の寄与（3×3）
    def terc(v):
        q = np.quantile(v, [1 / 3, 2 / 3]); return np.digitize(v, q)
    to, tb = terc(own), terc(bre)
    out["owner_x_breeder"] = {f"owner{a}_breeder{c}": {"n": int(((to == a) & (tb == c)).sum()), "top3": round(float((ft[(to == a) & (tb == c)] <= 3).mean()), 4),
                                                       "phi_other": round(float(other[(to == a) & (tb == c)].mean()), 4)} for a in range(3) for c in range(3)}
    # 馬主だけ・生産者だけで切ったときの3着内率（10段階でなく5段階）
    for nm, v in [("owner_only", own), ("breeder_only", bre)]:
        qs = np.quantile(v, np.arange(0.1, 1.0, 0.1)); bins = np.digitize(v, qs)
        out[nm + "_deciles_top3"] = [round(float((ft[bins == i] <= 3).mean()), 4) for i in range(10)]
    # 項目ごとの寄与の大きさ（段階の中身を決めているもの）
    out["abs_contrib_mean"] = {f: round(float(np.abs(C[:, cols[f]]).mean()), 4) for f in OWN + BRE}
    # S+ と S− の違いを作っている項目（寄与の平均の差）
    kp, km = g == "S+", g == "S−"
    out["S+_minus_S−_contrib"] = {f: round(float(C[kp, cols[f]].mean() - C[km, cols[f]].mean()), 4) for f in OWN + BRE}
    # 同じ phi の幅でない切り方（等間隔）でも逆転するか：phi の値の大きさ順の10等分（頭数でなく幅）
    lo, hi = np.quantile(phi, [0.01, 0.99]); edges = np.linspace(lo, hi, 11)
    wb = np.clip(np.digitize(phi, edges[1:-1]), 0, 9)
    out["equal_width_top3"] = [{"n": int((wb == i).sum()), "top3": round(float((ft[wb == i] <= 3).mean()), 4)} for i in range(10)]
    (OUT / "owner_inversion.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: {x: v[x] for x in ("n", "top3", "top3_se", "win", "pred_win", "phi_owner", "phi_breeder", "phi_other")} for k, v in out["bins"].items()}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
