"""有馬記念：調教タイム・厩舎コメントの印・馬場ごとの血統まで入れた確率（調べもの用。Actions で動かす。2026-12-26）.

    python scripts/probe/arima_rows.py 良,稍重,重 --member && python scripts/probe/arima_final.py

- 入力（data/ml/cache/arima_rows_member.json）は会員向けの中身を含むので、暗号化して data/ml/tt_side に置く。公開するのは確率だけ
- 馬場の値（クッション値・含水率・使用コース）は arima_baba.py と同じ想定
- 本番のモデル（287項目）のほかに、調教タイム・印を欠けにしたとき、公開前用（pre）のときも出し、何で変わったかを見る
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ml"))
import features  # noqa: E402
from check_jra_day import predict  # noqa: E402
from comment_feats import CM_FEATURES  # noqa: E402
from secret_files import write_side  # noqa: E402
from train import DATA, OUT  # noqa: E402
from training_feats import TT_FEATURES  # noqa: E402

BABA = {"良": (9.1, 13.5), "稍重": (8.5, 14.0), "重": (7.7, 14.5)}
rows = json.loads((OUT / "cache" / "arima_rows_member.json").read_text(encoding="utf-8"))
features.load_baba(DATA)
mean = features.BABA_MEAN["6-0"]["2026"]
write_side("arima_202606050811", rows)


def probs(mdir: Path, F: list[str], X: np.ndarray) -> dict[str, list[float]]:
    cal = json.loads((mdir / "calibration.json").read_text(encoding="utf-8"))
    out = {}
    for kind, key, tot in (("_win", "win", 1), ("_top2", "top2", 2), ("", "top3", 3)):
        m = json.loads((mdir / f"model{kind}.json").read_text(encoding="utf-8"))
        p = predict(m, X[:, [F.index(f) for f in m["features"]]])
        q = 1 / (1 + np.exp(-cal[key] * np.log(p / (1 - p))))
        out[key] = [round(float(v) * 100, 1) for v in q * tot / q.sum()]
    return out


res = {"mean_moist": mean, "baba": BABA, "results": {}}
for g, d in rows.items():
    F = d["features"]
    X = np.array([[np.nan if v is None else v for v in r] for r in d["inputRows"]], dtype=np.float64)
    for f, v in (("baba_cushion", BABA[g][0]), ("baba_moist", BABA[g][1]), ("baba_moist_rel", BABA[g][1] - mean), ("course_letter", 0.0)):
        X[:, F.index(f)] = v
    miss = {k: round(float(np.isnan(X[:, [F.index(f) for f in fs]]).mean()), 3) for k, fs in (("tt", TT_FEATURES), ("cm", CM_FEATURES), ("train_rank", ["train_rank"]))}
    no_tt, no_cm = X.copy(), X.copy()
    no_tt[:, [F.index(f) for f in TT_FEATURES]] = np.nan
    no_cm[:, [F.index(f) for f in CM_FEATURES]] = np.nan
    res["results"][g] = {"horses": d["horses"], "umaban": d["umaban"], "missing": miss, "本番": probs(OUT, F, X), "調教タイムなし": probs(OUT, F, no_tt),
                         "印なし": probs(OUT, F, no_cm), "pre": probs(OUT / "pre", F, X)}
    r = res["results"][g]["本番"]
    print(g, miss)
    for i in np.argsort([-v for v in r["win"]]):
        print("  ", d["umaban"][i], d["horses"][i], *(f"{k} {r[k][i]}" for k in ("win", "top2", "top3")), "pre", res["results"][g]["pre"]["top3"][i])
(OUT / "probe" / "arima_final.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
