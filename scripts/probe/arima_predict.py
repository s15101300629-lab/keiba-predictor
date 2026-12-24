"""arima_rows.py の入力から確率を出す（調べもの用。数秒で終わる）.

    python scripts/probe/arima_predict.py [--model-dir=pre] [--rows=パス] [--gates=馬番順の馬名をカンマ区切り]

- 馬番があれば枠・馬番の項目を置き換える。なければ16通りに回して平均する
- 補正（calibration.json）のあと合計を 3・2・1 にそろえる。結果は入力のファイルの gate_avg に書く（arima_shap.ts が読む）
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ml"))
from check_jra_day import predict  # noqa: E402
from train import OUT  # noqa: E402

arg = dict(a[2:].split("=", 1) for a in sys.argv[1:] if a.startswith("--"))
mdir = OUT / arg.get("model-dir", "pre")
path = Path(arg.get("rows", OUT / "probe" / "202606050811_rows.json"))
d = json.loads(path.read_text(encoding="utf-8"))
F, H = d["features"], d["horses"]
X = np.array([[np.nan if v is None else v for v in r] for r in d["inputRows"]], dtype=np.float64)
n = len(X)
gi = [F.index(f) for f in ("waku", "umaban", "umaban_ratio")]


def gate(num: int) -> list[float]:
    """16頭立ての馬番 → 枠番（2頭ずつ）・馬番・馬番÷頭数."""
    assert n == 16
    return [(num + 1) // 2, num, num / n]


if arg.get("gates"):
    order = arg["gates"].split(",")
    assert sorted(order) == sorted(H), set(order) ^ set(H)
    patterns = [[order.index(h) + 1 for h in H]]
    for i, num in enumerate(patterns[0]):
        X[i, gi] = gate(num)
    d["inputRows"] = [[None if np.isnan(v) else float(v) for v in r] for r in X]
    d["umaban"] = patterns[0]
else:
    patterns = [[(i + k) % n + 1 for i in range(n)] for k in range(n)]
cal = json.loads((mdir / "calibration.json").read_text(encoding="utf-8"))
out = {}
for kind, key, tot in (("", "top3", 3), ("_top2", "top2", 2), ("_win", "win", 1)):
    m = json.loads((mdir / f"model{kind}.json").read_text(encoding="utf-8"))
    assert m["features"] == F
    acc = np.zeros(n)
    for nums in patterns:
        Xk = X.copy()
        for i, num in enumerate(nums):
            Xk[i, gi] = gate(num)
        p = predict(m, Xk)
        q = 1 / (1 + np.exp(-cal[key] * np.log(p / (1 - p))))
        acc += q * tot / q.sum()
    out[key] = (acc / len(patterns)).tolist()
d["gate_avg"], d["gates_fixed"], d["model_dir"] = out, bool(arg.get("gates")), mdir.name
path.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
for i in np.argsort(-np.array(out["win"])):
    print(H[i], *(f"{k} {out[k][i] * 100:.1f}" for k in ("win", "top2", "top3")))
