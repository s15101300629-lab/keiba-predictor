"""有馬記念：暗号化した入力を戻して、馬場の値を入れ、観点ごとの寄与（arima_why.ts）に渡す（調べもの用。2026-12-26）.
会員向けの中身を含む入力は data/ml/cache（git に入れない）にだけ書く"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ml"))
import features  # noqa: E402
from secret_files import SIDE, read  # noqa: E402
from train import DATA, OUT  # noqa: E402
features.load_baba(DATA)
mean = features.BABA_MEAN["6-0"]["2026"]
rows = json.loads(read(SIDE / "arima_202606050811.json.gz.enc"))
for g, (c, m) in {"良": (9.1, 13.5), "稍重": (8.5, 14.0)}.items():
    F = rows[g]["features"]
    for r in rows[g]["inputRows"]:
        for f, v in (("baba_cushion", c), ("baba_moist", m), ("baba_moist_rel", m - mean), ("course_letter", 0.0)):
            r[F.index(f)] = v
(OUT / "cache").mkdir(exist_ok=True)
(OUT / "cache" / "arima_why_in.json").write_text(json.dumps({g: rows[g] for g in ("良", "稍重")}), encoding="utf-8")
