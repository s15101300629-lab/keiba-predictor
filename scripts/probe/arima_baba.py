"""有馬記念：馬場（良・稍重・重）×クッション値・含水率を入れて確率を出す（調べもの用。2026-12-25）.

    python scripts/probe/arima_baba.py   # data/ml/probe/202606050811_rows[_馬場].json を読む

- 良・稍重の値は、中山で金曜のクッション値が 8.8 以下だった週の、日曜の値から置いた想定。重は 12-25 10:30 の JRA の測定値そのまま
- 使用コースは A（JRA の馬場情報）。含水率の平均との差は features.BABA_MEAN と同じ計算
"""
import json, subprocess, sys, tempfile
from pathlib import Path
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / "scripts" / "ml"))
import features  # noqa: E402
features.load_baba(R / "data" / "jra-seiseki")
MEAN = features.BABA_MEAN["6-0"]["2026"]
P = R / "data" / "ml" / "probe"
CASES = [("良", None), ("良", (9.1, 13.5)), ("稍重", (8.5, 14.0)), ("重", (7.7, 14.5)), ("良", (7.7, 14.5)), ("稍重", None), ("重", None)]
out = {"mean_moist": MEAN, "cases": []}
gates = "クロワデュノール,ダノンデサイル,エコロディノス,アドマイヤテラ,ファミリータイム,ヴェルテンベルク,コスモキュランダ,メイショウタバル,スティンガーグラス,マスカレードボール,レガレイラ,ヘデントール,ロブチェン,ジュウリョクピエロ,バステール,ゴリアット"
for going, v in CASES:
    p = P / f"202606050811_rows_{going}.json"
    if not p.exists():
        p = P / "202606050811_rows.json"
        if going != "良":
            continue
    d = json.loads(p.read_text(encoding="utf-8")); F = d["features"]
    if v:
        for r in d["inputRows"]:
            for k, x in (("baba_cushion", v[0]), ("baba_moist", v[1]), ("baba_moist_rel", v[1] - MEAN), ("course_letter", 0.0)):
                r[F.index(k)] = x
    with tempfile.TemporaryDirectory() as t:
        q = Path(t) / "r.json"; q.write_text(json.dumps(d), encoding="utf-8")
        subprocess.run([sys.executable, str(R / "scripts/probe/arima_predict.py"), f"--rows={q}", f"--gates={gates}"], check=True, capture_output=True)
        g = json.loads(q.read_text(encoding="utf-8"))
    res = {h: [round(g["gate_avg"][k][i] * 100, 1) for k in ("win", "top2", "top3")] for i, h in enumerate(g["horses"])}
    out["cases"].append({"going": going, "cushion_moist": v, "probs": res})
    print(going, v, " ".join(f"{h[:4]}{x[0]}/{x[2]}" for h, x in sorted(res.items(), key=lambda t: -t[1][0])))
(P / "arima_baba.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
