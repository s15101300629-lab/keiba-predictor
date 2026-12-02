"""地方の交流重賞の走に、能力指数・タイム指数・上がりの指標を付ける（2026-12-01、依頼者の判断）.

    cd scripts/ml && python collect_nar_races.py && python nar_enrich.py   # → data/nar/runs.json

地方の競馬場には JRA のような基準タイムがない。交流重賞の出走馬の多くは JRA の馬なので、その馬たちの「レース前の能力指数」を物差しにする。
- 能力指数の差は、同じレースの中ではタイム差で決まる：ab_i = c + rel_i − k×(斤量_i − 55)、rel_i = −(タイム_i − 勝ちタイム)÷距離×1000
- c（そのレースの水準）の見積もり：JRA の馬それぞれの「レース前の能力指数（同じダートの近5走の直近加重平均）− rel_i + k×(斤量−55)」の中央値 ĉ
- ĉ は「馬が平均どおりに走った」と見た値なので、JRA のダートの OP 以上のレースで、本当の c（勝ち馬の能力指数＋k×(斤量−55)）を ĉ の直線で当てて直す
  （係数は全期間の JRA のレースから作る定数。答えのラベルは使わない）
- タイム指数は ab＋k×(斤量−55)（JRA の「その日の馬場差」は0とみなす）
- 上がりの指標（netkeiba の本物の上り3F。JRA の走は推定上がり）：ag_dev＝完走馬の上がりの平均−自分、ag_rank＝上がりの順位÷完走頭数、
  early_gap＝（タイム−上がり）−その最小、fade＝自分の上がり−レースの上がり3F（ラップの最後の3つ）
- タイム差は netkeiba のタイムから（勝ち馬との差）。通過は最初と最後のコーナー
- JRA の馬が2頭未満のレースは能力指数・タイム指数なし
保存：{馬ID: {日付: {...}}}。アプリ（route.ts の narRuns）と答え合わせ（check_jra_day.nar_runs）が読む
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import features  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "jra-seiseki"
NAR = ROOT / "data" / "nar"
FIT_PRIZE = 20_000_000  # 当てはめに使う JRA のレース：ダートで1着賞金がこれ以上（OP 以上）


def wmean(vals: list[float]) -> float | None:
    """新しい順の値 → 直近加重平均（features.summarize_ability と同じ重み）."""
    if not vals:
        return None
    w = [features.AB_DECAY ** i for i in range(len(vals))]
    return sum(a * b for a, b in zip(w, vals)) / sum(w)


def main() -> None:
    races = features.load_races(DATA)
    # 馬 → ダートの (日付, 能力指数) の列
    dirt: dict[str, list[tuple[str, float]]] = defaultdict(list)
    for r in races:
        if r["surface"] != 1:
            continue
        for h in r["runners"]:
            if h.get("ab") is not None:
                dirt[h["horse"]].append((r["date"], h["ab"]))
    for v in dirt.values():
        v.sort()

    def pre_ab(horse: str, date: str) -> float | None:
        xs = [a for d, a in dirt.get(horse, []) if d < date][-features.AB_RUNS:][::-1]
        return wmean(xs)

    # 斤量の係数 k：同じレースの中で (tidx − ab) の差 = k × 斤量の差
    ks = []
    for r in races:
        hs = [h for h in r["runners"] if h.get("ab") is not None and h.get("tidx") is not None and h.get("weight")]
        for a, b in zip(hs, hs[1:]):
            if a["weight"] != b["weight"]:
                ks.append(((a["tidx"] - a["ab"]) - (b["tidx"] - b["ab"])) / (a["weight"] - b["weight"]))
    k = float(np.median(ks))

    def c_hat(field: list[tuple[str, float | None, float | None]], date: str, dist: int, win_time: float) -> tuple[float | None, int]:
        """field：(馬名, タイム, 斤量)。JRA の馬（レース前の能力指数がある馬）から c を見積もる."""
        cs = []
        for horse, t, w in field:
            a = pre_ab(horse, date)
            if a is None or t is None:
                continue
            rel = -(t - win_time) / dist * 1000
            cs.append(a - rel + k * ((w or 55.0) - 55.0))
        return (float(np.median(cs)) if len(cs) >= 2 else None), len(cs)

    # 当てはめ：JRA のダートの OP 以上
    xs, ys = [], []
    for r in races:
        if r["surface"] != 1 or not r["distance"] or (r["prize_1st"] or 0) < FIT_PRIZE or r["date"] < "2019-01-01":
            continue
        fin = [h for h in r["runners"] if h["finish"] is not None and h.get("time_sec")]
        win = [h for h in fin if h["finish"] == 1 and h.get("ab") is not None]
        if not win:
            continue
        wt = min(h["time_sec"] for h in fin)
        ch, _ = c_hat([(h["horse"], h["time_sec"], h.get("weight")) for h in fin], r["date"], r["distance"], wt)
        if ch is None:
            continue
        w = win[0]
        xs.append(ch)
        ys.append(w["ab"] + k * ((w.get("weight") or 55.0) - 55.0) + (w["time_sec"] - wt) / r["distance"] * 1000)
    b, a = np.polyfit(xs, ys, 1)
    resid = np.array(ys) - (a + b * np.array(xs))
    print(f"k={k:.4f} 当てはめ {len(xs)} レース：c = {a:.4f} + {b:.4f} × ĉ（残差の標準偏差 {resid.std():.3f}、相関 {np.corrcoef(xs, ys)[0, 1]:.3f}）",
          file=sys.stderr, flush=True)

    nar = json.loads((NAR / "races.json").read_text(encoding="utf-8"))
    out: dict[str, dict] = defaultdict(dict)
    n_ab = 0
    for rid, r in nar.items():
        dist = r["distance"]
        fin = [h for h in r["runners"] if h["finish"] is not None and h.get("time")]
        if not fin or not dist:
            continue
        wt = min(h["time"] for h in fin)
        ch, n_jra = c_hat([(features.clean_horse_name(h["horse"]), h["time"], h.get("weight")) for h in fin], r["date"], dist, wt)
        c = None if ch is None else a + b * ch
        last3 = round(sum(r["laps"][-3:]), 1) if len(r["laps"]) >= 3 else None
        ag = [h for h in fin if h.get("agari")]
        m = sum(h["agari"] for h in ag) / len(ag) if len(ag) >= 3 else None
        srt = sorted(h["agari"] for h in ag)
        e0 = min(h["time"] - h["agari"] for h in ag) if ag else None
        for h in r["runners"]:
            if not h.get("horse_id"):
                continue
            pos = [int(x) for x in (h.get("corners") or "").split("-") if x.isdigit()]
            x = {"race_id": rid, "time_diff": None, "ab": None, "tidx": None, "ag_dev": None, "ag_rank": None, "early_gap": None, "fade": None,
                 "pos_first": pos[0] if pos else None, "pos_last": pos[-1] if pos else None, "n_jra": n_jra}
            if h["finish"] is not None and h.get("time"):
                x["time_diff"] = round(h["time"] - wt, 1)
                if c is not None:
                    rel = -(h["time"] - wt) / dist * 1000
                    x["ab"] = round(c + rel - k * ((h.get("weight") or 55.0) - 55.0), 4)
                    x["tidx"] = round(x["ab"] + k * ((h.get("weight") or 55.0) - 55.0), 4)
                    n_ab += 1
                if h.get("agari") and m is not None and last3:  # 4つそろうときだけ（JRA の走と同じ。ラップがないレースは上がりの指標なし）
                    x["ag_dev"] = round(m - h["agari"], 4)
                    x["ag_rank"] = round((1 + srt.index(h["agari"])) / len(ag), 4)
                    x["early_gap"] = round(h["time"] - h["agari"] - e0, 4)
                    x["fade"] = round(h["agari"] - last3, 4)
            out[h["horse_id"]][r["date"]] = x
    meta = {"note": "地方の交流重賞の走の見積もり（scripts/ml/nar_enrich.py）", "k": round(k, 5), "fit": {"a": round(float(a), 5), "b": round(float(b), 5),
            "races": len(xs), "resid_sd": round(float(resid.std()), 4)}, "races": len(nar), "runs_with_ab": n_ab}
    (NAR / "runs.json").write_text(json.dumps({"meta": meta, "runs": out}, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False), file=sys.stderr)


if __name__ == "__main__":
    main()
