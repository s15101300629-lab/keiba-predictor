"""記事の「前走のレースレベル」（前走の相手のうち今走の日より前に次走を走った馬の3着内率）が、今のモデルに入っているかと、
オッズに織り込まれていないかを確かめる（2026-12-10）。lv_after_n・lv_after_top3 は features.py のもの（前走の相手が前走のあと今走の前日までに走った数と3着内率）.
前走の着順は last1_finish_c（1−(着順−1)/(頭数−1)）≦0.75 を「前走で上位でない」の代わりに使う（着順そのものではない）。
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
d = np.load(ROOT / "data/ml/cache/dataset.npz"); names = [str(x) for x in d["features"]]
date = d["date"].astype(str); keep = date < "2026-11-21"
X = d["X"][keep]; y = d["label"][keep].astype(float); rid = d["race_id"][keep].astype(str); pop = d["popularity"][keep]
year = np.array([s[:4] for s in date[keep]])
col = lambda n: X[:, names.index(n)]
um = col("umaban").astype(int); n_af = col("lv_after_n"); r_af = col("lv_after_top3"); fc = col("last1_finish_c")
P = np.mean([np.load(ROOT / f"data/ml/seed_compare/tune252/今_s{s}.npz")["pred"] for s in (1, 2, 3)], axis=0)
fuku, odds = {}, {}
for p in sorted((ROOT / "data/jra-seiseki/json").glob("*/*.json")):
    for r in json.load(open(p))["races"]:
        for h in r["results"]:
            if h.get("umaban") and h.get("odds"): odds[(r["race_id"], int(h["umaban"]))] = h["odds"]
        for pay in r.get("payouts") or []:
            if pay["type"] == "複勝":
                for c, v in zip(pay["combo"], pay["payout"] if isinstance(pay["payout"], list) else [pay["payout"]]):
                    pass
        # 複勝は組ごとに別の項目のことがあるので、組と払戻を取り出す
        for pay in r.get("payouts") or []:
            if pay["type"] == "複勝":
                combo = pay["combo"]; amt = pay["payout"]
                if isinstance(combo, list) and len(combo) == 1 and not isinstance(amt, list):
                    fuku[(r["race_id"], int(combo[0]))] = amt
fk = np.array([fuku.get((a, int(b)), 0) for a, b in zip(rid, um)], dtype=float)
ok = ~np.isnan(P) & (pop != 99) & ~np.isnan(n_af) & (n_af >= 4) & ~np.isnan(fc) & (fc <= 0.75)
# 3等分の線は 2024・2025年の対象行から決める（記事と同じ手順）
base = ok & np.isin(year, ["2024", "2025"])
lo_e, hi_e = np.percentile(r_af[base], [100 / 3, 200 / 3])
print("線（前走の相手の次走の3着内率）", round(float(lo_e), 3), round(float(hi_e), 3))
grp = np.where(r_af >= hi_e, "高い", np.where(r_af <= lo_e, "低い", "普通"))
out = {}
for yr in ("2024", "2025", "2026"):
    for lo, hi, nm in [(1, 6, "1-6番人気"), (7, 99, "7番人気以下")]:
        for g in ("低い", "高い"):
            m = ok & (year == yr) & (pop >= lo) & (pop <= hi) & (grp == g)
            if m.sum() == 0: continue
            out[f"{yr} {nm} {g}"] = {"n": int(m.sum()), "3着内率": round(float(y[m].mean()), 3), "AIの予測": round(float(P[m].mean()), 3),
                                    "複勝回収率": round(float(fk[m].sum() / (100 * m.sum())), 3), "平均人気": round(float(pop[m].mean()), 2)}
print(json.dumps(out, ensure_ascii=False, indent=1))
