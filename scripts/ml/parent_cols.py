"""父・母父の本人の競走成績（2026-12-14、依頼者の指示「父・母父だけで試す」）の新しい列を作り、学習用の表に足した表を作る.

    cd scripts/ml && python parent_cols.py   # data/ml/cache/dataset.npz → data/ml/cache/dataset_par.npz（git には入れない）

features.py は触らない（採用が決まってから features.py/ts に移す）。列は行の鍵「race_id-馬番」で dataset.npz に合わせる。
父・母父は data/pedigree/all（2019年〜のレースの出走馬。2018年の行は欠損）。本人の成績は data/pedigree/parent_record.json
（collect_parent_record.py）。親の現役は子の出走より前に終わっているので、レースの日で区切らない。
netkeiba に記録がない（出走 0・取れない）親と、中央・地方の賞金が0（海外だけで走った）親は欠損。

列（PAR_COLS。f＝父、mf＝母父）
- par_{f,mf}_prize：log1p(中央＋地方の獲得賞金・万円)
- par_{f,mf}_wins：勝ち数
- par_{f,mf}_winrate：勝率
- par_{f,mf}_g1w：G1 の勝ち数（海外の G1 を含む。Jpn1 も足す）
- par_{f,mf}_gw：重賞の勝ち数（G1〜G3・Jpn1〜3）
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train import DATA, OUT  # noqa: E402

NAN = float("nan")
SIDES = ["f", "mf"]
KINDS = ["prize", "wins", "winrate", "g1w", "gw"]
PAR_COLS = [f"par_{s}_{k}" for s in SIDES for k in KINDS]


def values(rec: dict | None) -> list[float]:
    if not rec or rec.get("status") != "ok" or not rec.get("starts"):
        return [NAN] * len(KINDS)
    prize = (rec.get("prize_c") or 0) + (rec.get("prize_l") or 0)
    if prize <= 0:  # 海外だけで走った馬は netkeiba の賞金が0で戦績も一部だけ（ハービンジャーなど）→ 欠損
        return [NAN] * len(KINDS)
    g1 = rec.get("g1w", 0) + rec.get("jpn1w", 0)
    gw = g1 + rec.get("g2w", 0) + rec.get("g3w", 0) + rec.get("jpn23w", 0)
    return [math.log1p(prize), float(rec.get("wins") or 0), (rec.get("wins") or 0) / rec["starts"], float(g1), float(gw)]


def main() -> None:
    rh = json.loads((DATA.parent / "pedigree" / "all" / "race_horses.json").read_text(encoding="utf-8"))
    horses = json.loads((DATA.parent / "pedigree" / "all" / "horses.json").read_text(encoding="utf-8"))
    rec = json.loads((DATA.parent / "pedigree" / "parent_record.json").read_text(encoding="utf-8"))
    src = OUT / "cache" / "dataset.npz"
    if not src.exists():
        # 手元の確かめ用：エリ女の値だけ出す
        for u, hid in sorted(rh.get("202608050411", {}).items(), key=lambda x: int(x[0])):
            ped = horses.get(hid) or {}
            print(u, [(ped.get(k) or [None, None])[1] for k in ("F", "MF")],
                  [round(x, 2) for k in ("F", "MF") for x in values(rec.get((ped.get(k) or [None])[0]))])
        return
    d = dict(np.load(src))
    names = [str(x) for x in d["features"]]
    um = d["X"][:, names.index("umaban")].astype(int)
    cache: dict[str, list[float]] = {}
    add = np.full((len(um), len(PAR_COLS)), NAN, dtype=d["X"].dtype)
    for i, (rid, u) in enumerate(zip(d["race_id"].astype(str), um)):
        hid = rh.get(rid, {}).get(str(int(u)))
        if not hid:
            continue
        if hid not in cache:
            ped = horses.get(hid) or {}
            cache[hid] = [x for k in ("F", "MF") for x in values(rec.get((ped.get(k) or [None])[0]))]
        add[i] = cache[hid]
    d["X"] = np.hstack([d["X"], add])
    d["features"] = np.array(names + PAR_COLS)
    dst = OUT / "cache" / "dataset_par.npz"
    np.savez_compressed(dst, **d)
    print(f"wrote {dst} rows {len(um)}", file=sys.stderr)
    year = np.array([s[:4] for s in d["date"].astype(str)])
    for j, c in enumerate(PAR_COLS):
        v = add[:, j]
        print(c, "欠損", round(float(np.isnan(v).mean()), 3), "2020年〜の欠損", round(float(np.isnan(v[year >= "2020"]).mean()), 3),
              "平均", round(float(np.nanmean(v)), 3), file=sys.stderr)


if __name__ == "__main__":
    main()
