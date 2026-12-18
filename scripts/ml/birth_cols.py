"""生まれ月（生年月日）の列を学習用の表に足す（2026-12-18、依頼者の案「早生まれなどは新馬・2歳に効くか」）.

    cd scripts/ml && python birth_cols.py [--ages 2]   # → data/ml/cache/dataset_bd.npz（git には入れない）

生年月日は data/pedigree/all/birthdays.json（collect_birthdays.py）。行の馬 ID は race_horses.json（race_id・馬番）。
列（--ages の年齢の行だけ。ほかの年齢・生年月日のない馬は NaN）
- bd_days  レースの日の日齢（生まれてからの日数）
- bd_rel   出走馬の中の平均（生年月日のある馬）との差（日）
- bd_rank  出走馬の中の順位の割合（0＝一番早生まれ、1＝一番遅生まれ）
レースの日より前に決まっている情報だけ（生年月日）なので、未来の情報は入らない。
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tune_params import CACHE  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
COLS = ["bd_days", "bd_rel", "bd_rank"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ages", default="2", help="列を入れる年齢（カンマ区切り）")
    ap.add_argument("--out", default=str(CACHE / "dataset_bd.npz"))
    a = ap.parse_args()
    ages = {int(x) for x in a.ages.split(",")}
    d = dict(np.load(CACHE / "dataset.npz"))
    names = [str(x) for x in d["features"]]
    X = d["X"]
    rid = d["race_id"].astype(str)
    date = d["date"].astype(str)
    um = X[:, names.index("umaban")].astype(int)
    age = X[:, names.index("age")]
    rh = json.load(open(ROOT / "data/pedigree/all/race_horses.json"))
    bd = json.load(open(ROOT / "data/pedigree/all/birthdays.json"))

    days = np.full(len(rid), np.nan, dtype=np.float32)
    for i in range(len(rid)):
        if age[i] not in ages:
            continue
        hid = rh.get(rid[i], {}).get(str(um[i]))
        b = bd.get(hid) if hid else None
        if b:
            days[i] = (dt.date.fromisoformat(date[i]) - dt.date.fromisoformat(b)).days
    rel = np.full_like(days, np.nan)
    rank = np.full_like(days, np.nan)
    groups: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(rid):
        if not np.isnan(days[i]):
            groups[r].append(i)
    for idx in groups.values():
        v = days[idx]
        rel[idx] = v - float(np.mean(v))
        if len(idx) > 1:
            order = (-v).argsort(kind="stable").argsort(kind="stable")  # 日齢が大きい（早生まれ）ほど 0
            rank[idx] = order / (len(idx) - 1)
    print(f"rows {len(rid)}, ages {sorted(ages)}: rows of those ages {int(np.isin(age, list(ages)).sum())}, with birthday {int((~np.isnan(days)).sum())}")
    d["X"] = np.hstack([X, np.stack([days, rel, rank], axis=1)]).astype(X.dtype)
    d["features"] = np.array(names + COLS)
    np.savez_compressed(a.out, **d)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
