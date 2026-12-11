"""過去走のレース内容3つ（ラップの形・通過順の動き・隊列の形、2026-12-11）をまとめて足した表を作る.

    cd scripts/ml && python lap_cols.py && python move_cols.py && python formation_cols.py && python content_all_cols.py
    # data/ml/cache/dataset_{lap,move,form}.npz → data/ml/cache/dataset_all3.npz（git には入れない）
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train import OUT  # noqa: E402

PARTS = ["lap", "move", "form"]


def main() -> None:
    base = dict(np.load(OUT / "cache" / "dataset.npz"))
    n0 = base["X"].shape[1]
    names = [str(x) for x in base["features"]]
    xs = [base["X"]]
    for p in PARTS:
        d = np.load(OUT / "cache" / f"dataset_{p}.npz")
        if not (d["race_id"] == base["race_id"]).all():
            raise SystemExit(f"{p} の行の並びが違う")
        xs.append(d["X"][:, n0:])
        names += [str(x) for x in d["features"][n0:]]
    base["X"] = np.hstack(xs)
    base["features"] = np.array(names)
    np.savez_compressed(OUT / "cache" / "dataset_all3.npz", **base)
    print("wrote dataset_all3.npz", base["X"].shape, file=sys.stderr)
    print("ADDED", ",".join(names[n0:]))


if __name__ == "__main__":
    main()
