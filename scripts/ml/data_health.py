"""入力データの健康診断（2026-12-07、依頼者の質問）。診断だけで、データ・モデルは直さない.

    cd scripts/ml && python data_health.py [dataset.npz]   # → data/ml/data_health.json

- 成績表（data/jra-seiseki/csv）：重複、欠け、値の範囲、表記ゆれ、障害の特別レースが「芝」になっているもの
- 馬の名前と netkeiba の馬ID（data/pedigree/all/race_horses.json）：同じ名前の別の馬・同じ馬の別の名前
- 学習の表（cache_dataset.py の npz。指定したときだけ）：項目ごとの年別の欠け・同じ中身の列・極端な値
  （血統の9項目は runner_features.csv が Actions の中でしか作られないので、手元の表では全部欠ける。drift の feature_stats.json で見る）
"""

from __future__ import annotations

import collections
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import clean_horse_name, norm_jockey, norm_owner  # noqa: E402

ROOT = Path(__file__).resolve().parents[2] / "data"
JUMP_COURSES = {"芝", "芝・ダート", "芝・外内", "芝・内外", "芝・外"}  # 平地の芝は必ず 右・左・直線 が付く


def load(kind: str) -> pd.DataFrame:
    return pd.concat([pd.read_csv(p, dtype=str, keep_default_na=False) for p in sorted((ROOT / "jra-seiseki" / "csv").glob(f"*/{kind}.csv"))])


def raw_checks(R: pd.DataFrame, C: pd.DataFrame) -> dict:
    out: dict = {"results": len(R), "races": len(C)}
    out["dup"] = {"race_umaban": int(R.duplicated(["race_id", "umaban"]).sum()), "race_horse": int(R.duplicated(["race_id", "horse"]).sum()),
                  "race_id": int(C.duplicated("race_id").sum())}
    ok = R[R.status == ""]
    y = ok.date.str[:4]
    out["missing_by_year"] = {c: {k: round(float(v), 4) for k, v in (ok[c] == "").groupby(y).mean().items()}
                              for c in ["body_weight", "body_weight_diff", "time_sec", "odds", "popularity", "corner_positions", "jockey", "trainer"]}
    rng = {}
    for c in ["time_sec", "odds", "popularity", "body_weight", "body_weight_diff", "weight", "age"]:
        x = pd.to_numeric(ok[c].replace("", None), errors="coerce")
        rng[c] = {"non_numeric": int(((ok[c] != "") & x.isna()).sum()), "min": float(x.min()), "max": float(x.max())}
    out["ranges"] = rng
    flat = ok[ok.surface.isin(["芝", "ダート"]) & (ok.time_sec != "")]
    v = pd.to_numeric(flat.distance) / pd.to_numeric(flat.time_sec)
    out["slow_runs"] = flat.assign(v=v).sort_values("v").head(5)[["race_id", "horse", "distance", "time"]].values.tolist()
    jump = C[(C.surface == "芝") & C.course.isin(JUMP_COURSES)]
    out["jump_as_turf"] = {"races": len(jump), "runs": int(R.race_id.isin(jump.race_id).sum()), "names": collections.Counter(jump.race_name).most_common(5)}
    out["empty_surface"] = C[C.surface == ""][["race_id", "race_name", "distance"]].values.tolist()
    out["repeated_names"] = R[R.horse.str.len() > 20].race_id.value_counts().to_dict()
    for col in ["owner", "breeder"]:
        c = collections.Counter(R[col].map(norm_owner))
        by = collections.defaultdict(list)
        for x in c:
            if len(x) >= 4:
                by[x[:4]].append(x)
        ext = [(a, b) for v_ in by.values() for a in v_ for b in v_ if a != b and b.startswith(a) and len(b) - len(a) >= 2 and c[b] < c[a]]
        out[f"{col}_extra_suffix"] = {"names": len({b for _, b in ext}), "runs": sum(c[b] for b in {b for _, b in ext}), "examples": ext[:5]}
    j = pd.Series(R.jockey.unique())
    g = j.groupby(j.map(norm_jockey)).apply(list)
    out["jockey_variants_after_norm"] = int((g.map(len) > 1).sum())
    return out


def identity_checks(R: pd.DataFrame) -> dict:
    rh = json.loads((ROOT / "pedigree" / "all" / "race_horses.json").read_text(encoding="utf-8"))
    F = R[R.surface.isin(["芝", "ダート"]) & ~R.status.isin(["取消", "除外"])].sort_values(["date", "race_id"])
    seen: dict = collections.defaultdict(set)
    names: dict = collections.defaultdict(set)
    conf, split = [], []
    for name, rid, um, dt in zip(F.horse.map(clean_horse_name), F.race_id, F.umaban, F.date):
        hid = rh.get(rid, {}).get(str(int(um)))
        if hid and any(x != hid for x in seen[name]):
            conf.append((dt, name, rid))
        if hid:
            if names[hid] and name not in names[hid]:
                split.append((dt, name, sorted(names[hid])[0]))
            names[hid].add(name)
            seen[name].add(hid)
    return {"same_name_other_horse_rows": len(conf), "by_year": dict(collections.Counter(d[:4] for d, _, _ in conf)), "examples": conf[-5:],
            "names_with_2_ids": sum(1 for s in seen.values() if len(s) > 1), "ids_with_2_names": sum(1 for s in names.values() if len(s) > 1),
            "renamed_first_rows": len(split), "renamed_examples": split[-5:]}


def dataset_checks(path: str) -> dict:
    d = np.load(path)
    X, F = d["X"], [str(f) for f in d["features"]]
    y = np.array([s[:4] for s in d["date"].astype(str)])
    M = np.isnan(X)
    years = sorted(set(y))
    miss = {f: [round(float(M[y == yy, j].mean()), 4) for yy in years] for j, f in enumerate(F)}
    tot = M.mean(0)
    seen, dup = {}, []
    for j, f in enumerate(F):
        k = np.nan_to_num(X[:, j], nan=-9.87654).tobytes()
        (dup.append((seen[k], f)) if k in seen else seen.__setitem__(k, f))
    ext = {}
    for j, f in enumerate(F):
        v = X[~M[:, j], j]
        if len(v) < 100:
            continue
        q1, q2, q3 = np.percentile(v, [25, 50, 75])
        if q3 > q1 and (n := int((np.abs(v - q2) > 20 * (q3 - q1)).sum())):
            ext[f] = {"n": n, "min": float(v.min()), "max": float(v.max())}
    return {"rows": int(len(X)), "years": years, "inf": int(np.isinf(X).sum()),
            "missing_bins": {"0": int((tot == 0).sum()), "<1%": int(((tot > 0) & (tot < .01)).sum()), "1-10%": int(((tot >= .01) & (tot < .1)).sum()),
                             "10-30%": int(((tot >= .1) & (tot < .3)).sum()), ">=30%": int((tot >= .3).sum())},
            "missing_by_year": miss, "same_columns": dup, "extreme_20iqr": ext}


def main() -> None:
    R, C = load("results"), load("races")
    out = {"raw": raw_checks(R, C), "identity": identity_checks(R)}
    if len(sys.argv) > 1:
        out["dataset"] = dataset_checks(sys.argv[1])
    path = ROOT / "ml" / "data_health.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in out["raw"].items() if k in ("dup", "jump_as_turf", "repeated_names")}, ensure_ascii=False, default=str))
    print(json.dumps({k: v for k, v in out["identity"].items() if "example" not in k}, ensure_ascii=False))


if __name__ == "__main__":
    main()
