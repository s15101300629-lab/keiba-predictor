"""調教タイム・備考（netkeiba の会員向け）の新しい列を、学習用の表に足す（比較用。features.py は触らない。2026-12-22）.

    cd scripts/ml && python training_cols.py            # dataset.npz ＋ 新しい列 → data/ml/cache/dataset_tt.npz（git には入れない）
    python seed_compare.py fit TAG 名前 SEED --dataset ../../data/ml/cache/dataset_tt.npz --drop "$(python training_cols.py drop tt,rm)"

入力：data/training-times/<年>.jsonl（collect_training_times.py）・data/remarks-member/<年>.jsonl（collect_remarks_member.py）。
      どちらも暗号化してコミットしてあるので、先に戻す（training-compare.yml）
どの列も、そのレースの日より前に分かることだけで作る
- tt（調教タイム）：そのレースのページにある調教（全部レースの日より前）。時計は「同じコース・馬場」「同じコース・馬場・追い方」の
  前日までの平均・標準偏差からの差（速いほど＋）。出走馬の中の差・順位、その馬の前走までの最終追切との差も
- rm（備考）：過去走の備考だけ（今回の備考は使わない）
"""

from __future__ import annotations

import csv
import json
import re
import sys
from collections import defaultdict
from itertools import groupby
from pathlib import Path

import numpy as np

from training_feats import NAN, TT_FEATURES, TrainingState, TrainingTimes, mean

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data/ml/cache"

GROUPS = {
    "tt": TT_FEATURES,
    "rm": ["rm_slow_last1", "rm_slow_n5", "rm_slow_rate", "rm_block_last1", "rm_block_n5", "rm_any_last1", "rm_slow_field"],
}
COLS = [c for g in GROUPS.values() for c in g]

SLOW = re.compile("出遅|出脚|アオ|躓|S不利|S接触|Sヨレ|Ｓ")  # スタートでの遅れ・不利
BLOCK = re.compile(r"(?:角|直線|向正面|道中|正面)[^・ ]*(?:不利|接触|包|狭|詰)")  # 走っている間の不利


def load_jsonl(d: str) -> dict[str, list[dict]]:
    out = {}
    for path in sorted((ROOT / "data" / d).glob("*.jsonl")):
        for line in path.open(encoding="utf-8"):
            r = json.loads(line)
            out[r["race_id"]] = r["horses"]
    return out


def build() -> dict[str, list[float]]:
    times, remarks = TrainingTimes(ROOT / "data/training-times"), load_jsonl("remarks-member")
    races = []
    for path in sorted((ROOT / "data/jra-seiseki/csv").glob("*/races.csv")):
        races += [(r["date"], r["race_id"]) for r in csv.DictReader(path.open(encoding="utf-8")) if r["surface"] in ("芝", "ダート")]
    races.sort()
    print(f"races {len(races)} remarks {len(remarks)}", file=sys.stderr, flush=True)
    state = TrainingState()
    past_rm: dict[str, list[str]] = defaultdict(list)
    out: dict[str, list[float]] = {}
    for date, same_day in groupby(races, key=lambda x: x[0]):
        later = []
        for _, rid in same_day:
            horses = times.get(rid)
            field = state.field(horses, date)
            rm = remarks.get(rid, [])
            ids = {h["umaban"]: h["horse_id"] for h in [*(h for h in horses if not h.get("cancel")), *rm] if h["umaban"]}
            slow = {}
            for um, hid in ids.items():
                g = dict.fromkeys(GROUPS["rm"], NAN)
                p = past_rm.get(hid)
                if p:
                    sl, bl = [bool(SLOW.search(x)) for x in p], [bool(BLOCK.search(x)) for x in p]
                    g.update(rm_slow_last1=float(sl[-1]), rm_slow_n5=float(sum(sl[-5:])), rm_slow_rate=(sum(sl) + 0.6) / (len(sl) + 3),
                             rm_block_last1=float(bl[-1]), rm_block_n5=float(sum(bl[-5:])), rm_any_last1=float(bool(p[-1])))
                    slow[um] = g["rm_slow_rate"]
                field.setdefault(um, dict.fromkeys(GROUPS["tt"], NAN)).update(g)
            m = mean(sorted(slow.values()))
            for um, v in slow.items():
                field[um]["rm_slow_field"] = v - m
            for h in rm:
                if h["finish"] and h["horse_id"] and h["finish"] not in ("取", "除", "取消", "除外"):
                    later.append((h["horse_id"], h["remark"] or ""))
            for um, f in field.items():
                out[f"{rid}-{um}"] = [f.get(c, NAN) for c in COLS]
        # この日のものは、次の日から使う
        state.commit(date)
        for hid, text in later:
            past_rm[hid].append(text)
    print(f"調教 {state.n_all}本、レースの日以後で捨てたもの {state.n_late}本", file=sys.stderr, flush=True)
    if state.n_late > 0.001 * state.n_all:
        raise SystemExit("レースの日以後の調教が多すぎる。取り方を確かめる")
    return out


def main() -> None:
    if len(sys.argv) > 2 and sys.argv[1] == "drop":
        print(",".join(c for g in sys.argv[2].split(",") for c in GROUPS[g]))
        return
    cols = build()
    d = dict(np.load(CACHE / "dataset.npz"))
    names = [str(x) for x in d["features"]]
    um = d["X"][:, names.index("umaban")].astype(int)
    empty = [NAN] * len(COLS)
    add = np.array([cols.get(f"{r}-{u}", empty) for r, u in zip(d["race_id"].astype(str), um)], dtype=np.float32)
    year = np.array([x[:4] for x in d["date"].astype(str)])
    for y in sorted(set(year)):
        m = year == y
        print(y, int(m.sum()), "調教あり", round(float((~np.isnan(add[m, COLS.index("tt_fin_days")])).mean()), 4),
              "備考の過去走あり", round(float((~np.isnan(add[m, COLS.index("rm_slow_rate")])).mean()), 4), file=sys.stderr)
    # 本番の項目に入っている列（表は鍵なしで作るので全部欠け）は、ここで作った値に置き換える
    old = [k for k, n in enumerate(names) if n not in COLS]
    d["X"] = np.hstack([d["X"][:, old], add.astype(d["X"].dtype)])
    d["features"] = np.array([*(names[k] for k in old), *COLS])
    np.savez_compressed(CACHE / "dataset_tt.npz", **d)
    print(f"wrote dataset_tt.npz {d['X'].shape}", file=sys.stderr)


if __name__ == "__main__":
    main()
