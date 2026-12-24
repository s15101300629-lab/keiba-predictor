"""調教タイムの特徴量の一致テストの材料（parity_training.ts が読む）。会員向けの中身なので出力は git に入れない.

    cd scripts/ml && python parity_training.py [調教タイムの .jsonl のある場所] && npx tsx parity_training.ts

最後の開催日を、その前日までの平均・前走の値で計算した結果（Python）を data/ml/cache/parity_training.json に書く
"""

import csv
import json
import math
import sys
from itertools import groupby
from pathlib import Path

from training_feats import TrainingState

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data/training-times"
    dates = {r["race_id"]: r["date"] for p in (ROOT / "data/jra-seiseki/csv").glob("*/races.csv") for r in csv.DictReader(p.open(encoding="utf-8"))}
    # 全年を読むとメモリも時間も要るので、最後の2年で平均を作る（アプリとの一致を見るだけなので値は本番と違ってよい）
    races = [json.loads(line) for p in sorted(src.glob("*.jsonl"))[-2:] for line in p.open(encoding="utf-8")]
    races.sort(key=lambda r: (dates[r["race_id"]], r["race_id"]))
    state, days = TrainingState(), [(d, list(g)) for d, g in groupby(races, key=lambda r: dates[r["race_id"]])]
    n_test = 6  # 最後の6日。日ごとに state が変わるので、日ごとに書く
    out = []
    for i, (d, rs) in enumerate(days):
        test = i >= len(days) - n_test
        exported = json.loads(json.dumps(state.export())) if test else None
        res = [(r, state.field(r["horses"], d)) for r in rs]
        if test:
            ids = {h["horse_id"] for r in rs for h in r["horses"]}
            exported["past"] = {k: v for k, v in exported["past"].items() if k in ids}
            out.append({"date": d, "state": exported, "races": [
                {"race_id": r["race_id"], "horses": r["horses"],
                 "features": {u: {k: None if math.isnan(v) else v for k, v in f.items()} for u, f in field.items()}} for r, field in res]})
        state.commit(d)
    path = ROOT / "data/ml/cache/parity_training.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print(f"{len(out)}日 {sum(len(x['races']) for x in out)}レース")


if __name__ == "__main__":
    main()
