"""厩舎コメントの印の特徴量の一致テストの材料（parity_comment.ts が読む）。会員向けの中身なので出力は git に入れない.

    cd scripts/ml && python parity_comment.py && node --experimental-strip-types parity_comment.ts

最後の6日を、その前日までの集計で計算した結果（Python）を data/ml/cache/parity_comment.json に書く
"""

import csv
import json
import math
from itertools import groupby

from comment_feats import CommentState
from features import load_member_comments
from train import DATA

N_TEST = 6


def main() -> None:
    comments = load_member_comments(DATA)
    races: dict[tuple[str, str], dict[int, int]] = {}
    for p in sorted((DATA / "csv").glob("*/results.csv")):
        for r in csv.DictReader(p.open(encoding="utf-8")):
            if r["race_id"] in comments and r["status"] not in ("取消", "除外") and r["umaban"]:
                races.setdefault((r["date"], r["race_id"]), {})[int(r["umaban"])] = int(r["finish"].isdigit() and int(r["finish"]) <= 3)
    days = [(d, list(g)) for d, g in groupby(sorted(races), key=lambda x: x[0])]
    state, out = CommentState(), []
    for i, (d, keys) in enumerate(days):
        exported = json.loads(json.dumps(state.export())) if i >= len(days) - N_TEST else None
        res = [(rid, state.field(comments[rid], races[d, rid])) for _, rid in keys]
        if exported:
            out.append({"date": d, "state": exported, "races": [
                {"race_id": rid, "horses": comments[rid], "runners": list(races[d, rid]),
                 "features": {u: {k: None if math.isnan(v) else v for k, v in f.items()} for u, f in field.items()}} for rid, field in res]})
        state.commit()
    path = DATA.parent / "ml/cache/parity_comment.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print(f"{len(out)}日 {sum(len(x['races']) for x in out)}レース")


if __name__ == "__main__":
    main()
