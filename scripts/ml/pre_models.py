"""調教タイムの公開前（前日13時ごろまで）・会員のページが読めないときに使うモデル一式を作る（2026-12-23）.

    cd scripts/ml && python pre_models.py   # → data/ml/pre/（train.py のあと。学習用の表は train.py が作った rows.pkl を使う）

- 入力は会員向けの列（MEMBER_FEATURES：調教タイム・厩舎コメントの印）を除いた項目。作り方は本番と同じ（train.py・train_longshot.py・backtest_value.py をそのまま使う）
- 1つのモデルで兼ねる形（学習データの一部で調教タイムを欠けにする）は、先に決めた基準に届かなかった
  （training_mask.py、docs/history.md「調教タイムを本番に入れる」）
- 履歴（store.json）は本番と共通
"""

from __future__ import annotations

import json
import sys

import backtest_value as bv

VALUE_YEARS = list(bv.PRED_YEARS)  # train_longshot を読み込むと 2020年〜に変わるので、係数の当てはめ用に元の年を取っておく
import train  # noqa: E402
import train_longshot as tl  # noqa: E402
from dataset_cache import build_dataset_cached  # noqa: E402
from features import FEATURES  # noqa: E402
from comment_feats import MEMBER_FEATURES  # noqa: E402

PRE = train.OUT / "pre"


def main() -> None:
    PRE.mkdir(parents=True, exist_ok=True)
    feats = [f for f in FEATURES if f not in MEMBER_FEATURES]
    for mod in (train, bv, tl):
        mod.FEATURES, mod.OUT = feats, PRE
    rows = [r for r in build_dataset_cached(train.DATA) if r["date"] >= train.TRAIN_FROM]
    test_year = max(r["date"] for r in rows)[:4]
    metrics = {"test_year": test_year, "n_features": len(feats),
               "targets": train.train_extra_targets(rows, test_year, {"model": 3, "model_win": 1, "model_top2": 2})}
    (PRE / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    del rows
    tl.main()  # 年ごとの予測を作って data/ml/pre/cache にためる
    bv.PRED_YEARS = VALUE_YEARS
    bv.TEMPS.clear()
    bv.main()
    print(f"wrote {PRE}（{len(feats)}項目）", file=sys.stderr)


if __name__ == "__main__":
    main()
