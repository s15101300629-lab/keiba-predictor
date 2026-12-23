"""過去走の出遅れ・不利で損した分を、その走の能力指数・タイム指数・勝ち馬との差に足し戻して、学習用の表を作り直す（比較用。features.py は触らない。2026-12-24）.

    cd scripts/ml && python trip_fix.py なし|全部|不利 ../../data/ml/cache/dataset_trip.npz

- 直した値は、その走を過去走として使う項目の全部に入る：能力指数・タイム指数・調子（タイム差）・レーティング・
  出走レースレベル（相手の能力指数・レーティング）・条件適性など。着順・答え（3着以内）は直さない
- 損した分（1000m あたりの秒）：備考の種類×距離の帯ごとに、同じ馬・同じ芝ダの前後2走（備考なし）の能力指数との差の平均（上下10%を除く）から、
  備考なしの走の同じ差を引いたもの。2023年までの走で決める（予測する 2024年〜は使わない）
- なし：直さない（今の本番と同じ）／全部：下の5種類／不利：躓く・アオると、道中・直線の不利だけ
  （次走の能力指数の回帰で、足し戻すと当たりが良くなった種類。出遅れ・出脚鈍いは次走でも繰り返し、足し戻す量が0以下だった）
入力：data/training-times/<年>.jsonl・data/remarks-member/<年>.jsonl（暗号化してコミットしてあるので、先に戻す。training-compare.yml）
"""

from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

import cache_dataset
import features
from training_cols import load_jsonl

KINDS = {
    "なし": (),
    "全部": ("出遅れ", "出脚鈍い", "躓く・アオる", "スタート直後の不利", "道中・直線の不利"),
    "不利": ("躓く・アオる", "道中・直線の不利"),
}
MEASURE_UNTIL = "2023-12-31"
NEAR = 2  # 前後の走の数
TRIM = 0.1


def kinds_of(text: str) -> set[str]:
    out = set()
    for w in text.replace("・", " ").split():
        if w == "出遅れ":
            out.add("出遅れ")
        elif w == "出脚鈍い":
            out.add("出脚鈍い")
        elif w in ("躓く", "アオル", "アオる"):
            out.add("躓く・アオる")
        elif w[0] == "S":
            out.add("スタート直後の不利")
        elif "不利" in w or "接触" in w:
            out.add("道中・直線の不利")
    return out


def band(distance: int) -> int:
    return 0 if distance <= 1400 else 1 if distance <= 1800 else 2


def trimmed_mean(xs: list[float]) -> float:
    xs = sorted(xs)
    cut = int(len(xs) * TRIM)
    xs = xs[cut:len(xs) - cut]
    return sum(xs) / len(xs)


def measure(races: list[dict]) -> dict[tuple[str, int], float]:
    """（備考の種類, 距離の帯）→ 損した分（1000m あたりの秒。0以上）."""
    runs: dict[tuple, list[tuple]] = defaultdict(list)
    for r in races:
        if r["date"] <= MEASURE_UNTIL:
            for h in r["runners"]:
                if h["ab"] is not None:
                    runs[(h["horse"], r["surface"])].append((h["ab"], h["trip"], band(r["distance"])))
    diff: dict[tuple, list[float]] = defaultdict(list)
    for xs in runs.values():
        for i, (ab, kinds, b) in enumerate(xs):
            near = [x[0] for j, x in enumerate(xs[max(0, i - NEAR):i + NEAR + 1], max(0, i - NEAR)) if j != i and not x[1]]
            if near:
                for k in kinds or {""}:
                    diff[(k, b)].append(ab - sum(near) / len(near))
    base = {b: trimmed_mean(diff[("", b)]) for b in range(3)}
    return {(k, b): max(0.0, base[b] - trimmed_mean(diff[(k, b)])) for k in KINDS["全部"] for b in range(3)}


def apply(races: list[dict], use: tuple[str, ...]) -> None:
    remarks = {rid: {h["umaban"]: h["remark"] or "" for h in hs} for rid, hs in load_jsonl("remarks-member").items()}
    n_missing = 0
    for r in races:
        texts = remarks.get(r["race_id"])
        n_missing += texts is None
        for h in r["runners"]:
            h["trip"] = kinds_of((texts or {}).get(h.get("umaban"), ""))
    if n_missing > 0.01 * len(races):
        raise SystemExit(f"備考のないレースが多い：{n_missing}/{len(races)}")
    loss = measure(races)
    for (k, b), v in loss.items():
        print(k, ("〜1400", "1500〜1800", "1900〜")[b], round(v, 4), "使う" if k in use else "使わない", file=sys.stderr)
    n = 0
    for r in races:
        for h in r["runners"]:
            v = max((loss[(k, band(r["distance"]))] for k in h["trip"] if k in use), default=0.0)
            if v <= 0:
                continue
            n += 1
            for key in ("ab", "tidx"):
                if h[key] is not None:
                    h[key] = round(h[key] + v, 4)
            if h["time_diff"]:
                h["time_diff"] = max(0.0, h["time_diff"] - v * r["distance"] / 1000)
    print(f"直した走 {n}、備考のないレース {n_missing}", file=sys.stderr, flush=True)


def main() -> None:
    use = KINDS[sys.argv[1]]
    original = features.load_races

    def load_races(data_root: Path) -> list[dict]:
        races = original(data_root)
        apply(races, use)
        return races

    features.load_races = load_races  # build_dataset はこれを呼ぶ
    sys.argv = [sys.argv[0], sys.argv[2]]
    cache_dataset.main()


if __name__ == "__main__":
    main()
