"""厩舎コメントの評価の印（netkeiba の会員向け。新馬戦と特別レースだけ）の特徴量。app/lib/ml/comment.ts と同じ定義（一致テスト parity_comment.ts）。2026-12-25.

- 印ごとの3着内率（前日まで。全体の率へ縮める）、出走馬の中の差・順位、その馬の前回の印の率との差。本文は使わない
- 入力の horses は collect_comments.parse の形（data/comments-member/<年>.jsonl の horses）。コメントのないレースは全部欠け
- 比較に使った comment_cols.py の mark と同じ値
- 使い方：state = CommentState()、日ごとに state.field(horses, 出走馬の {馬番: 3着以内か}) を全レースで計算してから state.commit()
"""

from __future__ import annotations

import math
from collections import defaultdict

from training_feats import NAN, TT_FEATURES, mean

CM_FEATURES = ["cm_mark_rate", "cm_mark_rel", "cm_mark_rank", "cm_mark_prev_diff"]
MEMBER_FEATURES = TT_FEATURES + CM_FEATURES  # 会員向けの中身から作った列（平文でコミットしない。公開前用のモデル data/ml/pre には入れない）
MARK_K = 50.0


class CommentState:
    """前日までの印ごとの [出走数, 3着以内] と、馬ごとの前回の印の率."""

    def __init__(self) -> None:
        self.marks: dict[int, list[int]] = defaultdict(lambda: [0, 0])
        self.total = [0, 0]  # コメントのあるレースの出走馬全部（印のない馬も）
        self.prev: dict[str, float] = {}
        self.later: list[tuple] = []

    def rate(self, mark: int | None) -> float:
        if mark is None or not self.total[0]:
            return NAN
        n, t = self.marks.get(mark, (0, 0))
        return (t + MARK_K * self.total[1] / self.total[0]) / (n + MARK_K)

    def field(self, horses: list[dict], runners: dict[int, int]) -> dict[int, dict[str, float]]:
        """1レースの 馬番 → CM_FEATURES の値。runners：出走馬（取消・除外を除く）の 馬番 → 3着以内なら 1（値は commit() のあとにだけ使う）."""
        if not horses:
            return {}
        by = {h["umaban"]: h for h in horses}
        out: dict[int, dict[str, float]] = {}
        for um, top3 in runners.items():
            h = by.get(um) or {}
            mark, hid = h.get("mark"), h.get("horse_id")
            v = self.rate(mark)
            out[um] = {"cm_mark_rate": v, "cm_mark_prev_diff": v - self.prev.get(hid, NAN)}
            self.later.append((mark, hid, v, top3))
        ok = sorted(f["cm_mark_rate"] for f in out.values() if not math.isnan(f["cm_mark_rate"]))
        m = mean(ok)
        for f in out.values():
            v = f["cm_mark_rate"]
            f["cm_mark_rel"] = v - m
            f["cm_mark_rank"] = NAN if math.isnan(v) else (sum(x > v for x in ok) + 1) / len(ok)
        return out

    def commit(self) -> None:
        """field() したレースの分を足す（次の開催日から使われる）."""
        for mark, hid, v, top3 in self.later:
            self.total[0] += 1
            self.total[1] += top3
            if mark is not None:
                self.marks[mark][0] += 1
                self.marks[mark][1] += top3
            if hid:
                self.prev[hid] = v
        self.later = []

    def export(self) -> dict:
        """アプリ用（training_state.json.gz.enc の "comment"。暗号化して置く）."""
        return {"marks": {str(k): v for k, v in self.marks.items()}, "total": self.total,
                "prev": {k: v for k, v in self.prev.items() if not math.isnan(v)}}
