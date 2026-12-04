"""人気（単勝オッズの順位）の決め方を1つにそろえる（2026-12-04）.

- 単勝オッズの低い順。同じオッズは馬番の小さい順（画面の app/lib/longshot.ts・raceBets.ts と同じ）
- 前は np.argsort(kind="stable") で、同じオッズの馬が成績表の行の並び（＝着順）で並んでいた（答えを少し見ていた）
"""

from __future__ import annotations

import numpy as np


def odds_popularity(odds: np.ndarray, umaban: np.ndarray, gs) -> np.ndarray:
    """gs：レースごとの行の添字. 返り値：各行の人気（1〜）."""
    pop = np.zeros(len(odds), int)
    for g in gs:
        order = np.lexsort((umaban[g], odds[g]))  # 最後のキーが主（オッズ）、同じなら馬番
        pop[g[order]] = np.arange(1, len(g) + 1)
    return pop


def popularity(d) -> np.ndarray:
    """backtest_value.prepare の戻り値から."""
    return odds_popularity(d["odds"], d["umaban"], d["gs"])
