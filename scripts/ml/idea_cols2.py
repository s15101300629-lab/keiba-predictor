"""精度を上げる案・2回目（2026-12-08）の新しい列を作る。features.py は触らない.

    cd scripts/ml && python idea_cols2.py   # → data/ml/cache/idea_cols2.npz（git には入れない）

行は (race_id, 馬番) で持つ。idea_compare.py が dataset.npz の行に (race_id, 馬番) で合わせる（なければ欠損）。
どの列も、そのレースの日より前の情報だけで作る（同じ日の他のレースは使わない。今回のレースの確定オッズ・人気も使わない）。

まとまり（GROUPS）
- skill   騎手・調教師が、市場の見積もりより3着以内に入れたか（過去2年、縮めた平均と件数）。市場の3着以内の見積もりは 3p/(1+2p)（p＝単勝オッズの逆数を合計1にした値）
- burden  斤量÷馬体重、今回の馬体重と過去の平均・最大・3着以内のときの平均との差
- cond    レースの区分（牝馬限定・重量の決め方・年齢の限定・発走時刻・R番号）、産地、毛色
- combo   同じ騎手が前走から続けて乗る・その騎手がその馬に乗った回数と3着内率
"""

from __future__ import annotations

import bisect
import datetime as dt
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import clean_horse_name, norm_jockey  # noqa: E402
from idea_cols import day_minus, load_days, rate  # noqa: E402
from train import DATA, OUT, TRAIN_FROM  # noqa: E402

OUT_FILE = OUT / "cache" / "idea_cols2.npz"
NAN = float("nan")
K_SKILL = 30.0
GROUPS = {
    "skill": ["jk_resid", "jk_resid_n", "tr_resid", "tr_resid_n"],
    "burden": ["kg_per_bw", "bw_vs_mean", "bw_vs_max", "bw_vs_good"],
    "cond": ["c_mare", "c_rule", "c_agecap", "c_start", "c_raceno", "c_region", "c_color"],
    "combo": ["jk_same", "combo_n", "combo_top3"],
}
COLS = [c for g in GROUPS.values() for c in g]
RULE = {"馬齢重量": 0.0, "定量": 1.0, "別定重量": 2.0, "別定": 2.0, "ハンデキャップ": 3.0, "ハンデ": 3.0}


def m3(p: float) -> float:
    return min(0.95, 3.0 * p / (1.0 + 2.0 * p))


class WinF:
    """日付順に積んだ (日付, 値) の、期間の件数と合計."""

    def __init__(self):
        self.d: list[str] = []
        self.c: list[float] = [0.0]

    def add(self, date: str, v: float) -> None:
        self.d.append(date)
        self.c.append(self.c[-1] + v)

    def since(self, start: str) -> tuple[int, float]:
        i = bisect.bisect_left(self.d, start)
        return len(self.d) - i, self.c[-1] - self.c[i]


def code(table: dict[str, float], key: str | None) -> float:
    if not key:
        return NAN
    if key not in table:
        table[key] = float(len(table))
    return table[key]


def age_cap(name: str) -> float:
    m = re.search(r"([234])歳(以上)?", name or "")
    if not m:
        return NAN
    return float(m.group(1)) + (0.5 if m.group(2) else 0.0)


def start_minutes(s: str | None) -> float:
    m = re.match(r"(\d+):(\d+)", s or "")
    return float(int(m.group(1)) * 60 + int(m.group(2))) if m else NAN


def main() -> None:
    # load_days は成績表を選んで並べた日ごとのレース。ここでは条件など追加の項目も要るので、同じ選び方で読み直す
    from idea_cols import HISTORY_FROM, SURFACE  # noqa: F401

    raw: dict[str, dict] = {}
    for path in sorted((DATA / "json").glob("*/*.json")):
        if path.parent.name < HISTORY_FROM:
            continue
        for r in json.loads(path.read_text(encoding="utf-8"))["races"]:
            if r.get("race_id"):
                raw[r["race_id"]] = r
    days = load_days()
    horses: dict[str, list[dict]] = defaultdict(list)
    jk_res: dict[str, WinF] = defaultdict(WinF)
    tr_res: dict[str, WinF] = defaultdict(WinF)
    region_t: dict[str, float] = {}
    color_t: dict[str, float] = {}
    rows: list[list[float]] = []
    keys: list[tuple[str, int]] = []
    for same_day in days:
        date = same_day[0]["date"]
        d730 = day_minus(date, 730)
        pending = []
        for race in same_day:
            rr = raw[race["race_id"]]
            st = race["starters"]
            inv = [1.0 / h["odds"] if h.get("odds") else 0.0 for h in st]
            s_inv = sum(inv)
            cond = rr.get("conditions") or ""
            rule = rr.get("weight_rule") or ""
            rno = rr.get("race_no")
            for i, h in enumerate(st):
                name = clean_horse_name(h.get("horse"))
                runs = horses.get(name, [])
                jk = norm_jockey(h.get("jockey"))
                tr = norm_jockey(h.get("trainer"))
                f: dict[str, float] = {}
                for p, key, tab in (("jk", jk, jk_res), ("tr", tr, tr_res)):
                    n, s = tab[key].since(d730) if key and key in tab else (0, 0.0)
                    f[f"{p}_resid"] = s / (n + K_SKILL) if n else NAN
                    f[f"{p}_resid_n"] = float(n)
                w, bw = h.get("weight"), h.get("body_weight")
                f["kg_per_bw"] = w / bw if w and bw else NAN
                pb = [x["bw"] for x in runs if x["bw"]]
                f["bw_vs_mean"] = bw - sum(pb[-10:]) / len(pb[-10:]) if bw and pb else NAN
                f["bw_vs_max"] = bw - max(pb[-10:]) if bw and pb else NAN
                good = [x["bw"] for x in runs if x["bw"] and x["top3"]]
                f["bw_vs_good"] = bw - sum(good[-5:]) / len(good[-5:]) if bw and good else NAN
                f["c_mare"] = 1.0 if "牝" in cond else 0.0
                f["c_rule"] = RULE.get(rule, NAN)
                f["c_agecap"] = age_cap(rr.get("race_name"))
                f["c_start"] = start_minutes(rr.get("start_time"))
                f["c_raceno"] = float(rno) if rno else NAN
                f["c_region"] = code(region_t, h.get("region"))
                f["c_color"] = code(color_t, h.get("color"))
                last = runs[-1] if runs else None
                f["jk_same"] = (1.0 if last["jk"] == jk else 0.0) if last and jk else NAN
                cr = [x for x in runs if x["jk"] == jk] if jk else []
                f["combo_n"] = float(len(cr))
                f["combo_top3"] = rate(sum(x["top3"] for x in cr), len(cr))
                if date >= TRAIN_FROM:
                    keys.append((race["race_id"], int(h["umaban"])))
                    rows.append([f[c] for c in COLS])
                fin = h.get("finish") if h.get("status") != "中止" else None
                top3 = 1 if fin is not None and fin <= 3 else 0
                p = inv[i] / s_inv if s_inv and inv[i] else None
                pending.append((name, {"date": date, "top3": top3, "bw": bw, "jk": jk},
                                jk, tr, (top3 - m3(p)) if p is not None else None))
        for name, run, jk, tr, resid in pending:
            if resid is not None:
                if jk:
                    jk_res[jk].add(date, resid)
                if tr:
                    tr_res[tr].add(date, resid)
            horses[name].append(run)
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT_FILE, X=np.array(rows, dtype=np.float32), cols=np.array(COLS),
                        race_id=np.array([k[0] for k in keys]), umaban=np.array([k[1] for k in keys]))
    print(f"wrote {OUT_FILE} rows {len(rows)}", file=sys.stderr)


if __name__ == "__main__":
    main()
