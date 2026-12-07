"""精度を上げる案（2026-12-07、依頼者の指示）の新しい列を、学習用の表（dataset.npz）と同じ行の並びで作る.

    cd scripts/ml && python idea_cols.py   # → data/ml/cache/idea_cols.npz（git には入れない）

features.py は触らない（入力データ修正の作業と同じファイルを触らないため）。行の並びは build_dataset と同じ
（load_races と同じ選び方・並べ方、出走馬は成績表の順、日付 TRAIN_FROM 以降）。idea_compare.py が race_id・着順で一致を確かめる。
どの列も、そのレースの日より前の情報だけで作る（同じ日の他のレースは使わない）。

まとまり（GROUPS）
- crit  調教の短評（data/training の critic）：言葉ごとの3着内率（前日まで、縮めた値）、出走馬の中の差・順位、前走のときからの変化、調教評価の前走からの変化
- gear  ブリンカー（成績表の equipment）・減量騎手（減量の kg）・斤量の出走馬平均との差・前走の出遅れ・競走中の疾病（成績表の注記）
- debut 調教師・馬主・生産者の、直近2年の初出走の馬の成績
- stable 調教師の直近60日・今回と同じ使い方（初出走・休み明け・叩き2走目・それ以外）の成績、調教師×騎手、同じ厩舎・同じ馬主の出走数
- season 月、その馬の同じ季節（3か月ごと）の成績
- pop   過去走の人気・単勝オッズ（今回のものは使わない）：前走の人気・市場の勝率、近5走の平均人気、人気より上・下の着順、人気馬で負けた回数
ほかに aux_gap3（3着の馬とのタイム差、秒。3着以内は0、中止は NaN）。入力ではなく、着差を使う学習（idea_compare --soft）の答え
入力でないもの：aux_odds（確定単勝オッズ）・aux_newbie（新馬戦）・aux_prize（1着賞金）・aux_field（頭数）・aux_surface・aux_n_prior（過去の出走数）。market_seg.py が使う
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
from features import HISTORY_FROM, SURFACE, TRAIN_RANK, clean_horse_name, norm_jockey, norm_owner  # noqa: E402
from train import DATA, OUT, TRAIN_FROM  # noqa: E402

OUT_FILE = OUT / "cache" / "idea_cols.npz"
NAN = float("nan")
GROUPS = {
    "crit": ["crit_rate", "crit_n", "crit_rel", "crit_rank", "crit_prev_diff", "trank_prev_diff"],
    "gear": ["blk", "blk_first", "blk_off", "blk_top3", "blk_n", "allow_kg", "weight_rel", "slow_last1", "ill_last1", "slow_n5"],
    "debut": ["trd_n", "trd_top3", "owd_n", "owd_top3", "brd_n", "brd_top3"],
    "stable": ["tr60_n", "tr60_top3", "trt_n", "trt_top3", "trt_rel", "trj_n", "trj_top3", "same_tr_n", "same_ow_n"],
    "season": ["month", "sea_n", "sea_top3"],
    "pop": ["pop_last1", "mktp_last1", "lodds_last1", "pop_mean5", "beat_last1", "beat_mean5", "favfail_n5"],
}
COLS = [c for g in GROUPS.values() for c in g]
ALLOW = {"▲": 3.0, "△": 2.0, "◇": 2.0, "☆": 1.0, "★": 4.0}
SLOW = re.compile(r"発進不良|枠内駐立不良|出遅|立ち遅")  # compare_trouble.py と同じ
ILL = re.compile(r"競走中に(?:疾病|異常歩様)")
CRIT_K = 50.0  # 言葉ごとの3着内率を全体の率へ縮める強さ（出走数 + 50 で割る）


def day_minus(d: str, n: int) -> str:
    return (dt.date.fromisoformat(d) - dt.timedelta(days=n)).isoformat()


def rate(t: float, n: int) -> float:
    return t / n if n else NAN


class Win:
    """日付順に積んだ (日付, 3着以内) の、期間の数と3着以内の数."""

    def __init__(self):
        self.d: list[str] = []
        self.c: list[int] = [0]

    def add(self, date: str, top3: int) -> None:
        self.d.append(date)
        self.c.append(self.c[-1] + top3)

    def since(self, start: str) -> tuple[int, int]:
        i = bisect.bisect_left(self.d, start)
        return len(self.d) - i, self.c[-1] - self.c[i]


def load_critics() -> dict[tuple[str, int], tuple[str | None, int | None]]:
    out = {}
    for path in sorted((DATA.parent / "training").glob("*.jsonl")):
        for line in path.open(encoding="utf-8"):
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            for h in d.get("horses", []):
                if h.get("umaban"):
                    out[(d["race_id"], int(h["umaban"]))] = ((h.get("critic") or "").strip() or None, TRAIN_RANK.get(h.get("rank") or ""))
    return out


def note_flags(r: dict) -> dict[str, set]:
    out: dict[str, set] = {}
    for note in r.get("notes") or []:
        for name, text in re.findall(r"([^\s、,，。〕「」]+?)号は[、,，]([^。]*)", note):
            if "競走中止" in text or "取消" in text or "除外" in text:
                continue
            if SLOW.search(text):
                out.setdefault(clean_horse_name(name), set()).add("slow")
            if ILL.search(text):
                out.setdefault(clean_horse_name(name), set()).add("ill")
    return out


def load_days() -> list[list[dict]]:
    """load_races と同じ選び方・並べ方のレースを、日ごとにまとめる."""
    races = []
    for path in sorted((DATA / "json").glob("*/*.json")):
        if path.parent.name < HISTORY_FROM:
            continue
        day = json.loads(path.read_text(encoding="utf-8"))
        for r in day["races"]:
            if r.get("surface") not in SURFACE or not r.get("race_id") or not r.get("date"):
                continue
            starters = [h for h in r["results"] if h.get("status") not in ("取消", "除外")]
            if len(starters) < 2:
                continue
            races.append({"race_id": r["race_id"], "date": r["date"], "starters": starters, "flags": note_flags(r),
                          "newbie": 1 if re.search(r"新馬|メイクデビュー", r.get("race_name") or "") else 0,
                          "prize": (r.get("prize") or [0])[0] or 0, "surface": SURFACE[r["surface"]]})
    races.sort(key=lambda x: (x["date"], x["race_id"]))
    days: list[list[dict]] = []
    for r in races:
        if days and days[-1][0]["date"] == r["date"]:
            days[-1].append(r)
        else:
            days.append([r])
    return days


def run_type(runs: list[dict], date: str) -> str:
    if not runs:
        return "debut"
    gap = (dt.date.fromisoformat(date) - dt.date.fromisoformat(runs[-1]["date"])).days
    if gap >= 90:
        return "layoff"
    if len(runs) >= 2 and (dt.date.fromisoformat(runs[-1]["date"]) - dt.date.fromisoformat(runs[-2]["date"])).days >= 90:
        return "second"
    return "normal"


def main() -> None:
    critics = load_critics()
    days = load_days()
    horses: dict[str, list[dict]] = defaultdict(list)
    crit_stats: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    crit_all = [0, 0]
    tr_all: dict[str, Win] = defaultdict(Win)
    tr_type: dict[tuple, Win] = defaultdict(Win)
    tr_jk: dict[tuple, Win] = defaultdict(Win)
    debut: dict[tuple, Win] = defaultdict(Win)
    rows: list[list[float]] = []
    keys_rid: list[str] = []
    keys_fin: list[int] = []
    gap3: list[float] = []
    aux: dict[str, list[float]] = defaultdict(list)
    for same_day in days:
        date = same_day[0]["date"]
        d730, d60 = day_minus(date, 730), day_minus(date, 60)
        prior = crit_all[1] / crit_all[0] if crit_all[0] else 0.3
        pending = []
        for race in same_day:
            st = race["starters"]
            field = len(st)
            wts = [h.get("weight") for h in st if h.get("weight")]
            wmean = sum(wts) / len(wts) if wts else None
            trainers = [norm_jockey(h.get("trainer")) for h in st]
            owners = [norm_owner(h.get("owner")) for h in st]
            fins = [h.get("finish") if h.get("status") != "中止" else None for h in st]
            t3 = sorted(h["time_sec"] for h, f in zip(st, fins) if f is not None and f <= 3 and h.get("time_sec"))
            third_t = t3[-1] if t3 else None
            race_rows = []
            for i, h in enumerate(st):
                name = clean_horse_name(h.get("horse"))
                runs = horses.get(name, [])
                last = runs[-1] if runs else None
                f: dict[str, float] = {}
                # crit
                cr, tr_rank = critics.get((race["race_id"], h.get("umaban")), (None, None))
                cs = crit_stats.get(cr) if cr else None
                crate = ((cs[1] + CRIT_K * prior) / (cs[0] + CRIT_K)) if cs else (prior if cr else NAN)
                f["crit_rate"] = crate
                f["crit_n"] = math.log1p(cs[0]) if cs else (0.0 if cr else NAN)
                f["crit_prev_diff"] = crate - last["crit"] if last and not math.isnan(crate) and not math.isnan(last["crit"]) else NAN
                f["trank_prev_diff"] = float(tr_rank - last["trank"]) if last and tr_rank and last["trank"] else NAN
                # gear
                blk = 1.0 if h.get("equipment") == "B" else 0.0
                f["blk"] = blk
                f["blk_first"] = 1.0 if blk and not any(x["blk"] for x in runs) else 0.0
                f["blk_off"] = 1.0 if (not blk and last and last["blk"]) else 0.0
                bruns = [x for x in runs if x["blk"]]
                f["blk_n"] = float(len(bruns))
                f["blk_top3"] = rate(sum(x["top3"] for x in bruns), len(bruns))
                wba, w = h.get("weight_before_allowance"), h.get("weight")
                f["allow_kg"] = (wba - w) if (wba and w) else ALLOW.get(h.get("jockey_mark") or "", 0.0)
                f["weight_rel"] = (w - wmean) if (w and wmean) else NAN
                f["slow_last1"] = (1.0 if "slow" in last["flags"] else 0.0) if last else NAN
                f["ill_last1"] = (1.0 if "ill" in last["flags"] else 0.0) if last else NAN
                f["slow_n5"] = float(sum("slow" in x["flags"] for x in runs[-5:])) if runs else NAN
                # debut
                tr, ow, br = trainers[i], owners[i], norm_owner(h.get("breeder"))
                for p, k in (("trd", ("tr", tr)), ("owd", ("ow", ow)), ("brd", ("br", br))):
                    n, t = debut[k].since(d730) if k[1] and k in debut else (0, 0)
                    f[f"{p}_n"], f[f"{p}_top3"] = float(n), rate(t, n)
                # stable
                n, t = tr_all[tr].since(d60) if tr and tr in tr_all else (0, 0)
                f["tr60_n"], f["tr60_top3"] = float(n), rate(t, n)
                rt = run_type(runs, date)
                n, t = tr_type[(tr, rt)].since(d730) if tr and (tr, rt) in tr_type else (0, 0)
                na, ta = tr_all[tr].since(d730) if tr and tr in tr_all else (0, 0)
                f["trt_n"], f["trt_top3"] = float(n), rate(t, n)
                f["trt_rel"] = (t + 5 * rate(ta, na)) / (n + 5) - rate(ta, na) if na else NAN
                jk = norm_jockey(h.get("jockey"))
                n, t = tr_jk[(tr, jk)].since(d730) if tr and jk and (tr, jk) in tr_jk else (0, 0)
                f["trj_n"], f["trj_top3"] = float(n), rate(t, n)
                f["same_tr_n"] = float(sum(1 for x in trainers if x and x == tr) - 1) if tr else NAN
                f["same_ow_n"] = float(sum(1 for x in owners if x and x == ow) - 1) if ow else NAN
                # season
                mon = int(date[5:7])
                sea = (mon % 12) // 3
                sruns = [x for x in runs if x["season"] == sea]
                f["month"] = float(mon)
                f["sea_n"] = float(len(sruns))
                f["sea_top3"] = rate(sum(x["top3"] for x in sruns), len(sruns))
                # pop（過去走だけ）
                p5 = [x for x in runs[-5:] if x["pop"] is not None]
                f["pop_last1"] = last["pop"] if last and last["pop"] is not None else NAN
                f["mktp_last1"] = last["mktp"] if last else NAN
                f["lodds_last1"] = last["lodds"] if last else NAN
                f["pop_mean5"] = sum(x["pop"] for x in p5) / len(p5) if p5 else NAN
                b5 = [x["beat"] for x in runs[-5:] if not math.isnan(x["beat"])]
                f["beat_last1"] = last["beat"] if last else NAN
                f["beat_mean5"] = sum(b5) / len(b5) if b5 else NAN
                f["favfail_n5"] = float(sum(1 for x in runs[-5:] if x["popn"] is not None and x["popn"] <= 3 and not x["top3"])) if runs else NAN
                race_rows.append(f)
                fin = fins[i]
                if date >= TRAIN_FROM:
                    keys_rid.append(race["race_id"])
                    keys_fin.append(fin if fin is not None else 99)
                    aux["odds"].append(h.get("odds") or NAN)
                    aux["newbie"].append(race["newbie"])
                    aux["prize"].append(race["prize"])
                    aux["field"].append(field)
                    aux["surface"].append(race["surface"])
                    aux["n_prior"].append(len(runs))
                    gap3.append(0.0 if fin is not None and fin <= 3 else
                                (max(0.0, h["time_sec"] - third_t) if fin is not None and h.get("time_sec") and third_t else NAN))
            # 出走馬の中の短評の差・順位
            cv = [r["crit_rate"] for r in race_rows]
            ok = [v for v in cv if not math.isnan(v)]
            m = sum(ok) / len(ok) if ok else NAN
            for r in race_rows:
                v = r["crit_rate"]
                r["crit_rel"] = v - m if not math.isnan(v) else NAN
                r["crit_rank"] = (sum(1 for x in ok if x > v) + 1) / field if not math.isnan(v) else NAN
            if date >= TRAIN_FROM:
                rows.extend([[r[c] for c in COLS] for r in race_rows])
            # 後で積むもの（その日のレースは翌日から）
            inv = [1.0 / h["odds"] if h.get("odds") else 0.0 for h in st]
            s_inv = sum(inv)
            for i, (h, r) in enumerate(zip(st, race_rows)):
                fin = fins[i]
                top3 = 1 if fin is not None and fin <= 3 else 0
                popn = h.get("popularity")
                pending.append((clean_horse_name(h.get("horse")), {
                    "date": date, "top3": top3, "blk": r["blk"], "flags": race["flags"].get(clean_horse_name(h.get("horse")), set()),
                    "crit": r["crit_rate"], "trank": critics.get((race["race_id"], h.get("umaban")), (None, None))[1],
                    "season": (int(date[5:7]) % 12) // 3,
                    "pop": popn / field if popn else None, "popn": popn,
                    "mktp": inv[i] / s_inv if s_inv and inv[i] else NAN, "lodds": math.log(h["odds"]) if h.get("odds") else NAN,
                    "beat": (popn - fin) / field if popn and fin is not None else NAN,
                }, trainers[i], owners[i], norm_owner(h.get("breeder")), norm_jockey(h.get("jockey")),
                    critics.get((race["race_id"], h.get("umaban")), (None, None))[0], run_type(horses.get(clean_horse_name(h.get("horse")), []), date)))
        for name, run, tr, ow, br, jk, cr, rt in pending:
            top3 = run["top3"]
            if cr:
                crit_stats[cr][0] += 1
                crit_stats[cr][1] += top3
                crit_all[0] += 1
                crit_all[1] += top3
            if tr:
                tr_all[tr].add(date, top3)
                tr_type[(tr, rt)].add(date, top3)
                if jk:
                    tr_jk[(tr, jk)].add(date, top3)
            if rt == "debut" and date >= TRAIN_FROM:
                for k in (("tr", tr), ("ow", ow), ("br", br)):
                    if k[1]:
                        debut[k].add(date, top3)
            horses[name].append(run)
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT_FILE, X=np.array(rows, dtype=np.float32), cols=np.array(COLS), race_id=np.array(keys_rid),
                        finish=np.array(keys_fin), aux_gap3=np.array(gap3, dtype=np.float32),
                        **{f"aux_{k}": np.array(v, dtype=np.float64) for k, v in aux.items()})
    print(f"wrote {OUT_FILE} rows {len(rows)}", file=sys.stderr)


if __name__ == "__main__":
    main()
