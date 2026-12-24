"""調教タイム（netkeiba の会員向け）の特徴量の計算。app/lib/ml/training.ts と同じ定義（一致テスト parity_training.ts）。2026-12-23.

- 入力の horses は collect_training_times.parse の形（data/training-times/<年>.jsonl の horses）
- 時計は「同じコース・馬場」「同じコース・馬場・追い方」の前日までの平均・標準偏差からの差（速いほど＋）
- 使い方：state = TrainingState()、日ごとに state.field(horses, 日付) を全レースで計算してから state.commit()（その日の分を次の日から使う）
"""

from __future__ import annotations

import datetime as dt
import json
import math
import re
from collections import defaultdict
from pathlib import Path

NAN = float("nan")
MAX_DAYS = 60  # これより前の調教は使わない（2018年に1頭だけ200本など、古いものまで並ぶページがある）
MIN_N = 200  # 平均・標準偏差を使うのに要る本数。足りなければ粗いくくりに落とす
PAST_N = 5  # 前走までの最終追切との差に使う走の数

REL = ["tt_fin_z", "tt_fin_adj", "tt_fin_1f", "tt_best_adj"]  # 出走馬の中の差・順位も作る列
TT_FEATURES = ["tt_fin_z", "tt_fin_adj", "tt_fin_1f", "tt_fin_accel", "tt_fin_load", "tt_fin_slope", "tt_fin_wood", "tt_fin_days",
               "tt_fin_jockey", "tt_fin_awase", "tt_fin_awase_load", "tt_best_adj", "tt_mean_adj", "tt_trend", "tt_n", "tt_n14",
               "tt_hard_n", "tt_fast_n", "tt_awase_n", "tt_awase_win", "tt_fin_vs_last", "tt_fin_vs_mean5", "tt_n_vs_last",
               *[f"{c}_{k}" for c in REL for k in ("rel", "rank")]]

LOAD = {"馬也": 0, "仕掛": 1, "強め": 1, "Ｇ強": 1, "直強": 1, "一杯": 2, "Ｇ一": 2, "直一": 2}
LOAD_IN_AWASE = re.compile("馬也|仕掛|強め|Ｇ強|直強|一杯|Ｇ一|直一")
MARGIN = re.compile(r"(?:([0-9]+)秒)?([0-9])?(先着|遅れ)")


def add_up(xs) -> float:
    """前から順の足し算（Python 3.12 の sum は誤差を補うので、TypeScript と最後の桁が変わる）."""
    t = 0.0
    for x in xs:
        t += x
    return t


def mean(v) -> float:
    v = [x for x in v if not math.isnan(x)]
    return add_up(v) / len(v) if v else NAN


def norm(s: str | None) -> str:
    return (s or "").translate(str.maketrans("０１２３４５６７８９", "0123456789"))


def awase(s: str | None) -> tuple[float, float] | None:
    """(着差の秒。先着が＋・併入 0、相手の追い方)。相手が2頭以上なら最初の1頭."""
    t = norm(s)
    if not t:
        return None
    m, load = MARGIN.search(t), LOAD_IN_AWASE.search(t)
    if "併入" in t and (not m or t.index("併入") < m.start()):
        v = 0.0
    elif m:
        v = (int(m.group(1) or 0) + int(m.group(2) or 0) / 10) or 0.05  # クビ・ハナなどは 0.05
        v = v if m.group(3) == "先着" else -v
    else:
        return None
    return v, float(LOAD[load.group(0)]) if load else NAN


def values(s: dict) -> dict[str, float]:
    """1本の調教から、比べる値：全体の時計（いちばん長い区間）・ラスト1F・終いの伸び."""
    t, lap = s["times"], s["laps"]
    out = {}
    first = next((i for i, x in enumerate(t) if x is not None), None)
    if first is None:
        return out
    if first < len(t) - 1:
        out[f"all{first}"] = t[first]
    if t[-1] is not None:
        out["1f"] = t[-1]
    if len(lap) >= 2 and lap[-1] is not None and lap[-2] is not None and len(t) >= 3 and t[-2] is not None:
        # ラップの表示は、坂路は1Fずつ、ウッドなどは3F→1F の2F分。1F あたりにそろえる
        prev = lap[-2] / 2 if lap[-2] > 20 else lap[-2]
        out["accel"] = lap[-1] - prev  # 小さいほど終いに伸びている
    return out


def stat_key(kind: str, course: str, baba: str | None = None, load: int | None = None) -> str:
    return f"{kind}|{course}|{'-' if baba is None else baba}|{'-' if load is None else load}"


class TrainingState:
    """前日までの調教の時計の平均・標準偏差と、馬ごとの前走までの最終追切."""

    def __init__(self) -> None:
        self.stats: dict[str, list[float]] = defaultdict(lambda: [0, 0.0, 0.0])  # 本数・和・2乗の和
        self.past: dict[str, list[list[float]]] = defaultdict(list)  # 馬の ID → 過去のレースの [最終追切, 本数（分からなければ0）]
        self.seen: dict[str, set[tuple]] = defaultdict(set)  # 調教の日付 → 足した調教（同じ調教が次のレースのページにも出る）
        self.later: list[tuple] = []
        self.n_all = self.n_late = 0

    def z(self, kind: str, v: float, course: str, baba: str, load: int | None) -> float:
        keys = [stat_key(kind, course, baba, load), stat_key(kind, course, None, load)] if load is not None else []
        for k in [*keys, stat_key(kind, course, baba), stat_key(kind, course)]:
            st = self.stats.get(k)
            if st and st[0] >= MIN_N:
                m = st[1] / st[0]
                sd = math.sqrt(max(st[2] / st[0] - m * m, 1e-9))
                return max(-5.0, min(5.0, (m - v) / sd))  # 速い（小さい）ほど＋。書き間違いの時計は ±5 で止める
        return NAN

    def field(self, all_horses: list[dict], date: str) -> dict[int, dict[str, float]]:
        """1レースの 馬番 → TT_FEATURES の値。その日の分は commit() まで平均・前走の値に入れない."""
        d0 = dt.date.fromisoformat(date)
        out: dict[int, dict[str, float]] = {}
        horses = [h for h in all_horses if not h.get("cancel")]  # 取消・除外の馬は出走馬の中の比べに入れない
        # 札幌・函館・小倉の平場などは最終追切しか載らない → 本数の列は「分からない」にする
        only_final = bool(horses) and max(len(h["sessions"]) for h in horses) <= 1
        for h in horses:
            f = dict.fromkeys(TT_FEATURES, NAN)
            ss = []
            for s in h["sessions"]:
                if not s["date"] or not s["course"] or not any(s["times"]):  # 時計のない行（短評だけ。年1,400頭ほど）
                    continue
                self.n_all += 1
                if s["date"] >= date:  # 2018年の約65頭に、何か月も後の調教が混ざっている（netkeiba 側。125本）。答えの後の情報なので捨てる
                    self.n_late += 1
                    continue
                days = (d0 - dt.date.fromisoformat(s["date"])).days
                if days > MAX_DAYS:
                    continue
                course, baba = s["course"].replace("一番時計", "").strip(), s["baba"]
                ld = LOAD.get(s["load"] or "")
                v = values(s)
                al = next((k for k in v if k.startswith("all")), None)
                ss.append({"s": s, "days": days, "load": ld, "course": course, "aw": awase(s["awase"]),
                           "z": self.z(al, v[al], course, baba, None) if al else NAN,
                           "adj": self.z(al, v[al], course, baba, ld) if al else NAN,
                           "f1": self.z("1f", v["1f"], course, baba, ld) if "1f" in v else NAN,
                           "accel": self.z("accel", v["accel"], course, baba, ld) if "accel" in v else NAN})
                key = (h["horse_id"], s["date"], course, tuple(s["times"]))
                if key not in self.seen[s["date"]]:
                    self.seen[s["date"]].add(key)
                    self.later.append((v, course, baba, ld))
            if ss:
                ss.sort(key=lambda x: x["days"])
                a = ss[0]
                adj = [x["adj"] for x in ss if not math.isnan(x["adj"])]
                aw = [x["aw"] for x in ss if x["aw"]]
                f.update(tt_fin_z=a["z"], tt_fin_adj=a["adj"], tt_fin_1f=a["f1"], tt_fin_accel=a["accel"],
                         tt_fin_load=float(a["load"]) if a["load"] is not None else NAN,
                         tt_fin_slope=float("坂" in a["course"]), tt_fin_wood=float("Ｗ" in a["course"]), tt_fin_days=float(a["days"]),
                         tt_fin_jockey=float((a["s"]["rider"] or "助手") != "助手"),
                         tt_fin_awase=a["aw"][0] if a["aw"] else NAN,
                         tt_fin_awase_load=a["aw"][1] - a["load"] if a["aw"] and a["load"] is not None else NAN,
                         tt_best_adj=max(adj) if adj else NAN, tt_mean_adj=mean(adj),
                         tt_trend=a["adj"] - mean([x["adj"] for x in ss[1:]]))
                if not only_final:
                    f.update(tt_n=float(len(ss)), tt_n14=float(sum(x["days"] <= 14 for x in ss)),
                             tt_hard_n=float(sum((x["load"] or 0) > 0 for x in ss)),
                             tt_fast_n=float(sum(any(x["s"]["colors"]) for x in ss)), tt_awase_n=float(len(aw)),
                             tt_awase_win=sum((x[0] > 0) - (x[0] < 0) for x in aw) / len(aw) if aw else NAN)
                p = self.past.get(h["horse_id"])
                if p:
                    f["tt_fin_vs_last"] = a["adj"] - p[-1][0]
                    f["tt_fin_vs_mean5"] = a["adj"] - mean([x[0] for x in p[-PAST_N:]])
                    if not only_final and p[-1][1]:
                        f["tt_n_vs_last"] = float(len(ss) - p[-1][1])
                if not math.isnan(a["adj"]):
                    self.later.append((h["horse_id"], a["adj"], 0 if only_final else len(ss)))
            out[h["umaban"]] = f
        for c in REL:
            ok = [f[c] for f in out.values() if not math.isnan(f[c])]
            m = mean(sorted(ok))
            for f in out.values():
                v = f[c]
                f[f"{c}_rel"] = v - m if not math.isnan(v) else NAN
                f[f"{c}_rank"] = (sum(x > v for x in ok) + 1) / len(ok) if not math.isnan(v) else NAN
        return out

    def commit(self, date: str) -> None:
        """date のレースの分を足す（次の開催日から使われる）."""
        for x in self.later:
            if len(x) == 3:
                self.past[x[0]].append([x[1], x[2]])
                continue
            v, course, baba, ld = x
            for kind, val in v.items():
                # 追い方が読めない調教は、追い方なしのくくりだけに足す
                keys = [stat_key(kind, course), stat_key(kind, course, baba)]
                if ld is not None:
                    keys += [stat_key(kind, course, None, ld), stat_key(kind, course, baba, ld)]
                for k in keys:
                    st = self.stats[k]
                    st[0] += 1
                    st[1] += val
                    st[2] += val * val
        self.later = []
        old = (dt.date.fromisoformat(date) - dt.timedelta(days=MAX_DAYS + 10)).isoformat()
        for d in [d for d in self.seen if d < old]:  # もう使われない日付の分は捨てる（メモリ）
            del self.seen[d]

    def export(self) -> dict:
        """アプリ用。会員向けの中身から作った値なので、暗号化して置く（平文でコミットしない）."""
        return {"stats": {k: v for k, v in self.stats.items() if v[0] >= MIN_N}, "past": {k: v[-PAST_N:] for k, v in self.past.items()}}


class TrainingTimes:
    """data/training-times/*.jsonl（暗号化を戻したもの）を race_id で引く。10年分をまとめて展開するとメモリが足りないので、1年ずつ読む."""

    def __init__(self, folder: Path) -> None:
        self.years = {p.stem: p for p in folder.glob("*.jsonl") if p.stem.isdigit()}
        self.extra: dict[str, list[dict]] = {}
        for p in folder.glob("*.jsonl"):
            if not p.stem.isdigit():  # 答え合わせの当日分（check_jra_day.py の extra.jsonl）
                for line in p.open(encoding="utf-8"):
                    r = json.loads(line)
                    self.extra[r["race_id"]] = r["horses"]
        self.year, self.lines = "", {}

    def __bool__(self) -> bool:
        return bool(self.years or self.extra)

    def get(self, race_id: str) -> list[dict]:
        if race_id in self.extra:
            return self.extra[race_id]
        y = race_id[:4]
        if y != self.year:
            self.year, self.lines = y, {}
            if y in self.years:
                with self.years[y].open("rb") as f:
                    self.lines = {line[13:25].decode(): line for line in f}  # {"race_id": "202601010101", …
        line = self.lines.get(race_id)
        if line is None:
            return []
        r = json.loads(line)
        if r["race_id"] != race_id:
            raise ValueError(f"race_id の位置が違う：{race_id}")
        return r["horses"]
