"""騎手のコース実績（3年・寄せる）と、血統の系統×コースを足す比較（2026-11-29、依頼者の案）.

    cd scripts/ml && python compare_jockey_line.py 今|A1|A2|B8|B34|BFF|C   # → data/ml/jockey_line/<名前>.json
    cd scripts/ml && python compare_jockey_line.py --check                 # 学習せず、足す項目の付く割合と分布だけ出す

前年までで学習して 2024〜2026年を予測（tune_params.evaluate）。2026-11-21 以降のレースは使わない（HOLDOUT）。
どの案も「今」（216項目）に列を足すだけ。各案は ml-matrix の別のジョブで同時に回す。

A 騎手のコース実績（今の jockey_course_* は今年だけで、騎乗数の中央値 12）
  - 直近3年（レースの日より前の 1,096日）の、同じコース（競馬場・芝ダ・距離）・同じ競馬場×芝ダの騎乗数と3着内率
  - 少ない騎乗数は「その騎手の3年の3着内率 × そのコースの全騎手の3着内率 ÷ 全体の3着内率」（見込み）に寄せる（k=30 騎乗分）
  - jk3_course_n・jk3_course_top3（寄せた値）・jk3_course_aff（寄せた値 ÷ 見込み。1 より上ならそのコースが得意）
  - A1：コースだけ（3列）／A2：コース＋競馬場×芝ダ（6列）
B 血統の系統×コース（父と母父、それぞれ）
  - 系統の粒度：B8＝依頼者の8系統（下の BIG8）、B34＝netkeiba の系統（Halo系はサンデーサイレンス系と分ける）、BFF＝父の父（母父は母父の父）
  - その系統の馬の、レースの日より前の全部の走（2019年〜。血統が取れている範囲）で
    - str：同じ芝ダでの3着内率 ÷ 全馬の同じ芝ダの3着内率（系統の強さ。少ない系統は全馬に寄せる、k=30）
    - course_aff：同じコースでの3着内率（寄せた値）÷ 見込み（系統の強さ × そのコースの全馬の3着内率）
    - venue_aff：同じ競馬場×芝ダで同じ
    - 父だけ course_n（同じ系統の、そのコースでの走の数）
  - 父 4列＋母父 3列＝7列
C：A2＋BFF
"""

from __future__ import annotations

import bisect
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import features  # noqa: E402
from features import norm_jockey  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "data" / "jra-seiseki"
OUT = REPO / "data" / "ml"
PED = REPO / "data" / "pedigree"
HOLDOUT = "2026-11-21"
TRAIN_FROM = "2018-01-01"  # train.py と同じ（--check のときに lightgbm なしで動かすため、ここにも書く）
K = 30.0
NAN = float("nan")
SS = "000a00033a"  # サンデーサイレンス

# netkeiba の系統 → 依頼者の8系統。Halo系はサンデーサイレンスの子孫かどうかで分ける（BIG8 の外で判定）
BIG8 = {
    "Halo系": "ターントゥ系", "Roberto系": "ターントゥ系", "Hail to Reason系": "ターントゥ系", "Habitat系": "ターントゥ系",
    "Northern Dancer系": "ノーザンダンサー系", "Storm Bird系": "ノーザンダンサー系", "Danzig系": "ノーザンダンサー系",
    "Sadler's Wells系": "ノーザンダンサー系", "Deputy Minister系": "ノーザンダンサー系", "Lyphard系": "ノーザンダンサー系",
    "Nureyev系": "ノーザンダンサー系", "Nijinsky系": "ノーザンダンサー系", "Sir Tristram系": "ノーザンダンサー系",
    "Seattle Slew系": "ナスルーラ系", "テスコボーイ系": "ナスルーラ系", "Blushing Groom系": "ナスルーラ系", "Caro系": "ナスルーラ系",
    "ゼダーン系": "ナスルーラ系", "Mill Reef系": "ナスルーラ系", "Bold Ruler系": "ナスルーラ系", "Riverman系": "ナスルーラ系",
    "Mr. Prospector系": "ネイティヴダンサー系", "Raise a Native系": "ネイティヴダンサー系",
    "Fine Top系": "ハンプトン系", "Hyperion系": "ハンプトン系",
    "Ribot系": "セントサイモン系",
    # 依頼者の「その他」：ヒムヤー・ダマスカス・ニアークティック・マッチェム（In Reality）・ファラモンド（Buckpasser）・ヘロド（パーソロン）・スターリング（Blandford）
    "Himyar系": "その他", "Damascus系": "その他", "Nearctic系": "その他", "In Reality系": "その他",
    "Buckpasser系": "その他", "パーソロン系": "その他", "Blandford系": "その他",
}

A1 = ["jk3_course_n", "jk3_course_top3", "jk3_course_aff"]
A2 = A1 + ["jk3_venue_n", "jk3_venue_top3", "jk3_venue_aff"]


def line_cols(tag: str) -> list[str]:
    return [f"{tag}_f_str", f"{tag}_f_course_aff", f"{tag}_f_venue_aff", f"{tag}_f_course_n",
            f"{tag}_mf_str", f"{tag}_mf_course_aff", f"{tag}_mf_venue_aff"]


VARIANTS = {"今": [], "A1": A1, "A2": A2, "B8": line_cols("b8"), "B34": line_cols("b34"), "BFF": line_cols("bff"),
            "C": A2 + line_cols("bff")}


# ---------- A 騎手 ----------
def jockey_extras(rows: list[dict], hist) -> dict[str, list[float]]:
    # 騎手ごと・キーごとに、騎乗の日付と3着以内の累積（キー：全体・(競馬場,芝ダ,距離)・(競馬場,芝ダ)）
    idx: dict[tuple, tuple[list[str], np.ndarray]] = {}
    allk: dict[tuple, list] = defaultdict(list)  # 全騎手（コースの3着内率用）
    for jk, rides in hist.jockeys.items():
        by = defaultdict(list)
        for r in rides:
            for key in (("all",), ("c", r["venue"], r["surface"], r["distance"]), ("v", r["venue"], r["surface"])):
                by[key].append((r["date"], r["top3"]))
                allk[key].append((r["date"], r["top3"]))
        for key, v in by.items():
            v.sort()
            idx[(jk,) + key] = ([d for d, _ in v], np.concatenate([[0], np.cumsum([t for _, t in v])]))
    gidx = {}
    for key, v in allk.items():
        v.sort()
        gidx[key] = ([d for d, _ in v], np.concatenate([[0], np.cumsum([t for _, t in v])]))

    def cnt(table, key, lo, hi):
        e = table.get(key)
        if not e:
            return 0, 0.0
        dates, cum = e
        a, b = bisect.bisect_left(dates, lo), bisect.bisect_left(dates, hi)
        return b - a, float(cum[b] - cum[a])

    out = {k: [] for k in A2}
    for r in rows:
        jk = norm_jockey(r.get("jockey"))
        hi = r["date"]
        y, m, d = (int(x) for x in hi.split("-"))
        lo = f"{y - 3:04d}-{m:02d}-{d:02d}"
        if not jk:
            for k in A2:
                out[k].append(NAN)
            continue
        gn, gt = cnt(gidx, ("all",), lo, hi)
        g = gt / gn if gn else NAN
        jn, jt = cnt(idx, (jk, "all"), lo, hi)
        j = (jt + K * g) / (jn + K)  # 騎手の3年の3着内率（少ない騎手は全体に寄せる）
        for tag, key in (("course", ("c", r["venue"], r["surface"], r["distance"])), ("venue", ("v", r["venue"], r["surface"]))):
            cn, ct = cnt(gidx, key, lo, hi)
            c = (ct + K * g) / (cn + K)  # そのコースの全騎手の3着内率
            exp = j * c / g
            n, t = cnt(idx, (jk,) + key, lo, hi)
            s = (t + K * exp) / (n + K)
            out[f"jk3_{tag}_n"].append(float(n))
            out[f"jk3_{tag}_top3"].append(s)
            out[f"jk3_{tag}_aff"].append(s / exp if exp > 0 else NAN)
    return out


# ---------- B 系統 ----------
def load_lines():
    """種牡馬 ID → (8系統, 34系統, 父の ID). 父の ID は重賞の4代血統表と全馬の血統から."""
    allh = json.loads((PED / "all" / "horses.json").read_text(encoding="utf-8"))
    graded = json.loads((PED / "horses.json").read_text(encoding="utf-8"))
    par: dict[str, str] = {}
    line: dict[str, str] = {}
    for h in graded.values():
        anc = {a["position"]: a for a in h.get("ancestors", [])}
        for pos, a in anc.items():
            if a.get("horseId") and anc.get(pos + "F", {}).get("horseId"):
                par[a["horseId"]] = anc[pos + "F"]["horseId"]
        if h.get("sireLine") and anc.get("F", {}).get("horseId"):
            line.setdefault(anc["F"]["horseId"], h["sireLine"])
    for hid, v in allh.items():
        f = (v.get("F") or [None])[0]
        if f:
            par.setdefault(hid, f)
            if v.get("line"):
                line.setdefault(f, v["line"])

    def chain(s):
        seen = []
        while s and s not in seen and len(seen) < 30:
            seen.append(s)
            s = par.get(s)
        return seen

    def info(s):
        if not s:
            return None
        ch = chain(s)
        l34 = next((line[x] for x in ch if x in line), None)  # 自分の系統がなければ、一番近い父系の先祖の系統
        if SS in ch:
            l34b, l8 = "サンデーサイレンス系", "サンデーサイレンス系"
        else:
            l34b, l8 = l34, (BIG8.get(l34, "その他") if l34 else None)
        return l8, l34b, par.get(s)

    return allh, info


def line_extras(rows: list[dict]) -> dict[str, list[float]]:
    allh, info = load_lines()
    rh = json.loads((PED / "all" / "race_horses.json").read_text(encoding="utf-8"))
    cache: dict[str, tuple] = {}

    def inf(s):
        if s not in cache:
            cache[s] = info(s)
        return cache[s]

    # 各行の系統（父・母父 × 3粒度）
    groups = []
    for r in rows:
        hid = rh.get(r["race_id"], {}).get(str(int(r["umaban"]))) if r.get("umaban") == r.get("umaban") else None
        h = allh.get(hid) if hid else None
        g = {}
        for side, pos in (("f", "F"), ("mf", "MF")):
            sid = (h.get(pos) or [None])[0] if h else None
            i = inf(sid) if sid else None
            g[("b8", side)] = i[0] if i else None
            g[("b34", side)] = i[1] if i else None
            g[("bff", side)] = i[2] if i else None
        groups.append(g)
    tags = ("b8", "b34", "bff")
    out = {c: [NAN] * len(rows) for t in tags for c in line_cols(t)}
    # 日付順に：その日の行を、前の日までの集計で計算してから、その日の分を足す
    cnt: dict[tuple, list] = defaultdict(lambda: [0, 0])
    order = sorted(range(len(rows)), key=lambda i: rows[i]["date"])
    i = 0
    while i < len(order):
        d = rows[order[i]]["date"]
        j = i
        while j < len(order) and rows[order[j]]["date"] == d:
            j += 1
        day = order[i:j]
        for k in day:
            r = rows[k]
            sk, ck, vk = ("s", r["surface"]), ("c", r["venue"], r["surface"], r["distance"]), ("v", r["venue"], r["surface"])
            sa = cnt[("ALL",) + sk]
            if not sa[0]:
                continue
            s_all = sa[1] / sa[0]
            ca, va = cnt[("ALL",) + ck], cnt[("ALL",) + vk]
            c_all = (ca[1] + K * s_all) / (ca[0] + K)
            v_all = (va[1] + K * s_all) / (va[0] + K)
            for t in tags:
                for side in ("f", "mf"):
                    gname = groups[k][(t, side)]
                    if gname is None:
                        continue
                    gs = cnt[(t, side, gname) + sk]
                    s_g = (gs[1] + K * s_all) / (gs[0] + K)
                    st = s_g / s_all
                    out[f"{t}_{side}_str"][k] = st
                    for lv, key, base in (("course", ck, c_all), ("venue", vk, v_all)):
                        e = cnt[(t, side, gname) + key]
                        exp = st * base
                        out[f"{t}_{side}_{lv}_aff"][k] = ((e[1] + K * exp) / (e[0] + K)) / exp
                        if side == "f" and lv == "course":
                            out[f"{t}_f_course_n"][k] = float(e[0])
        for k in day:
            r = rows[k]
            top3 = 1 if r["label"] else 0
            keys = [("s", r["surface"]), ("c", r["venue"], r["surface"], r["distance"]), ("v", r["venue"], r["surface"])]
            for key in keys:
                c = cnt[("ALL",) + key]
                c[0] += 1
                c[1] += top3
            for t in tags:
                for side in ("f", "mf"):
                    gname = groups[k][(t, side)]
                    if gname is None:
                        continue
                    for key in keys:
                        c = cnt[(t, side, gname) + key]
                        c[0] += 1
                        c[1] += top3
        i = j
    return out


def summarize(rows, E):
    """付く割合と分布（--check と結果の JSON 用）."""
    s = {}
    for k, v in E.items():
        a = np.array(v, float)
        ok = ~np.isnan(a)
        s[k] = {"coverage": round(float(ok.mean()), 4)}
        if ok.any():
            q = np.quantile(a[ok], [0.01, 0.5, 0.99])
            s[k].update({"p01": round(float(q[0]), 4), "median": round(float(q[1]), 4), "p99": round(float(q[2]), 4)})
    return s


def main() -> None:
    global TRAIN_FROM
    arg = sys.argv[1]
    if arg == "--check" and len(sys.argv) > 2:  # 試し：過去走を短くして軽く動かす（例 --check 2025）
        features.HISTORY_FROM = str(int(sys.argv[2]) - 1)
        TRAIN_FROM = f"{sys.argv[2]}-01-01"
    rows, hist = features.build_dataset(DATA)
    rows = [r for r in rows if TRAIN_FROM <= r["date"] < HOLDOUT]
    print("rows", len(rows), file=sys.stderr, flush=True)
    need = set(VARIANTS.get(arg, [])) if arg != "--check" else set(A2) | {c for t in ("b8", "b34", "bff") for c in line_cols(t)}
    E: dict[str, list[float]] = {}
    if need & set(A2):
        E.update(jockey_extras(rows, hist))
    if need - set(A2):
        E.update(line_extras(rows))
    summary = summarize(rows, {k: E[k] for k in sorted(need)})
    if arg == "--check":
        # 8系統の頭数の内訳も出す（父）
        print(json.dumps(summary, ensure_ascii=False, indent=1))
        return
    from train import PARAMS  # noqa: E402  （lightgbm が要るので、ここで読む）
    from tune_params import evaluate  # noqa: E402

    X0 = np.array([[r[f] for f in features.FEATURES] for r in rows], dtype=np.float64)
    cols = VARIANTS[arg]
    X = np.column_stack([X0] + [np.array(E[c], dtype=np.float64) for c in cols]) if cols else X0
    y = np.array([r["label"] for r in rows], float)
    year = np.array([r["date"][:4] for r in rows])
    race_id = np.array([r["race_id"] for r in rows])
    finish = np.array([r["finish"] if r["finish"] is not None else 99 for r in rows])
    res = evaluate(X, y, year, race_id, finish, PARAMS)
    out = {"variant": arg, "columns": cols, "holdout_from": HOLDOUT, "rows": len(rows), "summary": summary, "result": res}
    d = OUT / "jockey_line"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{arg}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
