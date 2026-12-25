"""厩舎コメント（netkeiba の会員向け）の新しい列を、学習用の表に足す（比較用。features.py は触らない。2026-12-24）.

    cd scripts/ml && python training_cols.py && python comment_cols.py   # dataset_tt.npz ＋ 新しい列 → data/ml/cache/dataset_cm.npz（git には入れない）
    python seed_compare.py fit TAG 名前 SEED --dataset ../../data/ml/cache/dataset_cm.npz --drop "$(python comment_cols.py drop mark,text)"

入力：data/comments-member/<年>.jsonl（collect_comments.py。暗号化してコミットしてあるので、先に戻す）
コメントが付くのは新馬戦と特別レースだけ。付かないレースは全部欠け
- mark（評価の印）：印ごとの3着内率（前日まで。全体の率へ縮める）、出走馬の中の差・順位、その馬の前回の印の率との差
- text（文章）：文字の並び（2〜4文字）から、3着以内（score）と「市場の見込みより上に来るか」（beat）を当てる線形モデル。
  半年ごとに、その半年の始まる日より前のレースだけで学習して、その半年の点数を付ける（最初の1年は点数なし）。出走馬の中の差・順位、前回の点数との差
ログには数だけを出す（本文は公開できない）
"""

from __future__ import annotations

import csv
import json
import math
import re
import sys
import unicodedata
from collections import defaultdict
from itertools import groupby
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import log_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data/ml/cache"
NAN = float("nan")

GROUPS = {
    "mark": ["cm_mark_rate", "cm_mark_rel", "cm_mark_rank", "cm_mark_prev_diff"],
    "text": ["cm_score", "cm_score_rel", "cm_score_rank", "cm_score_prev_diff", "cm_beat", "cm_beat_rel", "cm_beat_rank"],
}
COLS = [c for g in GROUPS.values() for c in g]
MARK_K = 50.0  # 印ごとの率を全体の率へ縮める強さ（短評の CRIT_K と同じ）
LOG_C = [0.1, 0.3, 1.0, 3.0]  # 3着以内の文章モデルの正則化の候補
RIDGE = [3.0, 10.0, 30.0, 100.0]  # 市場との差の文章モデルの正則化の候補


def body(h: dict) -> str:
    """見出しと本文。見出しの記者名〈…〉は外す."""
    t = re.sub(r"〈.*?〉", "", h.get("title") or "")
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", t + "。" + (h.get("comment") or "")))


def load_rows() -> list[dict]:
    """コメントのあるレースの出走馬（取消・除外は外す）. 日付・レース・馬番の順."""
    comments = {}
    for path in sorted((ROOT / "data/comments-member").glob("*.jsonl")):
        for line in path.open(encoding="utf-8"):
            r = json.loads(line)
            comments[r["race_id"]] = {h["umaban"]: h for h in r["horses"]}
    rows = []
    for path in sorted((ROOT / "data/jra-seiseki/csv").glob("*/results.csv")):
        for r in csv.DictReader(path.open(encoding="utf-8")):
            if r["race_id"] not in comments or r["status"] in ("取消", "除外") or not r["umaban"]:
                continue
            h = comments[r["race_id"]].get(int(r["umaban"]))
            rows.append({"date": r["date"], "race_id": r["race_id"], "umaban": int(r["umaban"]), "horse_id": h and h["horse_id"],
                         "mark": h and h["mark"], "text": body(h) if h and h["comment"] else "",
                         "top3": int(r["finish"].isdigit() and int(r["finish"]) <= 3), "odds": float(r["odds"]) if r["odds"] else NAN})
    rows.sort(key=lambda x: (x["date"], x["race_id"], x["umaban"]))
    print(f"コメントのあるレース {len(comments)}・出走馬 {len(rows)}・本文なし {sum(not r['text'] for r in rows)}", file=sys.stderr, flush=True)
    return rows


def market_logit(rows: list[dict]) -> np.ndarray:
    """市場の見込みの材料：レースの中でそろえた単勝の勝率の logit と、頭数の log."""
    out = np.full((len(rows), 2), NAN)
    i = 0
    for _, g in groupby(rows, key=lambda x: x["race_id"]):
        g = list(g)
        inv = [1 / r["odds"] if r["odds"] > 0 else NAN for r in g]
        s = sum(x for x in inv if x == x)
        for x in inv:
            if x == x and 0 < x / s < 1:
                out[i] = (math.log(x / s / (1 - x / s)), math.log(len(g)))
            i += 1
    return out


def text_scores(rows: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    date = np.array([r["date"] for r in rows])
    text = np.array([r["text"] for r in rows], dtype=object)
    y = np.array([r["top3"] for r in rows])
    mk = market_logit(rows)
    has = np.array([bool(t) for t in text])
    has_mk = ~np.isnan(mk[:, 0])

    def models(before: str, c: float, alpha: float):
        m = has & (date < before)
        vec = TfidfVectorizer(analyzer="char", ngram_range=(2, 4), min_df=20, sublinear_tf=True, dtype=np.float32)
        X = vec.fit_transform(text[m])
        score = LogisticRegression(C=c, solver="liblinear", random_state=0).fit(X, y[m])
        k = has_mk[m]
        market = LogisticRegression(C=1e6).fit(mk[m][k], y[m][k])
        beat = Ridge(alpha=alpha, solver="sparse_cg", random_state=0).fit(X[np.flatnonzero(k)], y[m][k] - market.predict_proba(mk[m][k])[:, 1])
        return vec, score, market, beat

    # 正則化は 2020年までで決める（比べる年 2024〜2026 は見ない）：2019年までで学習 → 2020年
    va = has & has_mk & (date >= "2020-01-01") & (date < "2021-01-01")
    best_c, best_a = None, None
    for c, a in zip(LOG_C, RIDGE):
        vec, score, market, beat = models("2020-01-01", c, a)
        Xv = vec.transform(text[va])
        ll = log_loss(y[va], score.predict_proba(Xv)[:, 1])
        mse = float(np.mean((y[va] - market.predict_proba(mk[va])[:, 1] - beat.predict(Xv)) ** 2))
        base = float(np.mean((y[va] - market.predict_proba(mk[va])[:, 1]) ** 2))
        print(f"C={c} logloss {ll:.5f} / alpha={a} 市場との差の二乗誤差 {mse:.6f}（文章なし {base:.6f}）", file=sys.stderr, flush=True)
        best_c = min(best_c or (ll, c), (ll, c))
        best_a = min(best_a or (mse, a), (mse, a))

    s, b = np.full(len(rows), NAN), np.full(len(rows), NAN)
    for yr in sorted({d[:4] for d in date})[1:]:
        for lo, hi in ((f"{yr}-01-01", f"{yr}-07-01"), (f"{yr}-07-01", f"{int(yr) + 1}-01-01")):
            m = has & (date >= lo) & (date < hi)
            if not m.any():
                continue
            vec, score, _, beat = models(lo, best_c[1], best_a[1])
            X = vec.transform(text[m])
            s[m], b[m] = score.decision_function(X), beat.predict(X)
        m = has & has_mk & np.array([d[:4] == yr for d in date])
        print(f"{yr}: 文章だけの AUC {roc_auc_score(y[m], s[m]):.4f}・市場 {roc_auc_score(y[m], mk[m][:, 0]):.4f}・beat {roc_auc_score(y[m], b[m]):.4f}",
              file=sys.stderr, flush=True)
    return s, b


def in_field(values: list[float]) -> tuple[list[float], list[float]]:
    """出走馬の中の差（値−平均）と順位（大きいほど1に近い順位÷値のある頭数）."""
    ok = sorted(v for v in values if v == v)
    if not ok:
        return [NAN] * len(values), [NAN] * len(values)
    m = sum(ok) / len(ok)
    return ([v - m if v == v else NAN for v in values],
            [(sum(1 for x in ok if x > v) + 1) / len(ok) if v == v else NAN for v in values])


def build() -> dict[str, list[float]]:
    rows = load_rows()
    score, beat = text_scores(rows)
    for r, a, b in zip(rows, score, beat):
        r["score"], r["beat"] = float(a), float(b)
    marks: dict[int, list[int]] = defaultdict(lambda: [0, 0])
    total = [0, 0]
    prev: dict[str, tuple[float, float]] = {}  # 馬 → 前回の（印の率, 文章の点数）
    out = {}
    for _, day in groupby(rows, key=lambda x: x["date"]):
        day = list(day)
        later = []
        for rid, race in groupby(day, key=lambda x: x["race_id"]):
            race = list(race)
            rates = []
            for r in race:
                n, t = marks[r["mark"]] if r["mark"] is not None else (0, 0)
                rates.append((t + MARK_K * total[1] / total[0]) / (n + MARK_K) if r["mark"] is not None and total[0] else NAN)
            f = {"cm_mark_rate": rates, "cm_score": [r["score"] for r in race], "cm_beat": [r["beat"] for r in race]}
            f["cm_mark_rel"], f["cm_mark_rank"] = in_field(rates)
            f["cm_score_rel"], f["cm_score_rank"] = in_field(f["cm_score"])
            f["cm_beat_rel"], f["cm_beat_rank"] = in_field(f["cm_beat"])
            last = [prev.get(r["horse_id"], (NAN, NAN)) for r in race]
            f["cm_mark_prev_diff"] = [v - p[0] for v, p in zip(rates, last)]
            f["cm_score_prev_diff"] = [v - p[1] for v, p in zip(f["cm_score"], last)]
            for i, r in enumerate(race):
                out[f"{rid}-{r['umaban']}"] = [f[c][i] for c in COLS]
                if r["horse_id"]:
                    later.append((r["horse_id"], (rates[i], r["score"])))
        for r in day:  # この日のものは、次の日から使う
            total[0] += 1
            total[1] += r["top3"]
            if r["mark"] is not None:
                marks[r["mark"]][0] += 1
                marks[r["mark"]][1] += r["top3"]
        prev.update(later)
    print("印ごとの [出走, 3着以内]", {k: v for k, v in sorted(marks.items()) if v[0]}, file=sys.stderr, flush=True)
    return out


def main() -> None:
    if len(sys.argv) > 2 and sys.argv[1] == "drop":
        print(",".join(c for g in sys.argv[2].split(",") for c in GROUPS[g]))
        return
    cols = build()
    d = dict(np.load(CACHE / "dataset_tt.npz"))
    names = [str(x) for x in d["features"]]
    um = d["X"][:, names.index("umaban")].astype(int)
    empty = [NAN] * len(COLS)
    add = np.array([cols.get(f"{r}-{u}", empty) for r, u in zip(d["race_id"].astype(str), um)], dtype=d["X"].dtype)
    year = np.array([x[:4] for x in d["date"].astype(str)])
    for y in sorted(set(year)):
        m = year == y
        print(y, int(m.sum()), *(f"{c} {np.mean(~np.isnan(add[m, COLS.index(c)])):.4f}" for c in ("cm_mark_rate", "cm_score", "cm_score_prev_diff")), file=sys.stderr)
    # 本番の項目に入っている列（表は鍵なしで作るので全部欠け）は、ここで作った値に置き換える
    old = [k for k, n in enumerate(names) if n not in COLS]
    d["X"] = np.hstack([d["X"][:, old], add])
    d["features"] = np.array([*(names[k] for k in old), *COLS])
    np.savez_compressed(CACHE / "dataset_cm.npz", **d)
    print(f"wrote dataset_cm.npz {d['X'].shape}", file=sys.stderr)


if __name__ == "__main__":
    main()
