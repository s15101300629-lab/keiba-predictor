"""出遅れ・不利の備考を、ほかの項目と組み合わせた列（比較用。features.py は触らない。2026-12-24）.

    cd scripts/ml && python slow_cols.py   # dataset_tt.npz（training_cols.py）＋ 下の列 → data/ml/cache/dataset_slow.npz（git には入れない）
    python slow_cols.py drop size,clean    # 使わないまとまりの列の名前（seed_compare.py --drop 用）

どの列も、そのレースの日より前の走だけで作る（騎手・厩舎の率も前の日まで）。遅れ＝出遅れ・出脚鈍い・躓く・アオる・スタート直後の不利
- size（遅れの大きさ）：遅れた走で、最初のコーナーの位置がいつもよりどれだけ後ろだったか。遅れると能力指数がどれだけ落ちる馬か
- clean（まともに走れたときの力）：備考のない走だけの能力指数（直近・最高・出走馬の中の差）、備考のある走も含めた値との差
- excuse（負けた理由・遅れても好走）：前走が遅れて人気より負けた分、近5走で遅れても3着以内だった回数、遅れた走の能力指数−いつもの値
- risk（今回遅れそうか）：馬・騎手・厩舎の遅れる率を合わせた見込み、出走馬の中の差、先行力・短距離・内枠との掛け合わせ
- pred（今回の遅れを予測）：馬の遅れ歴・騎手・厩舎・枠・馬番の偶数奇数・頭数・距離・競馬場・上の列で「今回遅れるか」を学習した確率（その年より前の年だけで学習）
- pace（展開）：先に行く馬が遅れる見込みを入れた、前に行く相手の数と、自分の位置取りの見込み・順位
"""

from __future__ import annotations

import sys
from collections import defaultdict
from itertools import groupby

import lightgbm as lgb
import numpy as np
from sklearn.metrics import roc_auc_score

import features
from train import DATA
from training_cols import CACHE, load_jsonl
from trip_fix import kinds_of

NAN = float("nan")
START = {"出遅れ", "出脚鈍い", "躓く・アオる", "スタート直後の不利"}
GROUPS = {
    "size": ["sl_drop_last1", "sl_drop_mean", "sl_abdrop"],
    "clean": ["sl_clean_w", "sl_clean_best", "sl_clean_w_rel", "sl_clean_gain", "sl_clean_n"],
    "excuse": ["sl_excuse_last1", "sl_good_n5", "sl_ab_when_slow"],
    "risk": ["sl_jk_excess", "sl_tr_excess", "sl_p", "sl_p_rel", "sl_p_front", "sl_p_short", "sl_p_inner"],
    "pred": ["sl_pred", "sl_pred_rel"],
    "pace": ["sl_front_rivals", "sl_exp_pos", "sl_exp_pos_rank"],
}
COLS = [c for g in GROUPS.values() for c in g]
RUNS = 10       # 馬の過去走の数
DECAY = 0.8
K_HORSE, K_PEOPLE = 4.0, 50.0  # 率を平均へ寄せる強さ
FRONT = 0.25    # 最初のコーナーの位置がこれより前なら「前に行く馬」


def mean(xs) -> float:
    xs = sorted(xs)
    return sum(xs) / len(xs) if xs else NAN


def first_pos(h: dict, field: int) -> float:
    p = next((x for x in (h.get("corner_positions") or []) if x), None)
    return NAN if p is None or field < 2 else (p - 1) / (field - 1)


def horse_cols(runs: list[dict], surface: int, all_rate: float) -> dict:
    """過去走だけで決まる列と、途中の値（_ で始まる）."""
    f = dict.fromkeys(COLS, NAN)
    sel = runs[-RUNS:]
    clean_pos = [r["pos"] for r in sel if not r["slow"] and r["pos"] == r["pos"]]
    slow_pos = [r["pos"] for r in sel if r["slow"] and r["pos"] == r["pos"]]
    usual = mean(clean_pos if clean_pos else slow_pos)
    n_slow = sum(r["slow"] for r in runs)
    f["_rate"] = (n_slow + K_HORSE * all_rate) / (len(runs) + K_HORSE)
    f["_usual"] = usual
    drop = NAN
    if clean_pos and slow_pos:
        n = len(slow_pos)
        drop = (mean(slow_pos) - usual) * n / (n + 1)
    f["_drop"] = 0.1 if drop != drop else drop
    if not runs:
        return f
    last = runs[-1]
    f["sl_drop_mean"] = drop
    if not last["slow"]:
        f["sl_drop_last1"] = f["sl_excuse_last1"] = 0.0
    else:
        f["sl_drop_last1"] = last["pos"] - mean(clean_pos) if clean_pos else NAN
        f["sl_excuse_last1"] = NAN if last["finish"] is None or not last["pop"] else (last["finish"] - last["pop"]) / last["field"]
    f["sl_good_n5"] = float(sum(1 for r in runs[-5:] if r["slow"] and r["finish"] is not None and r["finish"] <= 3))
    same = [r for r in runs if r["surface"] == surface and r["ab"] is not None][-RUNS:][::-1]
    clean = [r["ab"] for r in same if not r["any"]]
    slow = [r["ab"] for r in same if r["slow"]]
    f["sl_clean_n"] = float(len(clean))
    if clean:
        w = [DECAY ** i for i in range(len(clean))]
        f["sl_clean_w"] = sum(a * b for a, b in zip(w, clean)) / sum(w)
        f["sl_clean_best"] = max(clean)
        w = [DECAY ** i for i in range(len(same))]
        f["sl_clean_gain"] = f["sl_clean_w"] - sum(a * r["ab"] for a, r in zip(w, same)) / sum(w)
    if clean and slow:
        n = len(slow)
        f["sl_abdrop"] = (mean(clean) - mean(slow)) * n / (n + 2)
    if slow and len(same) > 1:
        f["sl_ab_when_slow"] = max(slow) - mean([r["ab"] for r in same])
    return f


def predict_slow(X: np.ndarray, y: np.ndarray, year: np.ndarray) -> np.ndarray:
    """今回遅れる確率。年ごとに、その前の年までの走で学習する（最初の年は NaN）."""
    p = np.full(len(y), np.nan)
    for t in sorted(set(year))[1:]:
        fit, use = year < t, year == t
        b = lgb.train(dict(objective="binary", learning_rate=0.05, num_leaves=31, min_data_in_leaf=200, feature_fraction=0.6, bagging_fraction=0.8,
                           bagging_freq=1, verbose=-1, seed=1), lgb.Dataset(X[fit], y[fit]), 250)
        p[use] = b.predict(X[use])
        print("今回遅れるかの予測", t, "AUC", round(roc_auc_score(y[use], p[use]), 4), file=sys.stderr, flush=True)
    return p


def build() -> dict[str, list[float]]:
    remarks = {rid: {h["umaban"]: h["remark"] or "" for h in hs} for rid, hs in load_jsonl("remarks-member").items()}
    races = features.load_races(DATA)
    runs: dict[str, list[dict]] = defaultdict(list)
    # 騎手・厩舎：[騎乗数, 遅れの数, 馬の率から見込んだ遅れの数]
    people: dict[tuple, list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0])
    total = [0, 0]
    out: dict[str, list[float]] = {}
    extra: list[list[float]] = []  # 今回の遅れを予測する材料
    slow_now: list[bool] = []
    years: list[str] = []
    race_of: list[str] = []
    for _, same_day in groupby(races, key=lambda r: r["date"]):
        later = []
        rate = (total[1] + 25) / (total[0] + 100)
        for r in same_day:
            texts = remarks.get(r["race_id"], {})
            fs = []
            for h in r["runners"]:
                f = horse_cols(runs[h["horse"]], r["surface"], rate)
                who = [("jk", features.norm_jockey(h.get("jockey"))), ("tr", features.norm_jockey(h.get("trainer")))]
                ex = {}
                for key in who:
                    n, s, e = people[key]
                    ex[key[0]] = (s - e) / (n + K_PEOPLE)
                f["sl_jk_excess"], f["sl_tr_excess"] = ex["jk"], ex["tr"]
                p = f["sl_p"] = min(0.95, max(0.02, f["_rate"] + ex["jk"] + ex["tr"]))
                usual = f["_usual"]
                f["sl_p_front"] = p * (1 - usual)
                f["sl_p_short"] = p * max(0.0, (2000 - (r["distance"] or 2000)) / 1000)
                f["sl_p_inner"] = p * (1 - ((h.get("umaban") or 1) - 1) / max(1, r["field_size"] - 1))
                f["sl_exp_pos"] = usual + p * f["_drop"]
                past = [x["slow"] for x in runs[h["horse"]]]
                extra.append([*(float(past[-1 - j]) if len(past) > j else NAN for j in range(3)), len(past), sum(past) / len(past) if past else NAN,
                              (h.get("umaban") or 0) % 2, h.get("umaban") or 0, r["field_size"], r["distance"] or 0, r["surface"], r["venue"],
                              h.get("weight") or NAN])
                fs.append(f)
                kinds = kinds_of(texts.get(h.get("umaban"), ""))
                slow = bool(kinds & START)
                slow_now.append(slow)
                years.append(r["date"][:4])
                race_of.append(r["race_id"])
                later.append((h["horse"], who, f["_rate"], slow, {
                    "surface": r["surface"], "finish": h["finish"], "pop": h.get("popularity"), "field": r["field_size"], "ab": h["ab"],
                    "pos": first_pos(h, r["field_size"]), "slow": slow, "any": bool(kinds)}))
            mp, mc = mean([f["sl_p"] for f in fs]), mean([f["sl_clean_w"] for f in fs if f["sl_clean_w"] == f["sl_clean_w"]])
            pos = [f["sl_exp_pos"] for f in fs]
            front = [(1 - f["sl_p"]) if f["_usual"] == f["_usual"] and f["_usual"] < FRONT else 0.0 for f in fs]
            for i, (f, h) in enumerate(zip(fs, r["runners"])):
                f["sl_p_rel"], f["sl_clean_w_rel"] = f["sl_p"] - mp, f["sl_clean_w"] - mc
                f["sl_front_rivals"] = float(sum(sorted(x for j, x in enumerate(front) if j != i)))
                if pos[i] == pos[i]:
                    f["sl_exp_pos_rank"] = (1 + sum(1 for x in pos if x < pos[i] - 1e-9)) / len(pos)
                out[f"{r['race_id']}-{h.get('umaban')}"] = [f[c] for c in COLS]
        for horse, who, hr, slow, run in later:  # この日のものは、次の日から使う
            runs[horse].append(run)
            total[0] += 1
            total[1] += slow
            for key in who:
                v = people[key]
                v[0] += 1
                v[1] += slow
                v[2] += hr
    keys = list(out)
    if len(keys) != len(extra):
        raise SystemExit(f"行の数が合わない {len(keys)} {len(extra)}")
    p = predict_slow(np.hstack([np.array(list(out.values())), np.array(extra)]), np.array(slow_now, dtype=float), np.array(years))
    group = np.unique(np.array(race_of), return_inverse=True)[1]
    rel = p - (np.bincount(group, p) / np.bincount(group))[group]
    a, b = COLS.index("sl_pred"), COLS.index("sl_pred_rel")
    for i, k in enumerate(keys):
        out[k][a], out[k][b] = float(p[i]), float(rel[i])
    return out


def main() -> None:
    if len(sys.argv) > 2 and sys.argv[1] == "drop":
        print(",".join(c for g in sys.argv[2].split(",") for c in GROUPS[g]))
        return
    cols = build()
    d = dict(np.load(CACHE / "dataset_tt.npz"))
    names = [str(x) for x in d["features"]]
    um = d["X"][:, names.index("umaban")].astype(int)
    add = np.array([cols[f"{r}-{u}"] for r, u in zip(d["race_id"].astype(str), um)], dtype=d["X"].dtype)
    d["X"] = np.hstack([d["X"], add])
    d["features"] = np.array([*names, *COLS])
    np.savez_compressed(CACHE / "dataset_slow.npz", **d)
    print(f"wrote dataset_slow.npz {d['X'].shape}", file=sys.stderr)


if __name__ == "__main__":
    main()
