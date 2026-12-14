"""間接対決（2026-12-14、依頼者の指示）の新しい列を作り、学習用の表に足した表を作る.

    cd scripts/ml && python ind_cols.py   # data/ml/cache/dataset.npz → data/ml/cache/dataset_ind.npz（git には入れない）

features.py は触らない（採用が決まってから features.py/ts に移す）。列は行の鍵「race_id-馬番」で dataset.npz に合わせる。
どの列も、そのレースの日より前の走だけで作る（同じ日の他のレースは使わない）。

間接対決：今回の馬 A と、今回の相手 B が、それぞれ過去に同じ馬 C と戦っていたとき（A と B が同じレースでなくてよい）、
A と C の関係・B と C の関係から A と B の上下を見積もる。C は A・B 以外ならだれでもよい（今回の出走馬でもよい）。
- A と C の関係：A と C が同じレースで、ともに着順があった走ごとに、先着なら +1・先着されたら −1（平均 s_AC）と、
  タイム差 m_AC＝C の勝ち馬との差 − A の勝ち馬との差（秒。±2 で切る。平均）。何度も戦っていれば平均
- A と B を C でつないだ値：s_AC − s_BC（−2〜+2）、m_AC − m_BC（±2 で切る）
- B ごとに、つないだ C 全部の平均をとり、それを B どうしで平均する（相手1頭ずつ同じ重み）

列（IND_COLS）
- ind_n：間接対決でつながった今回の相手の数
- ind_c：つないだ C の数の合計（B ごとの C の数の合計）
- ind_ahead：(s_AC − s_BC) ÷ 2 の平均（−1〜+1。+ が A が上）
- ind_margin：m_AC − m_BC の平均（秒。+ が A が上）
- ind_margin_rank：ind_margin の出走馬の中の順位 ÷ 頭数（大きい方が1位。欠損の馬は欠損）
- ind_ahead_rank：ind_ahead で同じ
"""

from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import load_races  # noqa: E402
from train import DATA, OUT  # noqa: E402

NAN = float("nan")
IND_COLS = ["ind_n", "ind_c", "ind_ahead", "ind_margin", "ind_margin_rank", "ind_ahead_rank"]
CLIP = 2.0


def clip(x: float) -> float:
    return max(-CLIP, min(CLIP, x))


def rank_of(vals: list[float]) -> list[float]:
    """大きい方が1位の順位 ÷ 頭数（欠損は欠損。同じ値は同じ順位＝小さい方）."""
    n = len(vals)
    ok = sorted((v for v in vals if v == v), reverse=True)
    return [NAN if v != v else (ok.index(v) + 1) / n for v in vals]


def race_cols(names: list[str], opp: dict) -> list[list[float]]:
    # C → [(今回の馬の番号, s, m)]
    inv: dict[str, list[tuple[int, float, float]]] = defaultdict(list)
    for i, a in enumerate(names):
        for c, (ss, ns, sm, nm) in opp.get(a, {}).items():
            inv[c].append((i, ss / ns, sm / nm if nm else NAN))
    k = len(names)
    # (A, B) → [s 差の合計, 数, m 差の合計, 数]
    acc = [[None] * k for _ in range(k)]
    for c, lst in inv.items():
        if len(lst) < 2:
            continue
        for ia, sa, ma in lst:
            for ib, sb, mb in lst:
                if ia == ib:
                    continue
                v = acc[ia][ib]
                if v is None:
                    v = acc[ia][ib] = [0.0, 0, 0.0, 0]
                v[0] += (sa - sb) / 2
                v[1] += 1
                if ma == ma and mb == mb:
                    v[2] += clip(ma - mb)
                    v[3] += 1
    out = []
    for ia in range(k):
        bs = [v for v in acc[ia] if v is not None]
        ahead = [v[0] / v[1] for v in bs]
        marg = [v[2] / v[3] for v in bs if v[3]]
        out.append([float(len(bs)), float(sum(v[1] for v in bs)),
                    sum(ahead) / len(ahead) if ahead else NAN, sum(marg) / len(marg) if marg else NAN])
    mr = rank_of([r[3] for r in out])
    ar = rank_of([r[2] for r in out])
    for r, a, b in zip(out, mr, ar):
        r += [a, b]
    return out


def main() -> None:
    src = OUT / "cache" / "dataset.npz"
    dst = OUT / "cache" / "dataset_ind.npz"
    races = load_races(DATA)
    print("races", len(races), file=sys.stderr)
    # opp[A][C] = [s の合計, s の数, m の合計, m の数]（前日までの走だけ）
    opp: dict[str, dict[str, list]] = defaultdict(dict)
    out: dict[str, list[float]] = {}
    i = 0
    while i < len(races):
        day = races[i]["date"]
        same = []
        while i < len(races) and races[i]["date"] == day:
            same.append(races[i])
            i += 1
        for r in same:
            names = [h["horse"] for h in r["runners"]]
            for h, v in zip(r["runners"], race_cols(names, opp)):
                out[f"{r['race_id']}-{h['umaban']}"] = v
        for r in same:
            fin = [h for h in r["runners"] if h["finish"] is not None]
            for a in fin:
                da = opp[a["horse"]]
                for c in fin:
                    if c is a or c["horse"] == a["horse"]:
                        continue
                    v = da.get(c["horse"])
                    if v is None:
                        v = da[c["horse"]] = [0.0, 0, 0.0, 0]
                    v[0] += 1.0 if a["finish"] < c["finish"] else (-1.0 if a["finish"] > c["finish"] else 0.0)
                    v[1] += 1
                    if a["time_diff"] is not None and c["time_diff"] is not None:
                        v[2] += clip(c["time_diff"] - a["time_diff"])
                        v[3] += 1
        if day[8:] == "01" and day[5:7] == "01":
            print(day, len(out), file=sys.stderr, flush=True)

    if not src.exists():
        print("dataset.npz がないので集計だけ", file=sys.stderr)
        v = np.array(list(out.values()))
        for j, c in enumerate(IND_COLS):
            print(c, "欠損", round(float(np.isnan(v[:, j]).mean()), 3), "平均", round(float(np.nanmean(v[:, j])), 4), file=sys.stderr)
        return
    d = dict(np.load(src))
    names = [str(x) for x in d["features"]]
    um = d["X"][:, names.index("umaban")].astype(int)
    keys = [f"{rid}-{u}" for rid, u in zip(d["race_id"].astype(str), um)]
    miss = sum(k not in out for k in keys)
    if miss:
        raise SystemExit(f"列のない行：{miss}")
    add = np.array([out[k] for k in keys], dtype=d["X"].dtype)
    d["X"] = np.hstack([d["X"], add])
    d["features"] = np.array(names + IND_COLS)
    np.savez_compressed(dst, **d)
    print(f"wrote {dst} rows {len(keys)}", file=sys.stderr)
    for j, c in enumerate(IND_COLS):
        v = add[:, j]
        print(c, "欠損", round(float(np.isnan(v).mean()), 3), "平均", round(float(np.nanmean(v)), 4), file=sys.stderr)
    # 3着以内との相関（レース内 AUC の代わりに全体の相関、目安）
    y = d["label"].astype(float)
    for j, c in enumerate(IND_COLS):
        v = add[:, j]
        ok = ~np.isnan(v)
        print(c, "3着以内との相関", round(float(np.corrcoef(v[ok], y[ok])[0, 1]), 4), file=sys.stderr)


if __name__ == "__main__":
    main()
