"""build_dataset の結果（rows）を、同じ入力のあいだは作り直さずに使い回す（2026-12-08、再学習の時間の対策）.

再学習（ml-train.yml）は、train.py・train_stack.py・train_longshot.py（backtest_value.prepare）・backtest_value.py・backtest_marks.py・
drift.py の6か所で、同じ入力から build_dataset を作り直していた（1回 約30分、合計 約3時間）。
- train.py は今までどおり作り直し（hist が要る）、その rows を save_rows で data/ml/cache/rows.pkl に保存する
- ほかは build_dataset_cached(DATA)：入力ファイルの中身（成績表・調教・血統・馬場・海外・地方・上がりの係数・features.py）の
  ハッシュが保存したときと同じときだけ rows を読む。違えば（途中の手順で入力が変わったとき）今までどおり作り直して保存し直す
- 読み込みに失敗したとき・ファイルがないときも作り直す。結果は作り直したときと同じ（pickle はそのまま戻す）
- data/ml/cache は git に入れない
"""

from __future__ import annotations

import hashlib
import pickle
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import features  # noqa: E402

CACHE = HERE.parent.parent / "data" / "ml" / "cache" / "rows.pkl"
CHUNK = 20000
INPUTS = [("jra-seiseki/json", "*.json"), ("training", "*.jsonl"), ("training-times", "*.jsonl"), ("comments-member", "*.jsonl"), ("pedigree", "*"), ("baba", "*"), ("overseas", "*"), ("nar", "*")]


def _files(data_root: Path) -> list[Path]:
    data = data_root.parent  # data/
    out: list[Path] = []
    for sub, pat in INPUTS:
        base = data / sub
        out += sorted(p for p in base.rglob(pat) if p.is_file()) if base.exists() else []
    out.append(data / "ml" / "agari_estimate.json")
    out += [HERE / "features.py", HERE / "training_feats.py", HERE / "comment_feats.py"]
    return [p for p in out if p.exists()]


def fingerprint(data_root: Path) -> str:
    h = hashlib.sha256()
    for p in _files(data_root):
        h.update(str(p.relative_to(HERE.parent.parent)).encode())
        h.update(b"\0")
        h.update(hashlib.sha256(p.read_bytes()).digest())
    return h.hexdigest()


def save_rows(rows: list[dict], data_root: Path) -> None:
    t = time.time()
    try:
        fp = fingerprint(data_root)
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        tmp = CACHE.with_suffix(".tmp")
        # 全部を1回で pickle すると、同じ値の記録（memo）でメモリが数GB 増えて学習ごと落ちる（手元で確認）。
        # 2万行ずつ別々に pickle して、記録を行ごとに捨てる
        with tmp.open("wb") as f:
            pickle.dump({"fingerprint": fp, "n_features": len(features.FEATURES), "n_rows": len(rows)}, f, protocol=5)
            for i in range(0, len(rows), CHUNK):
                pickle.dump(rows[i : i + CHUNK], f, protocol=5)
        tmp.replace(CACHE)
        print(f"dataset_cache: saved {len(rows)} rows ({CACHE.stat().st_size / 1e9:.2f} GB, {time.time() - t:.0f}s)", file=sys.stderr, flush=True)
    except Exception as e:  # 保存できなくても学習は続ける
        print(f"dataset_cache: save failed: {e!r}", file=sys.stderr, flush=True)
        CACHE.unlink(missing_ok=True)


def build_dataset_cached(data_root: Path) -> list[dict]:
    """features.build_dataset(data_root)[0] と同じ rows（hist は返さない）."""
    t = time.time()
    if CACHE.exists():
        try:
            fp = fingerprint(data_root)
            with CACHE.open("rb") as f:
                d = pickle.load(f)
                if d["fingerprint"] == fp and d["n_features"] == len(features.FEATURES):
                    rows: list[dict] = []
                    while len(rows) < d["n_rows"]:
                        rows.extend(pickle.load(f))
                    if len(rows) == d["n_rows"]:
                        print(f"dataset_cache: hit {len(rows)} rows ({time.time() - t:.0f}s)", file=sys.stderr, flush=True)
                        return rows
            print("dataset_cache: miss（入力が保存したときと違う）", file=sys.stderr, flush=True)
            rows = []
        except Exception as e:
            print(f"dataset_cache: load failed: {e!r}", file=sys.stderr, flush=True)
    rows, _ = features.build_dataset(data_root)
    save_rows(rows, data_root)
    return rows
