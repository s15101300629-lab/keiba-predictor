"""会員向けの中身を含むファイルの暗号化・復号（鍵は環境変数 TRAINING_TIMES_KEY。リポジトリは public なので平文ではコミットしない）.

    python secret_files.py decrypt                    # data/training-times・data/comments-member の *.jsonl.gz.enc → .jsonl（.gitignore 済み）
    python secret_files.py encrypt-year 2026 行数 [comments-member]   # その年の .jsonl の行数が、前の行数と違うときだけ .enc を作り直す

形は gzip → openssl enc -aes-256-cbc -pbkdf2 -iter 200000。アプリ・Node の読み方は app/lib/ml/secret.ts
"""

from __future__ import annotations

import gzip
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FOLDERS = ("training-times", "comments-member")  # 会員向けのページを1年1ファイルで置いてある場所
SIDE = ROOT / "data/ml/tt_side"  # コミットするファイル（parity.json など）から抜いた会員向けの列
KEY = "TRAINING_TIMES_KEY"


def _openssl(args: list[str], data: bytes) -> bytes:
    return subprocess.run(["openssl", "enc", *args, "-aes-256-cbc", "-pbkdf2", "-iter", "200000", "-pass", f"env:{KEY}"],
                          input=data, stdout=subprocess.PIPE, check=True).stdout


def write(path: Path, data: bytes) -> None:
    if not os.environ.get(KEY):
        raise SystemExit(f"{KEY} がない（{path.name} を暗号化できない）")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_openssl(["-salt"], gzip.compress(data, mtime=0)))


def read(path: Path) -> bytes:
    if not os.environ.get(KEY):
        raise SystemExit(f"{KEY} がない（{path.name} を戻せない）")
    return gzip.decompress(_openssl(["-d"], path.read_bytes()))


def write_side(name: str, obj) -> None:
    write(SIDE / f"{name}.json.gz.enc", json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode())


def main() -> None:
    if sys.argv[1] == "decrypt":
        for p in [p for d in FOLDERS for p in sorted((ROOT / "data" / d).glob("*.jsonl.gz.enc"))]:
            data = read(p)
            p.with_name(p.name.removesuffix(".gz.enc")).write_bytes(data)
            print(p.parent.name, p.name, data.count(b"\n"), "レース", file=sys.stderr)
    elif sys.argv[1] == "encrypt-year":
        folder = sys.argv[4] if len(sys.argv) > 4 else FOLDERS[0]
        p = ROOT / "data" / folder / f"{sys.argv[2]}.jsonl"
        data = p.read_bytes()
        n = data.count(b"\n")
        if n == int(sys.argv[3]):
            print("新しいレースなし", file=sys.stderr)
            return
        write(p.with_name(f"{p.name}.gz.enc"), data)
        print(f"{folder}/{p.name}: {sys.argv[3]} → {n} レース", file=sys.stderr)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
