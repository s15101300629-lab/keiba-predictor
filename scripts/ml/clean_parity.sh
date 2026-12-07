#!/usr/bin/env bash
# 2026-12-07：入力データの直しの形で本番と同じ学習（train.py）をして、Python と TS の一致テスト（parity.ts）を回す（ml-matrix 用）。
# モデル・store は commit しない。一致テストの出力だけ data/ml/seed_compare/clean/parity_result.txt に残す
cd "$(dirname "$0")"
python train.py > /tmp/train.log 2>&1
echo "train exit $?"; tail -30 /tmp/train.log
cd ../..
node --experimental-strip-types scripts/ml/parity.ts > /tmp/parity.txt 2>&1
echo "exit $?" >> /tmp/parity.txt
git checkout -- data/ml
mkdir -p data/ml/seed_compare/clean
{ echo "== train.py（最後の30行）"; tail -30 /tmp/train.log; echo "== parity.ts"; cat /tmp/parity.txt; } > data/ml/seed_compare/clean/parity_result.txt
tail -40 /tmp/parity.txt
