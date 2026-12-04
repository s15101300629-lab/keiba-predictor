#!/usr/bin/env bash
# 画面の確認用（2026-12-04）：この環境（クラウドのセッション）からは netkeiba が 403 なので、Actions で dev サーバーを立てて
# レース詳細・オッズの API の結果を保存する（data/ml/screen_check/）。セッションでは Playwright でこれを差し込んで画面を見る。
#   cd scripts/ml && bash screen_fetch.sh 202608050411
set -u
cd "$(dirname "$0")/../.."
RID="${1:-202608050411}"
export APP_PASSWORD=screencheck AUTH_SECRET=screencheck
npx next dev -p 3123 > /tmp/screen_dev.log 2>&1 &
DEV=$!
for i in $(seq 90); do curl -s -o /dev/null http://localhost:3123/login && break; sleep 2; done
TOK=$(node -e "console.log(require('crypto').createHmac('sha256','screencheck').update('screencheck').digest('base64url'))")
mkdir -p data/ml/screen_check
curl -s --max-time 600 -b "app_auth=$TOK" "http://localhost:3123/api/races/$RID" > "data/ml/screen_check/race_$RID.json"
curl -s --max-time 120 -b "app_auth=$TOK" "http://localhost:3123/api/odds/$RID" > "data/ml/screen_check/odds_$RID.json"
head -c 300 "data/ml/screen_check/race_$RID.json"; echo
head -c 300 "data/ml/screen_check/odds_$RID.json"; echo
kill $DEV 2>/dev/null || true  # 2つ目のレースでは npx が先に終わっていることがある
