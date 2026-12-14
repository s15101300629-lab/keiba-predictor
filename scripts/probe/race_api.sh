#!/usr/bin/env bash
# レース詳細 API の結果を Actions で取って data/ml/probe/ に保存する（調べもの用。netkeiba がクラウドのセッションから取れないため）
set -u
RID="$1"
export APP_PASSWORD=probe AUTH_SECRET=probe
npx next dev -p 3123 > /tmp/next.log 2>&1 &
for i in $(seq 1 60); do curl -s -o /dev/null http://localhost:3123/login && break; sleep 2; done
TOKEN=$(node -e 'const c=require("crypto");process.stdout.write(c.createHmac("sha256","probe").update("probe").digest("base64url"))')
mkdir -p data/ml/probe
curl -s -m 600 -b "app_auth=$TOKEN" "http://localhost:3123/api/races/$RID" > "data/ml/probe/$RID.json"
head -c 400 "data/ml/probe/$RID.json"; echo
curl -s -o "data/ml/probe/${RID}_shutuba.html" -A data-collector/1.0 "https://race.netkeiba.com/race/shutuba.html?race_id=$RID"
tail -30 /tmp/next.log
