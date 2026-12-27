"""netkeiba の 403 の原因を調べる（Actions の接続元ごとに、どのホストが断るか・応答の中身）。2026-12-21

各ホストに1回ずつ取りに行き、状態・CloudFront のヘッダー・403 の本文（全文）を出す。中身（会員データ）は出さない。
"""
import json
import re
import time

import requests

UA = {"User-Agent": "data-collector/1.0"}
URLS = [  # 2026-12-27：JRA の成績表の一覧も Actions から 403 になった（12-27 1:55）ので JRA だけを見る。netkeiba の一覧は前の版
    "https://www.jra.go.jp/datafile/seiseki/report/2026.html",
    "https://www.jra.go.jp/keiba/baba/",
]

try:
    ip = requests.get("https://ipinfo.io/json", timeout=10).json()
    print("接続元:", json.dumps({k: ip.get(k) for k in ("ip", "city", "region", "country", "org")}, ensure_ascii=False))
except Exception as e:  # noqa: BLE001
    print("接続元: 取れず", e)

for u in URLS:
    try:
        r = requests.get(u, headers=UA, timeout=30, allow_redirects=False)
        h = {k: v for k, v in r.headers.items() if k.lower() in ("server", "x-cache", "x-amz-cf-pop", "x-amz-cf-id", "location", "set-cookie", "via") or k.lower().startswith("x-amzn")}
        if "set-cookie" in {k.lower() for k in h}:
            h = {k: (v if k.lower() != "set-cookie" else "(あり)") for k, v in h.items()}
        print(f"{r.status_code} {u}\n   {h}")
        if r.status_code == 403:
            body = re.sub(r"<[^>]+>", " ", r.text)
            print("   本文:", re.sub(r"\s+", " ", body).strip()[:600])
    except Exception as e:  # noqa: BLE001
        print(f"ERR {u} {e}")
    time.sleep(2)
