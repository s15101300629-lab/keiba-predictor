"""netkeiba の 403 の原因を調べる（Actions の接続元ごとに、どのホストが断るか・応答の中身）。2026-12-21

各ホストに1回ずつ取りに行き、状態・CloudFront のヘッダー・403 の本文（全文）を出す。中身（会員データ）は出さない。
"""
import json
import re
import time

import requests

UA = {"User-Agent": "data-collector/1.0"}
URLS = [
    "https://race.netkeiba.com/race/oikiri.html?race_id=202606040611",
    "https://race.netkeiba.com/race/shutuba.html?race_id=202606050811",
    "https://race.sp.netkeiba.com/?pid=race_result&race_id=202606040611",
    "https://db.netkeiba.com/race/202606040611/",
    "https://db.sp.netkeiba.com/race/202606040611/",
    "https://db.netkeiba.com/horse/2022105102/",
    "https://regist.netkeiba.com/account/?pid=login",
    "https://www.netkeiba.com/",
]

try:
    ip = requests.get("https://ipinfo.io/json", timeout=10).json()
    print("接続元:", json.dumps({k: ip.get(k) for k in ("ip", "city", "region", "country", "org")}, ensure_ascii=False))
except Exception as e:  # noqa: BLE001
    print("接続元: 取れず", e)

for u in URLS:
    try:
        r = requests.get(u, headers=UA, timeout=30, allow_redirects=False)
        h = {k: v for k, v in r.headers.items() if k.lower() in ("server", "x-cache", "x-amz-cf-pop", "x-amz-cf-id", "location", "set-cookie") or k.lower().startswith("x-amzn")}
        if "set-cookie" in {k.lower() for k in h}:
            h = {k: (v if k.lower() != "set-cookie" else "(あり)") for k, v in h.items()}
        print(f"{r.status_code} {u}\n   {h}")
        if r.status_code == 403:
            body = re.sub(r"<[^>]+>", " ", r.text)
            print("   本文:", re.sub(r"\s+", " ", body).strip()[:600])
    except Exception as e:  # noqa: BLE001
        print(f"ERR {u} {e}")
    time.sleep(2)
