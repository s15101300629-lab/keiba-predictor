"""Actions から secret の cookie（NETKEIBA_COOKIE＝nkauth）で netkeiba の会員の中身が出るかを確かめる。2026-12-21（2027-01-01 に有料会員でなくなったので、もう一度確かめた。コメントのページも足した）

Actions からはログインの入口（regist・regist.sp）が 403 なので、ログインはクラウドのセッションでして cookie を secret に入れた。
リポジトリは public で Actions のログも見えるので、中身は出さず、数と有無だけを出す。
"""
import os
import re
import sys
import time

import requests

PAGES = [
    "https://race.netkeiba.com/race/oikiri.html?race_id=202606050811&type=1",
    "https://race.netkeiba.com/race/oikiri.html?race_id=201705010101&type=1",
    "https://race.netkeiba.com/race/comment.html?race_id=202606050811",
]


def main():
    ck = os.environ.get("NETKEIBA_COOKIE", "").strip()
    if not re.fullmatch(r"[0-9a-zA-Z]{20,}", ck):
        sys.exit(f"NETKEIBA_COOKIE の形が違う（長さ {len(ck)}）")
    for label, cookie in (("ログインなし", None), ("cookie あり", f"nkauth={ck}")):
        for u in PAGES:
            h = {"User-Agent": "data-collector/1.0"}
            if cookie:
                h["Cookie"] = cookie
            r = requests.get(u, headers=h, timeout=30)
            t = r.content.decode("utf-8", "ignore")
            m = re.search(r"'memberRank':\s*'(\w+)'", t)
            print(f"{label}: HTTP {r.status_code} 会員={m.group(1) if m else None} 馬={t.count('class="Umaban"')} 調教の本数={t.count('class="Training_Day"')} コメント欄={t.count('class="Comment_Cell"')} 続きは={t.count('続きは')} {u[-30:]}")
            time.sleep(3)


if __name__ == "__main__":
    main()
