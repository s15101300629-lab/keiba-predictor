"""地方競馬の公式サイト（www.keiba.go.jp）のページの形を調べる（2026-12-01、依頼者の指示。GitHub Actions で動かす）.

    python scripts/nar/explore.py   # → data/nar/explore/*.html

例のかしわ記念（2026-05-05 船橋11R）の出馬表と robots.txt を取り、出馬表からつながる同じレースのページ（成績・払戻など）を
1つずつ取る（最大12ページ、2秒間隔）。中身を見て、取り方を決めるためだけに使う。
"""

from __future__ import annotations

import html
import re
import time
from pathlib import Path
from urllib.parse import urljoin

import requests

OUT = Path(__file__).resolve().parents[2] / "data" / "nar" / "explore"
BASE = "https://www.keiba.go.jp"
START = BASE + "/KeibaWeb/TodayRaceInfo/RaceMarkTable?k_raceDate=2026%2f05%2f05&k_raceNo=11&k_babaCode=19"
HEAD = {"User-Agent": "data-collector/1.0"}


def get(url: str) -> requests.Response:
    r = requests.get(url, headers=HEAD, timeout=30)
    time.sleep(2)
    return r


def save(name: str, r: requests.Response) -> str:
    r.encoding = r.apparent_encoding if not r.encoding or r.encoding.lower() == "iso-8859-1" else r.encoding
    (OUT / name).write_text(f"<!-- {r.url} status={r.status_code} -->\n" + r.text, encoding="utf-8")
    return r.text


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    save("robots.txt", get(BASE + "/robots.txt"))
    t = save("RaceMarkTable.html", get(START))
    links = []
    for href in re.findall(r'href="([^"]+)"', t):
        u = urljoin(START, html.unescape(href))
        if "keiba.go.jp/KeibaWeb" in u and "k_raceDate=2026%2f05%2f05" in u.replace("/", "%2f").replace("%2f%2f", "//") or ("2026/05/05" in u and "KeibaWeb" in u):
            if u not in links and u != START:
                links.append(u)
    (OUT / "links.txt").write_text("\n".join(sorted(set(re.findall(r'href="([^"]+)"', t)))) + "\n", encoding="utf-8")
    seen = set()
    for u in links:
        path = re.sub(r"\?.*", "", u).rsplit("/", 1)[-1]
        key = path + ("_R11" if "k_raceNo=11" in u else "")
        if key in seen or len(seen) >= 12:
            continue
        seen.add(key)
        save(f"{key}.html", get(u))


if __name__ == "__main__":
    main()
