"""出走馬の生年月日を JRA の競走馬検索から取る（2026-12-18。生まれ月の検証。依頼者「JRA 公式から、無理なら netkeiba。対象は全馬」）.

  python scripts/ml/collect_birthdays.py [--scope all|young] [--max-minutes N]
    all: 全馬（既定） ／ young: 成績表の2歳戦（平地）に出た馬だけ
保存先: data/pedigree/all/birthdays.json（馬ID → "YYYY-MM-DD"。JRA に見つからない馬は null）。取得済みは飛ばすので続きから再開できる。

手順（1頭2回）：①馬名で検索（accessR、cname=pw02uliD10000＋馬名 Shift_JIS。「で始まる」・所属/性別/登録抹消すべて）
②検索結果の中で馬 ID（＝netkeiba の馬 ID と同じ血統登録番号）が一致するリンク（accessU）を開き、「生年月日」を読む。
リンクの CNAME は検索結果のものを使う（自分で作らない）。UA は data-collector/1.0。
同時 BIRTHDAY_THREADS 本（既定 3）、1本ごとに BIRTHDAY_WAIT_SEC 秒（既定 0.3）待つ。
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
import threading
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor

import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import clean_horse_name  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
OUT = os.path.join(ROOT, "data/pedigree/all/birthdays.json")
RACE_HORSES = os.path.join(ROOT, "data/pedigree/all/race_horses.json")
UA = "data-collector/1.0"
BASE = "https://www.jra.go.jp/JRADB/"
WAIT = float(os.environ.get("BIRTHDAY_WAIT_SEC", "0.3"))
THREADS = int(os.environ.get("BIRTHDAY_THREADS", "3"))
LINK = re.compile(r'accessU\.html\?CNAME=(pw01dud\w+/\w+)"')
BIRTH = re.compile(r"生年月日</dt>\s*<dd>\s*(\d{4})年(\d{1,2})月(\d{1,2})日")
KANA = re.compile(r"^[ァ-ヴー]{2,}$")


def targets(scope: str) -> dict[str, str]:
    """馬ID → 馬名（新しい馬から）."""
    rh = json.load(open(RACE_HORSES))
    names: dict[str, str] = {}
    for f in glob.glob(os.path.join(ROOT, "data/jra-seiseki/json/*/*.json")):
        for r in json.load(open(f))["races"]:
            m = rh.get(r.get("race_id"))
            if not m or r.get("surface") not in ("芝", "ダート"):
                continue
            for h in r["results"]:
                hid = m.get(str(h.get("umaban")))
                if hid and (scope == "all" or h.get("age") == 2):
                    names[hid] = clean_horse_name(h.get("horse")) or ""
    return dict(sorted(names.items(), reverse=True))


def get(sess: requests.Session, method: str, url: str, **kw) -> str | None:
    for attempt in range(3):
        try:
            time.sleep(WAIT)
            res = sess.request(method, url, timeout=30, **kw)
            if res.status_code == 200:
                return res.content.decode("shift_jis", "ignore")
            print(f"  ! HTTP {res.status_code} {url}", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"  ! {url}: {e}", flush=True)
        time.sleep(5 * (attempt + 1))
    return None


_local = threading.local()


def session() -> requests.Session:
    if not hasattr(_local, "s"):
        _local.s = requests.Session()
        _local.s.headers["User-Agent"] = UA
    return _local.s


def lookup(hid: str, name: str) -> str | None | bool:
    """生年月日。JRA に見つからなければ None、取れなければ False."""
    if not KANA.match(name):
        return None
    s = session()
    page = get(s, "POST", BASE + "accessR.html",
               data="cname=pw02uliD10000" + urllib.parse.quote(name.encode("shift_jis")),
               headers={"Content-Type": "application/x-www-form-urlencoded"})
    if page is None:
        return False
    cname = next((c for c in LINK.findall(page) if c[len("pw01dud00"):].split("/")[0] == hid), None)
    if not cname:
        return None
    page = get(s, "GET", BASE + "accessU.html?CNAME=" + cname)
    if page is None:
        return False
    m = BIRTH.search(page)
    return f"{int(m[1]):04d}-{int(m[2]):02d}-{int(m[3]):02d}" if m else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scope", choices=["young", "all"], default="all")
    ap.add_argument("--max-minutes", type=float, default=1e9)
    a = ap.parse_args()
    deadline = time.time() + a.max_minutes * 60
    got: dict[str, str | None] = json.load(open(OUT)) if os.path.exists(OUT) else {}
    todo = [(h, n) for h, n in targets(a.scope).items() if h not in got]
    print(f"targets left {len(todo)} (have {len(got)})", flush=True)
    lock = threading.Lock()
    state = {"fails": 0, "done": 0, "stop": False}

    def work(item: tuple[str, str]) -> None:
        if state["stop"] or time.time() > deadline:
            return
        v = lookup(*item)
        with lock:
            if v is False:
                state["fails"] += 1
                if state["fails"] >= 20:  # 続けて断られるなら止める（叩き続けない）
                    state["stop"] = True
                return
            state["fails"] = 0
            got[item[0]] = v
            state["done"] += 1
            if state["done"] % 500 == 0:
                json.dump(got, open(OUT, "w"), sort_keys=True)
                print(f"  {state['done']}/{len(todo)}", flush=True)

    with ThreadPoolExecutor(THREADS) as ex:
        list(ex.map(work, todo))
    json.dump(got, open(OUT, "w"), sort_keys=True)
    left = len([h for h, _ in todo if h not in got])
    found = sum(1 for v in got.values() if v)
    print(f"have {len(got)} (birthday {found}), left {left}", flush=True)
    if state["stop"]:
        print("too many failures; stop", flush=True)
    elif left == 0:
        print("done", flush=True)


if __name__ == "__main__":
    main()
