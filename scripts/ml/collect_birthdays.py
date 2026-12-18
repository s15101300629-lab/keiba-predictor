"""出走馬の生年月日を netkeiba の馬のプロフィール（スマホ版 db.sp.netkeiba.com/horse/{id}/）から取る（2026-12-18。生まれ月の検証）。

  python scripts/ml/collect_birthdays.py --scope young [--max-minutes N]
    young: 成績表の2歳戦（平地）に出た馬だけ ／ all: 全馬
保存先: data/pedigree/all/birthdays.json（馬ID → "YYYY-MM-DD"。取れなかった馬は null）。取得済みは飛ばすので続きから再開できる。
UA は data-collector/1.0、1本ずつ・間隔 BIRTHDAY_WAIT_SEC 秒（既定 1.0）。
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import time

import requests

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
OUT = os.path.join(ROOT, "data/pedigree/all/birthdays.json")
RACE_HORSES = os.path.join(ROOT, "data/pedigree/all/race_horses.json")
UA = {"User-Agent": "data-collector/1.0"}
WAIT = float(os.environ.get("BIRTHDAY_WAIT_SEC", "1.0"))
PAT = re.compile(r"生年月日</th>\s*<td>\s*(\d{4})年(\d{1,2})月(\d{1,2})日")


def target_ids(scope: str) -> list[str]:
    rh = json.load(open(RACE_HORSES))
    ids: set[str] = set()
    for f in glob.glob(os.path.join(ROOT, "data/jra-seiseki/json/*/*.json")):
        for r in json.load(open(f))["races"]:
            m = rh.get(r.get("race_id"))
            if not m or r.get("surface") not in ("芝", "ダート"):
                continue
            for h in r["results"]:
                hid = m.get(str(h.get("umaban")))
                if hid and (scope == "all" or h.get("age") == 2):
                    ids.add(hid)
    return sorted(ids, reverse=True)  # 新しい馬から


def fetch(hid: str) -> str | None | bool:
    """生年月日の文字列。ページはあるが生年月日がなければ None、取れなければ False."""
    for attempt in range(3):
        try:
            time.sleep(WAIT)
            res = requests.get(f"https://db.sp.netkeiba.com/horse/{hid}/", headers=UA, timeout=20)
            if res.status_code == 404:
                return None
            if res.status_code != 200:
                raise RuntimeError(f"HTTP {res.status_code}")
            res.encoding = res.apparent_encoding if "charset" not in res.headers.get("content-type", "") else res.encoding
            m = PAT.search(res.text)
            return f"{int(m[1]):04d}-{int(m[2]):02d}-{int(m[3]):02d}" if m else None
        except Exception as e:  # noqa: BLE001
            print(f"  ! {hid}: {e}", flush=True)
            time.sleep(5 * (attempt + 1))
    return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scope", choices=["young", "all"], default="young")
    ap.add_argument("--max-minutes", type=float, default=1e9)
    a = ap.parse_args()
    deadline = time.time() + a.max_minutes * 60
    got: dict[str, str | None] = json.load(open(OUT)) if os.path.exists(OUT) else {}
    todo = [h for h in target_ids(a.scope) if h not in got]
    print(f"targets left {len(todo)} (have {len(got)})", flush=True)
    fails = 0
    for i, hid in enumerate(todo):
        if time.time() > deadline:
            break
        v = fetch(hid)
        if v is False:
            fails += 1
            if fails >= 20:  # 続けて断られるなら止める（403 のときに叩き続けない）
                print("too many failures; stop", flush=True)
                break
            continue
        fails = 0
        got[hid] = v
        if (i + 1) % 200 == 0:
            json.dump(got, open(OUT, "w"), sort_keys=True)
            print(f"  {i + 1}/{len(todo)}", flush=True)
    json.dump(got, open(OUT, "w"), sort_keys=True)
    left = len([h for h in todo if h not in got])
    print(f"have {len(got)}, left {left}", flush=True)
    if left == 0:
        print("done", flush=True)


if __name__ == "__main__":
    main()
