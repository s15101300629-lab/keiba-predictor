"""開催日に、各レースの発走15分前と5分前の単勝・複勝オッズを netkeiba から取り、Supabase の odds_snapshots に保存する（2026-11-30、指示2）.

    python scripts/odds/odds_snapshot.py --from 09:00 --to 14:45   # 日本時間。この間に来る「取る時刻」だけを受け持つ（Actions の1ジョブは6時間まで）
環境変数：SUPABASE_URL・SUPABASE_SERVICE_ROLE_KEY（GitHub の Secrets）。開催のない日は何もしない。
netkeiba への負担：1レース2回（単勝・複勝は1回の取得で両方）＋開催一覧1回。1日 約50〜75回。User-Agent はブラウザのふりをしない
保存する行：source = "actions-15"・"actions-5"（何分前に取ったか）。表の形は supabase/odds_snapshots.sql（3連単などは取らない）
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from datetime import datetime, timedelta, timezone

import requests

JST = timezone(timedelta(hours=9))
UA = {"User-Agent": "data-collector/1.0"}
MINUTES = [15, 5]


def arg(name: str, default: str) -> str:
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


def races_today(day: str) -> list[tuple[str, datetime]]:
    t = requests.get(f"https://race.netkeiba.com/top/race_list_sub.html?kaisai_date={day.replace('-', '')}", headers=UA, timeout=30).text
    out = {}
    for block in re.split(r"<li[^>]*RaceList_DataItem", t)[1:]:
        rid = re.search(r"race_id=(\d{12})", block)
        hm = re.search(r'RaceList_Itemtime">\s*(\d{1,2}):(\d{2})', block)
        if rid and hm:
            out[rid[1]] = datetime.fromisoformat(f"{day}T{int(hm[1]):02d}:{hm[2]}:00").replace(tzinfo=JST)
    return sorted(out.items(), key=lambda x: x[1])


def norm(table) -> dict:
    out = {}
    for k, v in (table or {}).items():
        if not str(k).isdigit():
            continue
        arr = v if isinstance(v, list) else [v]
        try:
            mn = float(str(arr[0]).replace(",", ""))
        except (ValueError, IndexError):
            continue
        if mn <= 0:
            continue
        try:
            mx = float(str(arr[1]).replace(",", "")) if len(arr) > 1 else None
        except ValueError:
            mx = None
        out[str(int(k))] = {"min": mn, "max": mx if mx and mx > 0 else None}
    return out


def snapshot(rid: str, minutes: int) -> None:
    now = datetime.now(JST)
    res = requests.get(f"https://race.netkeiba.com/api/api_get_jra_odds.html?race_id={rid}&type=1&action=update", headers=UA, timeout=20)
    j = res.json()
    odds = (j.get("data") or {}).get("odds") or {}
    win, place = norm(odds.get("1")), norm(odds.get("2"))
    if not win:
        print(rid, minutes, "オッズなし", j.get("status"), flush=True)
        return
    row = {"race_id": rid, "fetched_at": now.isoformat(), "fetched_at_jst": now.strftime("%Y-%m-%d %H:%M:%S"),
           "official_time": (j.get("data") or {}).get("official_datetime"), "status": j.get("status"),
           "source": f"actions-{minutes}", "win": win, "place": place}
    url, key = os.environ["SUPABASE_URL"].strip().rstrip("/").removesuffix("/rest/v1"), os.environ["SUPABASE_SERVICE_ROLE_KEY"].strip()
    auth = {"Authorization": f"Bearer {key}"} if key.startswith("eyJ") else {}  # 新しい形の鍵（sb_secret_…）は JWT ではないので apikey だけ
    r = requests.post(f"{url}/rest/v1/odds_snapshots", headers={"apikey": key, **auth,
                                                                 "Content-Type": "application/json", "Prefer": "return=minimal"},
                      data=json.dumps(row), timeout=20)
    print(rid, f"{minutes}分前", row["fetched_at_jst"], len(win), "頭", "保存" if r.ok else f"失敗 {r.status_code} {r.text[:200]}", flush=True)


def main() -> None:
    now = datetime.now(JST)
    day = arg("--date", now.strftime("%Y-%m-%d"))
    lo = datetime.fromisoformat(f"{day}T{arg('--from', '00:00')}:00").replace(tzinfo=JST)
    hi = datetime.fromisoformat(f"{day}T{arg('--to', '23:59')}:00").replace(tzinfo=JST)
    races = races_today(day)
    if not races:
        print(day, "開催なし")
        return
    jobs = sorted((start - timedelta(minutes=m), rid, m, start) for rid, start in races for m in MINUTES)
    jobs = [j for j in jobs if lo <= j[0] < hi]
    print(day, len(races), "レース、受け持ち", len(jobs), "回", flush=True)
    for at, rid, m, start in jobs:
        wait = (at - datetime.now(JST)).total_seconds()
        if wait > 0:
            time.sleep(wait)
        elif datetime.now(JST) > start:  # 起動が遅れて発走を過ぎたものは取らない
            print(rid, f"{m}分前", "発走を過ぎたので取らない", flush=True)
            continue
        try:
            snapshot(rid, m)
        except Exception as e:  # noqa: BLE001
            print(rid, m, "error", e, flush=True)
        time.sleep(1)


if __name__ == "__main__":
    main()
