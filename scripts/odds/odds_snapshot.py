"""開催日に、各レースの発走15分前と5分前の単勝・複勝オッズを netkeiba から取り、Supabase の odds_snapshots に保存する（2026-11-30、指示2）.

    python scripts/odds/odds_snapshot.py --from 09:00 --to 14:45   # 日本時間。この間に来る「取る時刻」だけを受け持つ（Actions の1ジョブは6時間まで）
    python scripts/odds/odds_snapshot.py --from 00:00 --to 14:30 --morning 09:30   # ＋当日 9:30 に全レースの単勝・複勝（source = "actions-morning"）
    python scripts/odds/odds_snapshot.py --prev 20:00   # 前日 20:00 に、翌日のレースのうち前日発売があるものの単勝・複勝・馬連・ワイド（source = "actions-prev"）
環境変数：SUPABASE_URL・SUPABASE_SERVICE_ROLE_KEY（GitHub の Secrets）。開催のない日は何もしない。
netkeiba への負担：1レース2回（5分前は＋馬連・ワイド・3連複の3回。2026-12-16 から）（単勝・複勝は1回の取得で両方）＋開催一覧1回。1日 約50〜75回。User-Agent はブラウザのふりをしない
保存する行：source = "actions-15"・"actions-5"（何分前に取ったか）。表の形は supabase/odds_snapshots.sql（3連単などは取らない）
2026-12-01 追加：actions-prev・actions-morning。発売前の予想オッズ（status = "yoso"）は保存しない。
前日発売があるかは、出馬一覧に目印がないので、オッズの API（type=1）の status で見る（"yoso" ＝まだ発売していない。発売中は "middle"）。
前日の分は翌日の全レースの単勝を1回ずつ見て、発売中のレースだけ馬連（type=4）・ワイド（type=5）も取る
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone

import requests

JST = timezone(timedelta(hours=9))
UA = {"User-Agent": "data-collector/1.0"}
MINUTES = [15, 5]


def arg(name: str, default: str) -> str:
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


class FetchError(Exception):
    """開催一覧が取れない（HTTP の状態が 200 でない、つながらない）。403 などのページを「開催なし」と取り違えないため（2026-12-19）"""

    def __init__(self, msg: str, status: int | None = None):
        super().__init__(msg)
        self.status = status


def races_today(day: str) -> list[tuple[str, datetime]]:
    try:
        res = requests.get(f"https://race.netkeiba.com/top/race_list_sub.html?kaisai_date={day.replace('-', '')}", headers=UA, timeout=30)
    except requests.RequestException as e:
        raise FetchError(f"つながらない {e}") from e
    if res.status_code != 200:
        raise FetchError(f"HTTP {res.status_code}", res.status_code)
    t = res.text
    out = {}
    for block in re.split(r"<li[^>]*RaceList_DataItem", t)[1:]:
        rid = re.search(r"race_id=(\d{12})", block)
        hm = re.search(r'RaceList_Itemtime">\s*(\d{1,2}):(\d{2})', block)
        if rid and hm:
            out[rid[1]] = datetime.fromisoformat(f"{day}T{int(hm[1]):02d}:{hm[2]}:00").replace(tzinfo=JST)
    return sorted(out.items(), key=lambda x: x[1])


def norm_key(k: str) -> str | None:
    """アプリの normKey と同じ：1〜2けたは1頭の馬番、"0102" → "1-2"."""
    k = str(k)
    if not k.isdigit():
        return None
    if len(k) <= 2:
        return str(int(k))
    if len(k) % 2:
        return None
    return "-".join(str(int(k[i:i + 2])) for i in range(0, len(k), 2))


def norm(table) -> dict:
    out = {}
    for k, v in (table or {}).items():
        key = norm_key(k)
        if key is None:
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
        out[key] = {"min": mn, "max": mx if mx and mx > 0 else None}
    return out


def get_odds(rid: str, typ: int) -> dict:
    res = requests.get(f"https://race.netkeiba.com/api/api_get_jra_odds.html?race_id={rid}&type={typ}&action=update", headers=UA, timeout=20)
    return res.json()


def supabase() -> tuple[str, dict]:
    url, key = os.environ["SUPABASE_URL"].strip().rstrip("/").removesuffix("/rest/v1"), os.environ["SUPABASE_SERVICE_ROLE_KEY"].strip()
    auth = {"Authorization": f"Bearer {key}"} if key.startswith("eyJ") else {}  # 新しい形の鍵（sb_secret_…）は JWT ではないので apikey だけ
    return url, {"apikey": key, **auth}


def saved_already(rid: str, source: str) -> bool:
    """同じレース・同じ source の行がもうあるか（同じ時刻を受け持つジョブが2つあるので、先に取った方だけ残す。2026-12-16）"""
    url, h = supabase()
    try:
        r = requests.get(f"{url}/rest/v1/odds_snapshots", headers=h, timeout=20,
                         params={"select": "id", "race_id": f"eq.{rid}", "source": f"eq.{source}", "limit": "1"})
        return r.ok and len(r.json()) > 0
    except requests.RequestException:
        return False


def snapshot(rid: str, minutes, extra_types: tuple[int, ...] = ()) -> bool:
    """単勝・複勝を取り、発売中なら保存する。extra_types（4=馬連・5=ワイド・7=3連複）も、発売中のときだけ1秒ずつあけて取る。保存したら True"""
    source = minutes if isinstance(minutes, str) else f"actions-{minutes}"
    if source != "actions-prev" and saved_already(rid, source):
        print(rid, source, "取得済み", flush=True)
        return False
    now = datetime.now(JST)
    j = get_odds(rid, 1)
    odds = (j.get("data") or {}).get("odds") or {}
    win, place = norm(odds.get("1")), norm(odds.get("2"))
    label = minutes if isinstance(minutes, str) else f"{minutes}分前"
    if not win or j.get("status") == "yoso":  # 発売前の予想オッズは保存しない
        print(rid, label, "保存しない", j.get("status"), len(win), "頭", flush=True)
        return False
    row = {"race_id": rid, "fetched_at": now.isoformat(), "fetched_at_jst": now.strftime("%Y-%m-%d %H:%M:%S"),
           "official_time": (j.get("data") or {}).get("official_datetime"), "status": j.get("status"),
           "source": source, "win": win, "place": place}
    for typ in extra_types:
        time.sleep(1)
        try:
            row[{4: "umaren", 5: "wide", 7: "trio"}[typ]] = norm(((get_odds(rid, typ).get("data") or {}).get("odds") or {}).get(str(typ)))
        except Exception as e:  # noqa: BLE001
            print(rid, label, "type", typ, "error", e, flush=True)
    url, h = supabase()
    r = requests.post(f"{url}/rest/v1/odds_snapshots", headers={**h, "Content-Type": "application/json", "Prefer": "return=minimal"},
                      data=json.dumps(row), timeout=20)
    print(rid, label, row["fetched_at_jst"], row["status"], len(win), "頭", "保存" if r.ok else f"失敗 {r.status_code} {r.text[:200]}", flush=True)
    return r.ok


def wait_until(at: datetime) -> None:
    wait = (at - datetime.now(JST)).total_seconds()
    if wait > 0:
        time.sleep(wait)


def prev_day() -> None:
    """前日 20:00：翌日のレースのうち前日発売があるもの（単勝の status が "yoso" でない）の単勝・複勝・馬連・ワイド"""
    now = datetime.now(JST)
    if now.hour < 12 and "--date" not in sys.argv:  # 起動が日付をまたいで遅れたとき：その日のレースはもう発売中なので「前日」の分にならない（2026-12-19）
        print("起動が遅れて日付が変わったので取らない", now.strftime("%Y-%m-%d %H:%M"), flush=True)
        return
    hm = arg("--prev", "20:00")
    at = datetime.fromisoformat(f"{now.strftime('%Y-%m-%d')}T{hm}:00").replace(tzinfo=JST)
    if (at - now).total_seconds() > 330 * 60:  # 待つ時間が1ジョブの上限（350分）を超える：起動が遅れすぎ（2026-12-19）
        print("20:00 まで待つと時間切れになるので取らない", now.strftime("%Y-%m-%d %H:%M"), flush=True)
        return
    day = arg("--date", (now + timedelta(days=1)).strftime("%Y-%m-%d"))  # 取る対象の日（翌日）
    wait_until(at)
    try:
        races = races_today(day)
    except FetchError as e:
        print(day, "開催一覧が取れない", e, flush=True)
        return
    if not races:
        print(day, "開催なし")
        return
    print(day, len(races), "レース（前日発売の確認）", flush=True)
    saved = 0
    for rid, _start in races:
        time.sleep(1)
        try:
            saved += snapshot(rid, "actions-prev", (4, 5))
        except Exception as e:  # noqa: BLE001
            print(rid, "prev", "error", e, flush=True)
    print(day, "前日発売で保存", saved, "レース", flush=True)


def start_next_run(day: str, lag: int) -> bool:
    """同じ workflow の次の実行を workflow_dispatch で起動する（時刻指定の起動は数時間遅れるが、これは遅れない）。2026-12-19.
    次の実行は lag を10秒ふやす：引き継ぎの間（約30分）は前の実行と両方が動くので、前の実行が先に保存し、次の実行は「取得済み」で飛ばす"""
    repo, ref = os.environ.get("GITHUB_REPOSITORY"), os.environ.get("GITHUB_REF_NAME")
    if not repo or not ref or not os.environ.get("GH_TOKEN"):
        print("次の実行を起動できない（GITHUB_REPOSITORY・GITHUB_REF_NAME・GH_TOKEN がない）", flush=True)
        return False
    nxt = min(lag + 10, 230)  # 引き継ぐたびに10秒ふやす（上限 230秒。5分前の分が発走の1分前より遅くならないように）
    cmd = ["gh", "workflow", "run", "odds-snapshot.yml", "--repo", repo, "--ref", ref, "-f", "part=day", "-f", f"date={day}", "-f", f"lag={nxt}"]
    for i in range(4):
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            if r.returncode == 0:
                print("次の実行を起動した", day, "lag", nxt, flush=True)
                return True
            print("次の実行の起動に失敗", r.returncode, r.stderr.strip()[:300], flush=True)
        except Exception as e:  # noqa: BLE001
            print("次の実行の起動に失敗", e, flush=True)
        if i < 3:
            time.sleep(15 * (i + 1))
    return False


def main() -> None:
    t0 = datetime.now(JST)
    # 1回の実行の受け持ち：起動から soft 分たったら次の実行を起動し、hard 分まで取り続けて終わる（Actions の1ジョブは 350分まで）。
    # 次の実行は起動に1〜3分かかるので、その間も前の実行が取る（取りこぼす隙間をつくらない）
    soft = t0 + timedelta(minutes=int(arg("--soft-minutes", "300")))
    hard = t0 + timedelta(minutes=int(arg("--hard-minutes", "330")))
    day = arg("--date", "") or t0.strftime("%Y-%m-%d")
    lag_s = int(arg("--lag", "0"))
    lag = timedelta(seconds=lag_s)  # 予備の実行は少し遅らせて、先の実行が保存したかを見てから取る
    chain = "--chain" in sys.argv
    day_end = datetime.fromisoformat(f"{day}T17:00:00").replace(tzinfo=JST)  # 最終レースは 16:30 ごろ
    handed = False

    def hand_over(reason: str) -> None:
        nonlocal handed
        if handed or not chain:
            return
        if datetime.now(JST).strftime("%Y-%m-%d") > day or datetime.now(JST) >= day_end:
            print("その日の受け持ちは終わりなので、次の実行は起動しない", flush=True)
            handed = True
            return
        print("次の実行を起動する：", reason, flush=True)
        start_next_run(day, lag_s)
        handed = True  # 起動を試すのは1回の実行で1度だけ（失敗してもくり返さない。予備の起動がある）

    # 開催一覧：取れなければ、時間をあけて取り直す（403 は 15分、そのほかは 5分あける。netkeiba に負担をかけないように）
    races = None
    while races is None:
        try:
            races = races_today(day)
        except FetchError as e:
            wait = 900 if e.status == 403 else 300
            print(day, "開催一覧が取れない", e, f"{wait // 60}分後に取り直す", flush=True)
            if datetime.now(JST) + timedelta(seconds=wait) > soft:
                hand_over("開催一覧が取れないまま受け持ちの終わりが近い")
            if datetime.now(JST) + timedelta(seconds=wait) > hard or datetime.now(JST) >= day_end:
                print(day, "開催一覧が取れないまま終わる", flush=True)
                return
            time.sleep(wait)
    if not races:
        print(day, "開催なし（開催一覧のページは取れたが、レースが0件）")
        return
    jobs = [(start - timedelta(minutes=m), rid, m, start) for rid, start in races for m in MINUTES]
    if "--morning" in sys.argv:  # 当日朝（9:30）：その日の全レースの単勝・複勝
        at = datetime.fromisoformat(f"{day}T{arg('--morning', '09:30')}:00").replace(tzinfo=JST)
        jobs += [(at, rid, "actions-morning", start) for rid, start in races]
    jobs = sorted(jobs, key=lambda j: (j[0], j[3], j[1]))
    jobs = [j for j in jobs if lo_hi(day, j[0])]
    print(day, len(races), "レース、受け持ち", len(jobs), "回", "次の実行の起動", soft.strftime("%H:%M"), "終わり", hard.strftime("%H:%M"), "lag", lag_s, flush=True)
    # 予備の実行どうしで2重に取らないよう、最初に1度だけ lag 秒待つ（同時に起動したときも、先の実行が先に保存する）。
    # そのあとは「取る時刻＋lag」まで待つ。取る時刻を過ぎた分（遅れて起動したとき）は待たずに取る
    time.sleep(lag_s)
    for k, (at, rid, m, start) in enumerate(jobs):
        if datetime.now(JST) > start:  # 起動が遅れて発走を過ぎたものは取らない
            print(rid, m, "発走を過ぎたので取らない", flush=True)
            continue
        if at + lag > soft and not handed:
            # 引き継ぎは「起動から soft 分たった時」にする（早く起動した実行が、すぐ次の実行を起動しないように）
            wait_until(min(at + lag, soft))
            if datetime.now(JST) >= soft and any(a + lag > hard for a, _r, _m, _st in jobs[k:]):
                hand_over(f"残り {len(jobs) - k} 回のうち、この実行の終わり（{hard.strftime('%H:%M')}）より後の分がある")
        if at + lag > hard:  # この実行の受け持ちの終わり：残りは次の実行で
            print(rid, m, "以降は次の実行で（残り", len(jobs) - k, "回）", flush=True)
            return
        wait_until(at + lag)
        if datetime.now(JST) > start:
            print(rid, m, "発走を過ぎたので取らない", flush=True)
            continue
        try:
            # 5分前は馬連・ワイド・3連複も（AI成績の「5分前のオッズで決めた買い目」で、馬連・3連複を実際のオッズと合わせる部分に使う。2026-12-16）
            snapshot(rid, m, (4, 5, 7) if m == 5 else ())
        except Exception as e:  # noqa: BLE001
            print(rid, m, "error", e, flush=True)
        time.sleep(1)


def lo_hi(day: str, at: datetime) -> bool:
    lo = datetime.fromisoformat(f"{day}T{arg('--from', '00:00')}:00").replace(tzinfo=JST)
    hi = datetime.fromisoformat(f"{day}T{arg('--to', '23:59')}:00").replace(tzinfo=JST)
    return lo <= at < hi


if __name__ == "__main__":
    prev_day() if "--prev" in sys.argv else main()
