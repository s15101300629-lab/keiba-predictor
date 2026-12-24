"""netkeiba の結果ページ（db.sp、会員向け）から各馬の備考（出遅れなど）を取る.

    cd scripts/ml && python collect_remarks_member.py 2025

- 前の collect_remarks.py（ログインなし、data/remarks/）は備考の約25%が「**」で隠れ、見えるのは約1%だった。こちらは会員の cookie で全部見える

- 対象：data/jra-seiseki/csv/<年>/races.csv の平地レース。1ページずつ間をあける（既定 4秒）
- 会員の cookie：環境変数 NETKEIBA_COOKIE（nkauth の値）。db.sp は Actions（Microsoft の回線）から 403 になることが多いので、
  クラウドのセッションから取ることがある（docs/history.md「netkeiba の有料会員で調教タイムを取る」）
- 保存：data/remarks-member/<年>.jsonl（.gitignore）。1行1レース {"race_id", "horses": [{"umaban", "horse_id", "horse", "remark"}]}。
  会員向けの中身なので平文ではコミットしない。1年そろったら暗号化して data/remarks-member/<年>.jsonl.gz.enc をコミットする
  （鍵は TRAINING_TIMES_KEY、戻し方は training-times.yml と同じ）
- 続きから再開できる。途中は Supabase Storage（collect_training_times.py と同じ非公開バケットの remarks/）に 100 レースごとに上げる
- db.sp は Actions から 403 の時期があるので、5回続けて断られたら 20分待って試し直す。DEADLINE_MINUTES（既定 330分）を過ぎたら
  上げてから終わる（終わらなかった年は次の実行で続きから）。会員として見えていなければ止める
"""

from __future__ import annotations

import csv
import json
import os
import re
import sys
import time
from pathlib import Path

import requests

from collect_training_times import download, ensure_bucket, upload

ROOT = Path(__file__).resolve().parents[2]
URL = "https://db.sp.netkeiba.com/race/{}/"
WAIT_SECONDS = float(os.environ.get("REMARKS_WAIT_SECONDS", "4"))
DEADLINE = time.time() + 60 * float(os.environ.get("DEADLINE_MINUTES", "330"))
USE_STORAGE = bool(os.environ.get("SUPABASE_URL"))
ROW = re.compile(r"<tr[^>]*>(.*?)</tr>", re.S)
CELL = re.compile(r"<t[dh][^>]*>(.*?)</t[dh]>", re.S)


def text(html: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html)).strip()


def parse(html: str) -> list[dict] | None:
    # 備考のある表（着順の表）だけを読む。同じページのほかの表（ラップ・位置など）は列の数が同じことがあるので読まない
    start = html.find("備考")
    if start < 0:
        return None
    table = html[html.rfind("<table", 0, start):]
    table = table[: table.find("</table>")]
    head, horses = None, []
    for row in ROW.findall(table):
        raw = CELL.findall(row)
        cells = [text(c) for c in raw]
        if head is None:
            if "備考" in cells and "馬名" in cells:
                head = cells
            continue
        if len(cells) != len(head) or not re.fullmatch(r"\d+|[^\d\s]+", cells[0] or "-"):
            continue
        horse = re.search(r"/horse/(\w+)", raw[head.index("馬名")])
        horses.append({
            "finish": cells[0],
            "umaban": int(cells[2]) if cells[2].isdigit() else None,
            "horse_id": horse.group(1) if horse else None,
            "horse": cells[head.index("馬名")],
            "remark": cells[head.index("備考")] or None,
        })
    return horses if head is not None else None


def main() -> None:
    year = sys.argv[1]
    cookie = os.environ.get("NETKEIBA_COOKIE", "").strip()
    if not cookie:
        sys.exit("NETKEIBA_COOKIE がない")
    races = [r["race_id"] for r in csv.DictReader(open(ROOT / f"data/jra-seiseki/csv/{year}/races.csv", encoding="utf-8"))
             if r["surface"] in ("芝", "ダート")]
    out = ROOT / f"data/remarks-member/{year}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    if USE_STORAGE:
        ensure_bucket()
        download(year, out, "remarks")
    done, good = set(), []
    if out.exists():
        for line in out.open(encoding="utf-8"):
            try:
                done.add(json.loads(line)["race_id"])
                good.append(line if line.endswith("\n") else line + "\n")
            except (json.JSONDecodeError, KeyError):
                pass
        out.write_text("".join(good), encoding="utf-8")
    todo = [r for r in races if r not in done]
    print(f"{year}: {len(races)} races, done {len(done)}, todo {len(todo)}", file=sys.stderr, flush=True)
    headers = {"User-Agent": "data-collector/1.0", "Connection": "close", "Cookie": f"nkauth={cookie}"}
    failures = 0
    skipped = 0

    def save() -> None:
        if USE_STORAGE:
            upload(year, out, "remarks")

    with out.open("a", encoding="utf-8") as f:
        for i, race_id in enumerate(todo, 1):
            if time.time() > DEADLINE:
                f.close()
                save()
                sys.exit(f"時間切れ（{i - 1}/{len(todo)}）。次の実行で続きから")
            res = None
            for attempt in range(3):
                try:
                    res = requests.get(URL.format(race_id), headers=headers, timeout=20)
                    if res.ok or res.status_code in (400, 403, 404):
                        break
                except requests.RequestException as e:
                    print(f"error {race_id}: {e}", file=sys.stderr, flush=True)
                time.sleep(30 * (attempt + 1))
            if res is None or not res.ok:
                failures += 1
                skipped += 1
                print(f"failed {race_id}: HTTP {getattr(res, 'status_code', None)}", file=sys.stderr, flush=True)
                if failures >= 5:
                    f.flush()
                    save()
                    print("5回続けて失敗。20分待って試し直す", file=sys.stderr, flush=True)
                    time.sleep(20 * 60)
                    failures = 0
                time.sleep(WAIT_SECONDS)
                continue
            failures = 0
            html = res.content.decode("utf-8", "ignore")
            rank = re.search(r"'memberRank':\s*'(\w+)'", html)
            if not rank or rank.group(1) != "SuperPremium":
                f.close()
                save()
                sys.exit(f"会員として見えていない（memberRank={rank.group(1) if rank else None}）。cookie を作り直す")
            horses = parse(html)
            if horses is None:
                print(f"no table {race_id}", file=sys.stderr, flush=True)
            else:
                f.write(json.dumps({"race_id": race_id, "horses": horses}, ensure_ascii=False) + "\n")
                f.flush()
            if i % 100 == 0:
                print(f"{i}/{len(todo)}", file=sys.stderr, flush=True)
                save()
            time.sleep(WAIT_SECONDS)
    save()
    if skipped:
        sys.exit(f"{skipped} レース取れず。次の実行で続きから")
    print("done", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
