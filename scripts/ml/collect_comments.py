"""netkeiba の厩舎コメント（会員向け、提供デイリースポーツ）を、新馬戦と特別レースの分だけ取る.

    cd scripts/ml && python collect_comments.py 2025

- 対象：data/jra-seiseki/csv/<年>/races.csv の平地のうち、平場（名前の付かない未勝利・勝クラス）でないレース。
  コメントが付くのは新馬戦と特別レースだけ（ページの表示。docs/history.md「厩舎コメントが使えるかの確認」）
- 会員の cookie：環境変数 NETKEIBA_COOKIE（nkauth の値、GitHub の secret）。会員として見えていなければ止める
- 会員向けの中身で本文は公開できないので、平文ではコミットしない。ログにも本文を出さない。
  取っている途中は Supabase Storage の非公開バケット、1年分そろったら workflow が暗号化してコミットする
- 保存：data/comments-member/<年>.jsonl（.gitignore）。1行1レース
  {"race_id", "horses": [{"umaban", "horse_id", "horse", "title", "comment", "speaker", "mark"}]}
  mark はページの評価の印の番号（Icon_Mark_0N の N。意味は未確認）
- 続きから再開できる。COMMENT_LIMIT を指定すると、そのレース数だけ取る（試し。Supabase は使わない）
"""

from __future__ import annotations

import csv
import gzip
import json
import os
import re
import sys
import time
from html import unescape
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[2]
URL = "https://race.netkeiba.com/race/comment.html?race_id={}"
WAIT_SECONDS = float(os.environ.get("COMMENT_WAIT_SECONDS", "4"))
LIMIT = int(os.environ.get("COMMENT_LIMIT") or 0)
USE_STORAGE = bool(os.environ.get("SUPABASE_URL")) and not LIMIT
BUCKET = "netkeiba-premium"
PREFIX = "comments"
UPLOAD_EVERY = 100

# 平場の名前。2019年の途中までは「サラブレッド系…」で、新馬は条件の欄に出る
PLAIN = re.compile(r"\d歳(以上)?(未勝利|\d勝クラス|\d+万円以下|\d+万下)")
ROW = re.compile(r"<tr[^>]*>(.*?)</tr>", re.S)


def target(r: dict) -> bool:
    if r["surface"] not in ("芝", "ダート"):
        return False
    name = r["race_name"]
    if "新馬" in name or "新馬" in (r.get("conditions") or ""):
        return True
    return not (name.startswith("サラブレッド系") or PLAIN.fullmatch(name))


def text(html: str) -> str:
    return re.sub(r"\s+", " ", unescape(re.sub(r"<[^>]+>", " ", html))).strip()


def parse(html: str) -> list[dict]:
    """コメントの欄がある行だけを読む。欄の数と読めた行の数が合わなければ失敗にする."""
    html = re.sub(r"<!--.*?-->", "", html, flags=re.S)
    horses = []
    for row in ROW.findall(html):
        if 'class="Comment_Cell"' not in row:
            continue
        umaban = re.search(r'<td[^>]*class="Waku"[^>]*>\s*(\d+)', row)
        horse = re.search(r'class="Horse_Name">\s*<a href="[^"]*/horse/(\w+)"[^>]*>([^<]+)</a>', row)
        body = re.search(r"<dd>(.*?)</dd>", row, re.S)
        title = re.search(r"<dt>(.*?)</dt>", row, re.S)
        speaker = re.search(r"<span>\s*〈(.*?)〉\s*</span>", body.group(1) if body else "")
        mark = re.search(r"Icon_Mark_(\d+)", row)
        comment = text(re.sub(r"<span>.*?</span>", "", body.group(1), flags=re.S)) if body else ""
        horses.append({
            "umaban": int(umaban.group(1)) if umaban else None,
            "horse_id": horse.group(1) if horse else None,
            "horse": text(horse.group(2)) if horse else None,
            "title": (text(title.group(1)) or None) if title else None,
            "comment": comment or None,
            "speaker": speaker.group(1) if speaker else None,
            "mark": int(mark.group(1)) if mark else None,
        })
    n = html.count('class="Comment_Cell"')
    if n != len(horses) or any(h["umaban"] is None for h in horses):
        raise ValueError(f"コメントの欄 {n} に対して読めた行 {len(horses)}（馬番なしを含む）")
    return horses


def base() -> str:
    return os.environ["SUPABASE_URL"].strip().rstrip("/").removesuffix("/rest/v1")


def storage(path: str) -> str:
    return f"{base()}/storage/v1/object/{BUCKET}/{path}"


def auth() -> dict:
    key = os.environ["SUPABASE_SERVICE_ROLE_KEY"].strip()
    return {"Authorization": f"Bearer {key}", "apikey": key}


def download(year: str, out: Path) -> None:
    r = requests.get(storage(f"{PREFIX}/{year}.jsonl.gz"), headers=auth(), timeout=120)
    if r.status_code == 200:
        out.write_bytes(gzip.decompress(r.content))
        print(f"downloaded {year}: {out.stat().st_size} bytes", file=sys.stderr, flush=True)
    else:
        print(f"no stored file for {year} (HTTP {r.status_code})", file=sys.stderr, flush=True)


def upload(year: str, out: Path) -> None:
    if not USE_STORAGE:
        return
    body = gzip.compress(out.read_bytes())
    for attempt in range(4):
        r = requests.post(storage(f"{PREFIX}/{year}.jsonl.gz"), data=body, timeout=300,
                          headers={**auth(), "Content-Type": "application/gzip", "x-upsert": "true"})
        if r.ok:
            print(f"uploaded {year}: {len(body)} bytes", file=sys.stderr, flush=True)
            return
        print(f"upload HTTP {r.status_code}", file=sys.stderr, flush=True)
        time.sleep(20 * (attempt + 1))
    sys.exit("upload failed")


def main() -> None:
    year = sys.argv[1]
    cookie = os.environ.get("NETKEIBA_COOKIE", "").strip()
    if not cookie:
        sys.exit("NETKEIBA_COOKIE がない")
    rows = [r for r in csv.DictReader(open(ROOT / f"data/jra-seiseki/csv/{year}/races.csv", encoding="utf-8")) if target(r)]
    runners = {r["race_id"]: int(r["runners"] or 0) for r in rows}
    out = ROOT / f"data/comments-member/{year}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    if USE_STORAGE:
        download(year, out)
    done, good = set(), []
    if out.exists():
        for line in out.open(encoding="utf-8"):
            try:
                done.add(json.loads(line)["race_id"])
                good.append(line if line.endswith("\n") else line + "\n")
            except (json.JSONDecodeError, KeyError):
                pass
        out.write_text("".join(good), encoding="utf-8")
    todo = [r for r in runners if r not in done]
    if LIMIT:
        todo = todo[:: max(1, len(todo) // LIMIT)][:LIMIT]
    print(f"{year}: {len(runners)} races, done {len(done)}, todo {len(todo)}", file=sys.stderr, flush=True)
    headers = {"User-Agent": "data-collector/1.0", "Connection": "close", "Cookie": f"nkauth={cookie}"}
    failures = empty = short = 0
    skipped: list[str] = []
    with out.open("a", encoding="utf-8") as f:
        for i, race_id in enumerate(todo, 1):
            res = None
            for attempt in range(3):
                try:
                    res = requests.get(URL.format(race_id), headers=headers, timeout=20)
                    if res.ok or res.status_code in (400, 403, 404):  # 400・403・404 はやり直さない
                        break
                except requests.RequestException as e:
                    print(f"error {race_id}: {e}", file=sys.stderr, flush=True)
                time.sleep(30 * (attempt + 1))
            if res is None or not res.ok:
                failures += 1
                skipped.append(race_id)
                print(f"failed {race_id}: HTTP {getattr(res, 'status_code', None)}", file=sys.stderr, flush=True)
                if failures >= 5:  # 続けて失敗するなら止める（再実行で続きから取れる）
                    f.flush()
                    upload(year, out)
                    sys.exit("5 failures in a row")
                time.sleep(WAIT_SECONDS)
                continue
            failures = 0
            html = res.content.decode("utf-8", "ignore")
            rank = re.search(r"'memberRank':\s*'(\w+)'", html)
            if not rank or rank.group(1) != "SuperPremium":
                f.flush()
                upload(year, out)
                sys.exit(f"会員として見えていない（memberRank={rank.group(1) if rank else None}）。cookie を作り直す")
            try:
                horses = parse(html)
            except ValueError as e:
                skipped.append(race_id)
                print(f"読めない {race_id}: {e}", file=sys.stderr, flush=True)
                time.sleep(WAIT_SECONDS)
                continue
            empty += not horses
            short += bool(horses) and len(horses) < runners[race_id]
            if LIMIT:  # 試し：本文は出さず、数だけ
                print(f"{race_id}: 出走 {runners[race_id]} 行 {len(horses)} 本文 {sum(bool(h['comment']) for h in horses)} "
                      f"印 {sum(h['mark'] is not None for h in horses)}", file=sys.stderr, flush=True)
            f.write(json.dumps({"race_id": race_id, "horses": horses}, ensure_ascii=False) + "\n")
            f.flush()
            if i % UPLOAD_EVERY == 0:
                print(f"{i}/{len(todo)}", file=sys.stderr, flush=True)
                upload(year, out)
            time.sleep(WAIT_SECONDS)
    upload(year, out)
    print(f"{year}: 表なし {empty}・出走より行が少ない {short}・取れず {len(skipped)}", file=sys.stderr, flush=True)
    if skipped:
        sys.exit(f"取れなかった・読めなかったレース {len(skipped)}：{skipped[:20]}。次の実行で続きから")


if __name__ == "__main__":
    main()
