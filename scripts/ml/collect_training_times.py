"""netkeiba の調教ページ（中間の調教全て、会員向け）から、全馬の調教タイム・ラップ・併せ・脚色・評価を取る.

    cd scripts/ml && python collect_training_times.py 2025

- 対象：data/jra-seiseki/csv/<年>/races.csv の平地レース（障害は除く）。1ページずつ間をあける（既定 2秒）
- 会員の cookie：環境変数 NETKEIBA_COOKIE（nkauth の値、GitHub の secret）。Actions からはログインの入口が 403 なので、
  ログインはクラウドのセッションでして cookie を secret に入れた（docs/history.md「netkeiba の有料会員で調教タイムを取る」）
- 会員向けの中身なので、平文ではコミットしない。取っている途中は Supabase Storage の非公開バケット
  （SUPABASE_URL・SUPABASE_SERVICE_ROLE_KEY）に <年>.jsonl.gz で置き、1年分そろったら workflow が暗号化して
  data/training-times/<年>.jsonl.gz.enc をコミットする（.github/workflows/training-times.yml）。平文の .jsonl は .gitignore
- 続きから再開できる：始めに Supabase から今の版を取り、済んだレースは飛ばす。200 レースごとに Supabase に上げ直す
- ログインが外れたら（memberRank が SuperPremium でない）止める
"""

from __future__ import annotations

import csv
import gzip
import json
import os
import re
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[2]
URL = "https://race.netkeiba.com/race/oikiri.html?race_id={}&type=1"
WAIT_SECONDS = float(os.environ.get("TRAINING_WAIT_SECONDS", "2"))
BUCKET = "netkeiba-premium"
UPLOAD_EVERY = 200

ROW = re.compile(r'<tr class\s*=\s*"OikiriDataHead\d+ HorseList([^"]*)"[^>]*>(.*?)</tr>', re.S)  # 取消・除外の馬は「HorseList Cancel」
DAY = 'class="Training_Day"'
TD = re.compile(r"<td([^>]*)>(.*?)</td>", re.S)
LI = re.compile(r"<li([^>]*)>(.*?)</li>", re.S)


def text(html: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html)).strip()


def parse_session(row: str) -> dict:
    """1本の調教。馬の行に最初の1本が入っていることがあるので、日付の欄から後ろだけを読む."""
    tds = TD.findall(row)
    start = next(i for i, (attrs, _) in enumerate(tds) if "Training_Day" in attrs)
    tds = tds[start:]
    vals = [text(v) for _, v in tds]
    out = {"date": vals[0][:10].replace("/", "-"), "course": vals[1], "baba": vals[2], "rider": vals[3], "times": [], "laps": [], "colors": []}
    for attrs, li in LI.findall(tds[4][1]):
        t = re.sub(r"<span.*?</span>", "", li, flags=re.S).strip()
        lap = re.search(r'class="RapTime">\(?([\d.]*)\)?<', li)
        color = re.search(r"TokeiColor0(\d)", attrs)
        out["times"].append(float(t) if re.fullmatch(r"\d+(\.\d+)?", t) else None)
        out["laps"].append(float(lap.group(1)) if lap and lap.group(1) else None)
        out["colors"].append(int(color.group(1)) if color else 0)  # 1＝基準よりかなり速い（オレンジ）・2＝速い（黄色）
    awase = re.search(r'class="Comment_Cell">(.*?)</div>', tds[4][1], re.S)
    out["awase"] = (text(awase.group(1)) or None) if awase else None
    out["pos"], out["load"], out["critic"], out["rank"] = (v or None for v in vals[5:9])
    return out


def parse(html: str) -> list[dict]:
    """馬ごとの調教。短評（TrainingReview_Cell）がある馬は馬の行のあとに調教の行が続き、
    ない馬は馬の行そのものに1本目（＝いちばん新しい追い切り）が入る。"""
    horses: list[dict] = []
    for cls, row in ROW.findall(html):
        umaban = re.search(r'class="Umaban">\s*(\d+)', row)
        if umaban:
            horse = re.search(r'href="https://db\.netkeiba\.com/horse/(\w+)"[^>]*>([^<]+)</a>', row)
            review = re.search(r'class="TrainingReview_Cell">(.*?)</td>', row, re.S)
            horses.append({"umaban": int(umaban.group(1)), "horse_id": horse.group(1) if horse else None,
                           "horse": horse.group(2).strip() if horse else None,
                           "review": text(review.group(1)) if review else None, "cancel": "Cancel" in cls, "sessions": []})
        if DAY in row:
            horses[-1]["sessions"].append(parse_session(row))
    # 読み落としの見張り：ページにある調教の日付の数と、読めた本数が合わなければ止める
    n = sum(len(h["sessions"]) for h in horses)
    if n != html.count(DAY):
        raise ValueError(f"調教の行 {html.count(DAY)} に対して読めたのは {n}")
    return horses


def base() -> str:
    # secret の URL は末尾に /rest/v1 が付いていることがある（odds_snapshot.py と同じ扱い）
    return os.environ["SUPABASE_URL"].strip().rstrip("/").removesuffix("/rest/v1")


def storage(path: str) -> str:
    return f"{base()}/storage/v1/object/{BUCKET}/{path}"


def auth() -> dict:
    key = os.environ["SUPABASE_SERVICE_ROLE_KEY"].strip()
    return {"Authorization": f"Bearer {key}", "apikey": key}


def ensure_bucket() -> None:
    if "SUPABASE_URL" not in os.environ:  # 再学習（ml-train.yml）は暗号化したファイルを戻して続きだけ取るので、Supabase は使わない
        return
    r = requests.get(f"{base()}/storage/v1/bucket/{BUCKET}", headers=auth(), timeout=30)
    if r.status_code == 200:
        return
    r = requests.post(f"{base()}/storage/v1/bucket", headers=auth(), json={"id": BUCKET, "name": BUCKET, "public": False}, timeout=30)
    print(f"bucket create: HTTP {r.status_code}", file=sys.stderr, flush=True)
    r.raise_for_status()


def download(year: str, out: Path, prefix: str = "training-times-v2") -> None:
    if "SUPABASE_URL" not in os.environ:
        return
    r = requests.get(storage(f"{prefix}/{year}.jsonl.gz"), headers=auth(), timeout=120)
    if r.status_code == 200:
        out.write_bytes(gzip.decompress(r.content))
        print(f"downloaded {year}: {out.stat().st_size} bytes", file=sys.stderr, flush=True)
    else:
        print(f"no stored file for {year} (HTTP {r.status_code})", file=sys.stderr, flush=True)


def upload(year: str, out: Path, prefix: str = "training-times-v2") -> None:
    if "SUPABASE_URL" not in os.environ:
        return
    body = gzip.compress(out.read_bytes())
    for attempt in range(4):
        r = requests.post(storage(f"{prefix}/{year}.jsonl.gz"), data=body, timeout=300,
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
    races = [r["race_id"] for r in csv.DictReader(open(ROOT / f"data/jra-seiseki/csv/{year}/races.csv", encoding="utf-8"))
             if r["surface"] in ("芝", "ダート")]
    out = ROOT / f"data/training-times/{year}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    ensure_bucket()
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
    todo = [r for r in races if r not in done]
    print(f"{year}: {len(races)} races, done {len(done)}, todo {len(todo)}", file=sys.stderr, flush=True)
    headers = {"User-Agent": "data-collector/1.0", "Connection": "close", "Cookie": f"nkauth={cookie}"}
    failures = 0
    skipped: list[str] = []
    with out.open("a", encoding="utf-8") as f:
        for i, race_id in enumerate(todo, 1):
            res = None
            for attempt in range(3):
                try:
                    res = requests.get(URL.format(race_id), headers=headers, timeout=20)
                    if res.ok or res.status_code in (400, 403, 404):  # 400・403・404 はやり直さない
                        break
                    print(f"HTTP {res.status_code} {race_id}", file=sys.stderr, flush=True)
                except requests.RequestException as e:
                    print(f"error {race_id}: {e}", file=sys.stderr, flush=True)
                time.sleep(30 * (attempt + 1))
            if res is None or not res.ok:
                failures += 1
                skipped.append(race_id)
                print(f"failed {race_id}: HTTP {getattr(res, 'status_code', None)}", file=sys.stderr, flush=True)
                if failures >= 5:  # 続けて失敗するなら止める（保存しないので、再実行で続きから取れる）
                    f.close()
                    upload(year, out)
                    sys.exit("5 failures in a row")
                time.sleep(WAIT_SECONDS)
                continue
            failures = 0
            html = res.content.decode("utf-8", "ignore")
            rank = re.search(r"'memberRank':\s*'(\w+)'", html)
            if not rank or rank.group(1) != "SuperPremium":
                f.close()
                upload(year, out)
                sys.exit(f"会員として見えていない（memberRank={rank.group(1) if rank else None}）。cookie を作り直す")
            try:
                horses = parse(html)
            except (ValueError, IndexError, StopIteration) as e:
                skipped.append(race_id)
                print(f"読めない {race_id}: {e!r}", file=sys.stderr, flush=True)
                time.sleep(WAIT_SECONDS)
                continue
            f.write(json.dumps({"race_id": race_id, "horses": horses}, ensure_ascii=False) + "\n")
            f.flush()
            if i % UPLOAD_EVERY == 0:
                print(f"{i}/{len(todo)}", file=sys.stderr, flush=True)
                upload(year, out)
            time.sleep(WAIT_SECONDS)
    upload(year, out)
    if skipped:
        sys.exit(f"取れなかった・読めなかったレース {len(skipped)}：{skipped[:20]}。次の実行で続きから")


if __name__ == "__main__":
    main()
