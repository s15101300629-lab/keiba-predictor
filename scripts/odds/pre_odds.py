"""AI成績の「発走前のオッズで決めた買い目」用に、その日のレースの発走前のオッズを Supabase の odds_snapshots から取る（2026-12-16、依頼者の指示）.

    python scripts/odds/pre_odds.py 2026-12-13   # → .cache/pre_odds/2026-12-13.json.gz（リポジトリには入れない。netkeiba のオッズのため）

レースは data/ml/day_check/inputs/日付.json.gz のもの。発走5分前（source = "actions-5"）を使い、ないレースは15分前（"actions-15"）。
5分前の馬連・ワイド・3連複は 2026-12-16 から取っている（odds_snapshot.py）。それより前は単勝・複勝だけ。
環境変数：SUPABASE_URL・SUPABASE_SERVICE_ROLE_KEY（GitHub の Secrets）。ないときは何もしない。
"""

from __future__ import annotations

import gzip
import json
import os
import sys
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[2]
SOURCES = ["actions-5", "actions-15"]


def main() -> None:
    date = sys.argv[1]
    url, key = os.environ.get("SUPABASE_URL", "").strip().rstrip("/").removesuffix("/rest/v1"), os.environ.get("SUPABASE_SERVICE_ROLE_KEY", "").strip()
    if not url or not key:
        print("SUPABASE_URL・SUPABASE_SERVICE_ROLE_KEY がないので取らない")
        return
    inp = ROOT / "data" / "ml" / "day_check" / "inputs" / f"{date}.json.gz"
    if not inp.exists():
        print(date, "入力がない")
        return
    rids = [r["race_id"] for r in json.loads(gzip.decompress(inp.read_bytes()))["races"]]
    auth = {"Authorization": f"Bearer {key}"} if key.startswith("eyJ") else {}
    res = requests.get(f"{url}/rest/v1/odds_snapshots", headers={"apikey": key, **auth}, timeout=60, params={
        "select": "race_id,fetched_at_jst,status,source,win,place,umaren,wide,trio",
        "race_id": f"in.({','.join(rids)})", "source": f"in.({','.join(SOURCES)})", "order": "fetched_at.desc"})
    res.raise_for_status()
    rows = res.json()
    out = {}
    for src in reversed(SOURCES):  # 5分前で上書き
        for r in reversed(rows):  # 同じものが2行あれば新しい方
            if r["source"] == src and r.get("win"):
                out[r["race_id"]] = {"source": src, "at": r["fetched_at_jst"], "win": r["win"], "place": r.get("place"),
                                     "umaren": r.get("umaren"), "wide": r.get("wide"), "trio": r.get("trio")}
    path = ROOT / ".cache" / "pre_odds" / f"{date}.json.gz"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gzip.compress(json.dumps({"date": date, "races": out}).encode()))
    n5 = sum(v["source"] == "actions-5" for v in out.values())
    print(date, len(rids), "レース中", len(out), "レース（5分前", n5, "・15分前", len(out) - n5, "）")


if __name__ == "__main__":
    main()
