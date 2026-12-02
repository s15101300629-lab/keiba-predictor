"""odds_snapshots（Supabase）にたまった発走前のオッズの日数・件数を数える（2026-12-02、依頼者の指示 4）.

    SUPABASE_URL=… SUPABASE_SERVICE_ROLE_KEY=… python odds_snapshot_count.py   # → data/ml/odds_snapshot_count.json

source ごと（actions-15＝発走15分前・actions-5＝5分前・actions-morning・actions-prev・app）に、行数・レース数・開催日数（日本時間）。
発走15分前と5分前の両方がそろったレースの数も出す。たまったら、確定オッズの代わりにこの値で「危ない人気馬」の判定をし直す（risky_favorites.py）。
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train import OUT  # noqa: E402


def fetch_all() -> list[dict]:
    url = os.environ["SUPABASE_URL"].strip().rstrip("/").removesuffix("/rest/v1")
    key = os.environ["SUPABASE_SERVICE_ROLE_KEY"].strip()
    head = {"apikey": key, "Authorization": f"Bearer {key}"}
    rows, start, step = [], 0, 1000
    while True:
        r = requests.get(f"{url}/rest/v1/odds_snapshots", params={"select": "race_id,fetched_at_jst,source,status", "order": "id"},
                         headers={**head, "Range": f"{start}-{start + step - 1}"}, timeout=60)
        r.raise_for_status()
        part = r.json()
        rows += part
        if len(part) < step:
            return rows
        start += step


def main() -> None:
    rows = fetch_all()
    by: dict[str, dict] = {}
    for r in rows:
        s = by.setdefault(r["source"] or "?", {"rows": 0, "races": set(), "days": set(), "yoso_rows": 0})
        s["rows"] += 1
        s["races"].add(r["race_id"])
        s["days"].add((r["fetched_at_jst"] or "")[:10])
        s["yoso_rows"] += r.get("status") == "yoso"
    both = by.get("actions-15", {}).get("races", set()) & by.get("actions-5", {}).get("races", set())
    out = {"note": "odds_snapshots にたまった件数（日本時間の日付）", "total_rows": len(rows),
           "sources": {k: {"rows": v["rows"], "races": len(v["races"]), "days": sorted(v["days"]), "yoso_rows": v["yoso_rows"]} for k, v in sorted(by.items())},
           "races_with_15_and_5": len(both)}
    (OUT / "odds_snapshot_count.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
