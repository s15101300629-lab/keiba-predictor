"""父・母父の本人の競走成績を netkeiba から取る（2026-12-14、依頼者の指示「父・母父だけで試す」）.

    python scripts/ml/collect_parent_record.py --max-minutes 15   # 続きから。全部取れたら "done" を出す

対象：data/pedigree/all/horses.json の全馬の父（F）・母父（MF）の馬ID（約1,900頭）。
取るページ：db.netkeiba.com/horse/{id}/（獲得賞金・通算成績）と /horse/result/{id}/（重賞の勝ち数）。2秒間隔・1本ずつ。
保存：data/pedigree/parent_record.json（数字だけ。ページそのものは保存しない）

    {id: {"prize_c": 中央の獲得賞金(万円), "prize_l": 地方(万円), "starts", "wins", "top3",
          "g1w", "g2w", "g3w", "jpn1w", "jpn23w", "g1top3", "runs_listed": 戦績の表の行数, "status": "ok"|"none"|"error"}}
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HORSES = ROOT / "data" / "pedigree" / "all" / "horses.json"
OUT = ROOT / "data" / "pedigree" / "parent_record.json"
UA = "data-collector/1.0"
WAIT = 2.0


def fetch(url: str) -> str | None:
    for i in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "text/html"})
            with urllib.request.urlopen(req, timeout=30) as r:
                raw = r.read()
                ctype = r.headers.get("Content-Type", "")
            m = re.search(r"charset=([\w-]+)", ctype) or re.search(rb"charset=[\"']?([\w-]+)", raw[:2000])
            enc = (m.group(1).decode() if isinstance(m.group(1), bytes) else m.group(1)) if m else "utf-8"
            enc = "euc_jp" if enc.lower().replace("_", "-") in ("euc-jp", "eucjp") else enc
            return raw.decode(enc, errors="replace")
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            print("http", e.code, url, file=sys.stderr)
        except Exception as e:  # noqa: BLE001
            print("err", e, url, file=sys.stderr)
        time.sleep(10 * (i + 1))
    raise RuntimeError(f"取れない: {url}")


def text(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", s)).strip()


def yen_man(s: str) -> float | None:
    """'18億7,684万円' → 187684（万円）."""
    s = s.replace(",", "").replace(" ", "")
    m = re.match(r"(?:(\d+)億)?(?:(\d+)万)?円", s)
    if not m or (m.group(1) is None and m.group(2) is None):
        return None
    return int(m.group(1) or 0) * 10000 + int(m.group(2) or 0)


def parse_profile(html: str) -> dict:
    out: dict = {}
    for row in re.findall(r"<tr[^>]*>(.*?)</tr>", html, flags=re.S):
        th = re.search(r"<th[^>]*>(.*?)</th>", row, flags=re.S)
        td = re.search(r"<td[^>]*>(.*?)</td>", row, flags=re.S)
        if not th or not td:
            continue
        k, v = text(th.group(1)).replace(" ", ""), text(td.group(1))
        if k.startswith("獲得賞金") and "中央" in k:
            out["prize_c"] = yen_man(v)
        elif k.startswith("獲得賞金") and "地方" in k:
            out["prize_l"] = yen_man(v)
        elif k == "通算成績":
            m = re.search(r"(\d+)戦(\d+)勝\s*\[\s*(\d+)-(\d+)-(\d+)-(\d+)", v)
            if m:
                out["starts"], out["wins"] = int(m.group(1)), int(m.group(2))
                out["top3"] = int(m.group(3)) + int(m.group(4)) + int(m.group(5))
    return out


def result_rows(html: str) -> list[tuple[str, str]] | None:
    """戦績の表 → [(レース名, 着順)]. 表がなければ None."""
    for tbl in re.findall(r"<table[^>]*>(.*?)</table>", html, flags=re.S):
        rows = re.findall(r"<tr[^>]*>(.*?)</tr>", tbl, flags=re.S)
        if not rows:
            continue
        head = [text(c).replace(" ", "") for c in re.findall(r"<t[hd][^>]*>(.*?)</t[hd]>", rows[0], flags=re.S)]
        if "レース名" not in head or "着順" not in head:
            continue
        ir, if_ = head.index("レース名"), head.index("着順")
        out = []
        for r in rows[1:]:
            cells = [text(c) for c in re.findall(r"<td[^>]*>(.*?)</td>", r, flags=re.S)]
            if len(cells) > max(ir, if_):
                out.append((cells[ir], cells[if_]))
        return out
    return None


def graded(rows: list[tuple[str, str]]) -> dict:
    c = {"g1w": 0, "g2w": 0, "g3w": 0, "jpn1w": 0, "jpn23w": 0, "g1top3": 0}
    for name, fin in rows:
        f = int(fin) if fin.isdigit() else None
        n = name.replace("Ｇ", "G").replace("Ⅰ", "1").replace("Ⅱ", "2").replace("Ⅲ", "3")
        if re.search(r"\(G1\)|\(GI\)", n):
            c["g1top3"] += 1 if f and f <= 3 else 0
            c["g1w"] += f == 1
        elif re.search(r"\(G2\)|\(GII\)", n):
            c["g2w"] += f == 1
        elif re.search(r"\(G3\)|\(GIII\)", n):
            c["g3w"] += f == 1
        elif re.search(r"\(Jpn1\)", n):
            c["jpn1w"] += f == 1
        elif re.search(r"\(Jpn[23]\)", n):
            c["jpn23w"] += f == 1
    return {k: int(v) for k, v in c.items()}


def collect_one(hid: str) -> dict:
    prof = fetch(f"https://db.netkeiba.com/horse/{hid}/")
    time.sleep(WAIT)
    if prof is None:
        return {"status": "none"}
    rec = parse_profile(prof)
    base = f"https://db.netkeiba.com/horse/result/{hid}/"
    page = fetch(base)
    time.sleep(WAIT)
    rows = result_rows(page) if page else None
    if rows is not None and page:
        pages = sorted({int(p) for p in re.findall(r"[?&]page=(\d+)", page) if 1 < int(p) <= 20})
        for p in pages:
            more = fetch(base + f"?page={p}")
            time.sleep(WAIT)
            rows += result_rows(more) or [] if more else []
    rec.update(graded(rows or []))
    rec["runs_listed"] = len(rows) if rows is not None else None
    rec["status"] = "ok"
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-minutes", type=float, default=15)
    ap.add_argument("--ids", help="試しに取る馬ID（カンマ区切り。保存しない）")
    a = ap.parse_args()
    if a.ids:
        for hid in a.ids.split(","):
            print(hid, collect_one(hid))
        return
    horses = json.loads(HORSES.read_text(encoding="utf-8"))
    ids = sorted({(v.get(k) or [None])[0] for v in horses.values() for k in ("F", "MF")} - {None})
    done = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    todo = [i for i in ids if done.get(i, {}).get("status") not in ("ok", "none")]
    print(f"対象 {len(ids)} 取得済み {len(ids) - len(todo)} 残り {len(todo)}", flush=True)
    t0 = time.time()
    for n, hid in enumerate(todo):
        if time.time() - t0 > a.max_minutes * 60:
            break
        try:
            done[hid] = collect_one(hid)
        except RuntimeError as e:
            print(e, file=sys.stderr)
            done[hid] = {"status": "error"}
        if n % 20 == 0:
            print(n, hid, done[hid], flush=True)
    OUT.write_text(json.dumps(done, ensure_ascii=False, sort_keys=True, separators=(",", ":")), encoding="utf-8")
    left = [i for i in ids if done.get(i, {}).get("status") not in ("ok", "none")]
    print("left", len(left), flush=True)
    if not left:
        print("done", flush=True)


if __name__ == "__main__":
    main()
