"""JRA の「各馬ラップタイム（PDF）」を取って、表を読み、data/jra-lap/{年}.json に保存する。

https://www.jra.go.jp/datafile/seiseki/laptime/{年}.html に、G1（J・G1 を除く）のレース翌日に PDF が載る
（2026-11-29 のジャパンカップから）。PDF は文字のない画像なので、罫線で升目を切り、1字ずつ数字の型（digits.npz）に当てて読む。
型は 2026 ジャパンカップの PDF から作った（--build-templates。元の読みは templates_source.json）。
行を1つずつ抜いて作った型で抜いた行を読む確かめで、1,170字すべて正しかった。

1ページ目の表：着順・馬番・馬名・200m ごとのラップ（トラッキングシステムの計測値）・走破タイム（公式）・
前半3F・1000m 通過・上がり4F・上がり3F（公式）・上がり2F・前半と後半の最高速度。
2ページ目（先頭とのタイム差の図）は、ラップの累計から出せるので読まない。

読んだ値は、ラップの合計＝走破タイム、最初の3つ＝前半3F、最後の3つ＝上がり3F などで確かめ、
合わない馬は checks に書く（値はそのまま残す）。

使い方：python scripts/jra_lap/collect_lap.py [年 ...]   （省略すると日本時間の今年）
        python scripts/jra_lap/collect_lap.py --parse PDF      （1つの PDF を読んで表示するだけ）
"""
from __future__ import annotations

import datetime as dt
import io
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import requests
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "jra-lap"
PDF_DIR = OUT / ".tmp" / "pdf"   # 読むときだけ置く（git には入れない。読み直すときは JRA から取り直す）
BASE = "https://www.jra.go.jp/datafile/seiseki/laptime/"
UA = {"User-Agent": "data-collector/1.0"}
VENUES = {"sapporo": "01", "hakodate": "02", "fukushima": "03", "niigata": "04", "tokyo": "05",
          "nakayama": "06", "chukyo": "07", "kyoto": "08", "hanshin": "09", "kokura": "10"}
SUMMARY = ["time", "first3f", "t1000", "last4f", "last3f", "last2f", "vmax_front", "vmax_back"]


def jst_today() -> dt.date:
    return (dt.datetime.utcnow() + dt.timedelta(hours=9)).date()


def race_id_of(name: str) -> str | None:
    """lap_2026-05tokyo08_12.pdf → 202605050812（netkeiba と同じ：年・競馬場・回・日・R）"""
    m = re.match(r"lap_(\d{4})-(\d{2})([a-z]+)(\d{2})_(\d{2})\.pdf$", name)
    if not m or m.group(3) not in VENUES:
        return None
    year, kai, venue, day, race = m.groups()
    return f"{year}{VENUES[venue]}{kai}{day}{race}"


# ---------- 画像から表を読む ----------

def page_images(pdf: Path) -> list[Image.Image]:
    """PDF の各ページの画像（JPEG がそのまま入っている）を取り出す"""
    tmp = OUT / ".tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    for f in tmp.glob("p-*"):
        f.unlink()
    subprocess.run(["pdfimages", "-j", str(pdf), str(tmp / "p")], check=True)
    files = sorted(tmp.glob("p-*"))
    images = [Image.open(f).convert("RGB") for f in files]
    for im in images:
        im.load()
    for f in files:
        f.unlink()
    return images


def runs_of(flags: np.ndarray, min_gap: int = 3) -> list[tuple[int, int]]:
    """True の続く区間 [始め, 終わり]"""
    out: list[tuple[int, int]] = []
    idx = np.flatnonzero(flags)
    if len(idx) == 0:
        return out
    start = prev = int(idx[0])
    for i in idx[1:]:
        i = int(i)
        if i - prev > min_gap:
            out.append((start, prev))
            start = i
        prev = i
    out.append((start, prev))
    return out


def grid(a: np.ndarray) -> tuple[list[tuple[int, int]], list[tuple[int, int]], int]:
    """データの行（上下の y）と列（左右の x）、見出しの上の y を返す"""
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    mx, mn = a.max(-1), a.min(-1)
    line = (mx - mn < 26) & (mx >= 140) & (mx <= 222)          # 灰色の罫線
    green = (g > r + 50) & (g > b + 15) & (g < 160)            # 見出しの緑
    h, w = line.shape
    green_rows = green.mean(1) > 0.3
    # 表の見出し（緑の帯。高さ 60px 以上。ロゴや題の下線は細いので除く）
    header = next((s, e) for s, e in runs_of(green_rows) if e - s >= 60)
    top, header_bottom = header
    ys = [(s + e) // 2 for s, e in runs_of(line.mean(1) > 0.5) if s > header_bottom - 5]
    rows: list[tuple[int, int]] = []
    for y0, y1 in zip(ys, ys[1:]):
        if 55 <= y1 - y0 <= 110 and (not rows or abs(y0 - rows[-1][1]) <= 4):
            rows.append((y0, y1))
        elif rows:
            break
    if not rows:
        raise ValueError("行が見つからない")
    band = line[rows[0][0] + 5: rows[-1][1] - 5]
    xs = [(s + e) // 2 for s, e in runs_of(band.mean(0) > 0.6)]
    cols = [(x0, x1) for x0, x1 in zip(xs, xs[1:]) if x1 - x0 > 30]
    return rows, cols, top


TEMPLATES = Path(__file__).resolve().parent / "digits.npz"
GLYPH = (20, 16)   # 型の大きさ（縦・横）


def glyphs(im: Image.Image, min_height: float = 0.6) -> list[np.ndarray]:
    """升目の中の数字を左から1字ずつ（小数点・コロンは除く）。字は縦の白い隙間で区切る"""
    dark = np.asarray(im.convert("L")) < 128
    dark[dark.mean(1) > 0.8] = False          # 横に伸びた線（見出しの区切りなど）は字ではない
    if not dark.any():
        return []
    # 一番背の高い行だけ（最高速度の下の「km/h」の頭などを除く）
    y0, y1 = max(runs_of(dark.any(1), min_gap=1), key=lambda r: r[1] - r[0])
    dark[:y0] = False
    dark[y1 + 1:] = False
    parts = []
    for x0, x1 in runs_of(dark.any(0), min_gap=1):
        sub = dark[:, x0:x1 + 1]
        ys = np.flatnonzero(sub.any(1))
        if sub.sum() < 12:
            continue
        sub = sub[ys[0]:ys[-1] + 1]
        if not sub.any(1).all():                # 上下に分かれている＝コロン
            continue
        parts.append(sub)
    if not parts:
        return []
    top = max(p.shape[0] for p in parts)
    out = []
    for p in parts:
        if p.shape[0] < min_height * top:
            continue
        # くっついた2字（太字の「00」など）は、幅が高さより広い。縦の黒の量が一番少ないところで切る
        while p.shape[1] > 0.95 * p.shape[0]:
            w = p.shape[1]
            prof = p.sum(0)
            lo, hi = int(w * 0.3), int(w * 0.7)
            cut = lo + int(prof[lo:hi].argmin())
            left = p[:, :cut]
            out.append(left[np.flatnonzero(left.any(1))[0]:np.flatnonzero(left.any(1))[-1] + 1] if left.any() else left)
            p = p[:, cut:]
            ys = np.flatnonzero(p.any(1))
            p = p[ys[0]:ys[-1] + 1]
            xs = np.flatnonzero(p.any(0))
            p = p[:, xs[0]:xs[-1] + 1]
        out.append(p)
    return out


def normalize(g: np.ndarray) -> np.ndarray:
    """字の高さに合わせた枠（横は高さの0.8倍）の真ん中に置き、20×16 に縮める（「1」の細さを残す）"""
    h, w = g.shape
    cw = max(w, int(round(h * 0.8)))
    canvas = np.zeros((h, cw), np.uint8)
    off = (cw - w) // 2
    canvas[:, off:off + w] = g * 255
    small = Image.fromarray(canvas).resize((GLYPH[1], GLYPH[0]), Image.BILINEAR)
    return np.asarray(small, dtype=np.float32) / 255


_templates: tuple[np.ndarray, np.ndarray] | None = None
_unsure: list[str] = []   # 2番目に近い数字との差が小さかった升目


def load_templates() -> tuple[np.ndarray, np.ndarray]:
    global _templates
    if _templates is None:
        z = np.load(TEMPLATES)
        _templates = (z["x"].astype(np.float32) / 255, z["y"])
    return _templates


def ocr_digits(im: Image.Image, lengths: tuple[int, ...], key: tuple = (), drop_last: bool = False) -> str | None:
    """数字の型（digits.npz。2026 ジャパンカップの PDF から作った）に一番近いものを当てる。桁数が合わなければ None。
    drop_last：見出しの「200m」の「m」を除く（数字より背が低い）"""
    gs = glyphs(im, 0.85 if drop_last else 0.6)
    if len(gs) not in lengths:
        return None
    x, y = load_templates()
    out = ""
    for g in gs:
        v = normalize(g).reshape(1, -1)
        d = ((x.reshape(len(x), -1) - v) ** 2).sum(1)
        best = int(y[int(d.argmin())])
        other = float(d[y != best].min())
        if other < 1.5 * max(float(d.min()), 1e-6):
            _unsure.append(f"{key}: {best} か {int(y[int(np.where(y != best, d, np.inf).argmin())])}")
        out += str(best)
    return out


def tenths(digits: str | None) -> float | None:
    """「1188」→ 1:18.8 → 78.8 秒、「118」→ 11.8"""
    if digits is None:
        return None
    if len(digits) == 4:
        return round(int(digits[0]) * 60 + int(digits[1:3]) + int(digits[3]) / 10, 1)
    return round(int(digits) / 10, 1)


def parse_pdf(pdf: Path, reader=ocr_digits) -> dict:
    _unsure.clear()
    page = page_images(pdf)[0]
    a = np.asarray(page).astype(int)
    rows, cols, top = grid(a)
    n_laps = len(cols) - 3 - len(SUMMARY)
    if n_laps < 4:
        raise ValueError(f"列の数がおかしい：{len(cols)}")

    def crop(i: int, y0: int, y1: int, part: float = 1.0) -> Image.Image:
        x0, x1 = cols[i]
        return page.crop((x0 + 4, y0 + 5, x1 - 3, y0 + int((y1 - y0) * part) - (2 if part < 1 else 6)))

    def has_ink(im: Image.Image) -> bool:
        return float((np.asarray(im.convert("L")) < 120).mean()) > 0.005

    # ラップの列。表は空いた列を含むことがある（ジャパンカップ 2400m は 13列目が空）。
    # 見出しの距離（200m・400m…。白い字なので反転して読む）も控える
    head_y1 = rows[0][0]
    lap_idx: list[int] = []
    dists: list[int | None] = []
    for k in range(n_laps):
        i = 3 + k
        if not any(has_ink(crop(i, y0, y1)) for y0, y1 in rows):
            continue
        x0, x1 = cols[i]
        head = page.crop((x0 + 6, head_y1 - 62, x1 - 6, head_y1 - 6)).point(lambda v: 255 - v)
        d = reader(head, (3, 4), ("head", len(lap_idx)), True)
        lap_idx.append(i)
        dists.append(int(d) if d else None)
    horses = []
    for r, (y0, y1) in enumerate(rows):
        finish = reader(crop(0, y0, y1), (1, 2), (r, "finish"))
        # 馬番は枠の色の上に書いてある（白い字のこともある）。濃い背景なら反転して読む
        num_im = crop(1, y0, y1)
        if np.asarray(num_im.convert("L")).mean() < 140:
            num_im = num_im.point(lambda v: 255 - v)
        number = reader(num_im, (1, 2), (r, "number"))
        laps = [tenths(reader(crop(i, y0, y1), (2, 3), (r, "lap", j))) for j, i in enumerate(lap_idx)]
        summ: dict[str, float | None] = {}
        for k, key in enumerate(SUMMARY):
            i = 3 + n_laps + k
            if key.startswith("vmax"):
                summ[key] = tenths(reader(crop(i, y0, y1, 0.62), (3,), (r, key)))   # 下の「km/h」は除く
            elif key in ("time", "t1000"):
                summ[key] = tenths(reader(crop(i, y0, y1), (4,), (r, key)))
            else:
                summ[key] = tenths(reader(crop(i, y0, y1), (3,), (r, key)))
        horses.append({"finish": int(finish) if finish else None,
                       "number": int(number) if number else None,
                       "laps": laps, **summ})
    checks = check(horses) + [f"読みが怪しい {u}" for u in _unsure]
    return {"lap_distances": dists, "horses": horses, "checks": checks}


def check(horses: list[dict]) -> list[str]:
    """ラップと各集計の食い違い（0.3秒より大きいもの）と、読めなかった値"""
    out = []
    for h in horses:
        tag = f"{h['finish']}着 {h['number']}番"
        laps = h["laps"]
        if any(x is None for x in laps) or any(h[k] is None for k in SUMMARY):
            out.append(f"{tag}: 読めない値あり")
            continue
        pairs = [("走破", sum(laps), h["time"]), ("前半3F", sum(laps[:3]), h["first3f"]),
                 ("1000m", sum(laps[:5]), h["t1000"]), ("上がり4F", sum(laps[-4:]), h["last4f"]),
                 ("上がり3F", sum(laps[-3:]), h["last3f"]), ("上がり2F", sum(laps[-2:]), h["last2f"])]
        for label, calc, read in pairs:
            if abs(calc - read) > 0.3:
                out.append(f"{tag}: {label} ラップの和 {calc:.1f} / 表 {read}")
        if not (40 <= h["vmax_front"] <= 80 and 40 <= h["vmax_back"] <= 80):
            out.append(f"{tag}: 最高速度が範囲外")
    numbers = [h["number"] for h in horses]
    if len(set(numbers)) != len(numbers):
        out.append("馬番が重複")
    return out


def digits_of(value, n: int) -> str:
    """確かめた値 → 表に書かれている数字の並び（2:22.7 → 2227、0:59.9 → 0599、11.8 → 118）"""
    if n == 4:
        t = int(round(value * 10))
        return f"{t // 600}{(t % 600) // 10:02d}{t % 10}"
    if isinstance(value, float):
        return str(int(round(value * 10)))
    return str(value)


def build_templates(pdf: Path, verified: Path) -> None:
    """確かめた読み（JSON。parse の出力を目で確かめて直したもの）から数字の型を作る"""
    ref = json.loads(verified.read_text())
    xs, ys = [], []
    bad = []

    def reader(im, lengths, key, drop_last=False):
        if key[0] == "head":
            want = str(ref["lap_distances"][key[1]])
        else:
            h = ref["horses"][key[0]]
            v = h["laps"][key[2]] if key[1] == "lap" else h[key[1]]
            want = digits_of(v, max(lengths) if key[1] in ("time", "t1000") else 0)
        gs = glyphs(im, 0.85 if drop_last else 0.6)
        if len(gs) != len(want):
            bad.append((key, want, len(gs)))
            return want
        for g, ch in zip(gs, want):
            xs.append((normalize(g) * 255).round().astype(np.uint8))
            ys.append(int(ch))
        return want

    parse_pdf(pdf, reader)
    if bad:
        print("字の数が合わない升目:", bad)
    x = np.stack(xs)
    y = np.array(ys, np.uint8)
    # 同じ形はまとめる
    _, idx = np.unique(np.concatenate([x.reshape(len(x), -1), y[:, None]], 1), axis=0, return_index=True)
    np.savez_compressed(TEMPLATES, x=x[np.sort(idx)], y=y[np.sort(idx)])
    print("型:", len(idx), "（字の数", len(x), "）", {d: int((y == d).sum()) for d in range(10)})


# ---------- 取得 ----------

def list_pdfs(year: int) -> list[tuple[str, str]]:
    """年のページから（PDF の相対パス、日付の見出し）"""
    res = requests.get(f"{BASE}{year}.html", headers=UA, timeout=30)
    if res.status_code == 404 or res.status_code == 403:
        return []
    res.raise_for_status()
    html = res.content.decode("cp932", "replace")
    out = []
    for m in re.finditer(r'href="((\d{4})/lap_[^"]+\.pdf)"', html):
        out.append((m.group(1), m.group(2)))
    return out


def collect(year: int) -> int:
    path = OUT / f"{year}.json"
    data = json.loads(path.read_text()) if path.exists() else {}
    added = 0
    for rel, _ in list_pdfs(year):
        name = rel.split("/")[-1]
        rid = race_id_of(name)
        if rid is None:
            print("読めないファイル名:", name)
            continue
        if rid in data:
            continue
        pdf = PDF_DIR / str(year) / name
        if not pdf.exists():
            pdf.parent.mkdir(parents=True, exist_ok=True)
            res = requests.get(BASE + rel, headers=UA, timeout=120)
            res.raise_for_status()
            pdf.write_bytes(res.content)
            time.sleep(2)
        parsed = parse_pdf(pdf)
        data[rid] = {"file": name, **parsed}
        added += 1
        print(rid, name, f"{len(parsed['horses'])}頭", "確認:", parsed["checks"] or "OK")
    if added:
        OUT.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(dict(sorted(data.items())), ensure_ascii=False, indent=1) + "\n")
    return added


def main() -> None:
    args = sys.argv[1:]
    if args[:1] == ["--build-templates"]:
        build_templates(Path(args[1]), Path(args[2]))
        return
    if args[:1] == ["--parse"]:
        print(json.dumps(parse_pdf(Path(args[1])), ensure_ascii=False, indent=1))
        return
    years = [int(x) for x in args] or [jst_today().year]
    total = sum(collect(y) for y in years)
    print("新しく読んだレース:", total)


if __name__ == "__main__":
    main()
