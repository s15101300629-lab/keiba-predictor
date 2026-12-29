"""Read text that is drawn as outlines (paths) instead of characters.

In some PDFs of 2017-2023 one page (two races) has its digits, punctuation and symbols converted to
outlines: the text layer only keeps the kanji and kana, so the race headers were not found and both
races were lost.  The outlines are those of the fonts used on the other pages of the same PDF, so each
drawn shape is compared, point by point, with the glyphs of those fonts (scaled in x and y).

Only pages without any race header in the text layer and with many filled paths are read this way
(``is_outlined``), so every other page converts exactly as before.
"""

from __future__ import annotations

import io
import re
from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np
import pymupdf
from fontTools.cffLib import CFFFontSet
from fontTools.pens.recordingPen import RecordingPen

from .glyphs import GlyphResolver, is_symbol_font

MIN_FILLS = 300  # filled paths on an outlined page (a normal page has about 40)
MAX_ERROR = 0.02  # largest distance between matching points / size of the glyph
MAX_CONTOURS = 40
MAX_SIZE = 20.0  # pt; larger "characters" are drawings


@dataclass
class _Template:
    text: str | None  # None: a glyph of the symbol fonts without a label
    points: np.ndarray  # font units, y up
    advance: float
    font: str

    def __post_init__(self):
        self.low = self.points.min(0)
        self.extent = np.ptp(self.points, axis=0)
        self.mean = (self.points.mean(0) - self.low) / np.maximum(self.extent, 1e-9)


@dataclass
class OutlineChar:
    text: str
    x0: float
    y0: float
    x1: float
    y1: float
    oy: float
    size: float


def is_outlined(page: pymupdf.Page) -> bool:
    if re.search(r"\d{5}\s*\d{1,2}\s*月", page.get_text()):
        return False
    return sum(d["type"] == "f" for d in page.get_drawings()) >= MIN_FILLS


def _glyph_contours(rec) -> list[np.ndarray]:
    out: list[list] = []
    for op, args in rec:
        if op == "moveTo":
            out.append([args[0]])
        elif op in ("lineTo", "curveTo") and out:
            out[-1].extend(args)
    return [_open(c) for c in out]


def _open(points: list) -> np.ndarray:
    a = np.array(points, dtype=float)
    if len(a) > 1 and np.abs(a[0] - a[-1]).max() < 2e-3:
        a = a[:-1]  # the closing point repeats the first one
    return a


def _path_contours(drawing: dict) -> list[np.ndarray]:
    out: list[list] = []
    last = None
    for item in drawing["items"]:
        if item[0] == "re":
            r = item[1]
            out.append([(r.x0, r.y0), (r.x1, r.y0), (r.x1, r.y1), (r.x0, r.y1)])
            last = None
            continue
        if item[0] not in ("l", "c"):
            continue
        p = item[1]
        if last is None or abs(p.x - last.x) + abs(p.y - last.y) > 1e-3:
            out.append([(p.x, p.y)])
        out[-1].extend((q.x, q.y) for q in item[2:])
        last = item[-1]
    return [_open(c) for c in out]


class OutlineReader:
    """Glyph outlines of one PDF, looked up by shape."""

    def __init__(self, doc: pymupdf.Document, resolver: GlyphResolver, refs: list[str] | None = None):
        """refs: other PDFs whose fonts are used too (a rare kanji or ⑯ may be on no other page of this one)."""
        self.unread: Counter = Counter()
        self._index: dict[tuple[int, ...], list[_Template]] = defaultdict(list)
        self._seen_glyphs: set[tuple[str, bytes]] = set()
        self._add_doc(doc, resolver)
        for path in refs or []:
            with pymupdf.open(path) as other:
                self._add_doc(other, resolver)

    def _add_doc(self, doc: pymupdf.Document, resolver: GlyphResolver) -> None:
        used: dict[str, dict[int, str]] = defaultdict(dict)
        for page in doc:
            for span in page.get_texttrace():
                for code, gid, _o, _b in span["chars"]:
                    if code > 0 and code != 0xFFFD:
                        used[span["font"]][gid] = chr(code)
        seen: set[int] = set()
        for page in doc:
            for xref, _ext, _type, basefont, *_ in page.get_fonts(full=True):
                if xref in seen:
                    continue
                seen.add(xref)
                try:
                    cff = CFFFontSet()
                    cff.decompile(io.BytesIO(doc.extract_font(xref)[3]), None)
                except Exception:  # noqa: BLE001 - not a CFF font
                    continue
                self._add_font(cff[cff.fontNames[0]], basefont.split("+")[-1].replace("-Identity-H", ""), used, resolver)

    def _add_font(self, top, name: str, used: dict[str, dict[int, str]], resolver: GlyphResolver) -> None:
        import hashlib

        charset = list(top.charset)
        cid = hasattr(top, "ROS")
        texts: dict[str, str | None] = {}
        if is_symbol_font(name):
            texts = {n: None for n in charset if n != ".notdef"}
        else:
            for font, chars in used.items():
                if not (name.startswith(font) or font.startswith(name)):
                    continue
                for gid, ch in chars.items():
                    glyph = f"cid{gid:05d}" if cid else (charset[gid] if gid < len(charset) else None)
                    if glyph in top.CharStrings:
                        texts[glyph] = ch
        for glyph, text in texts.items():
            if cid and text and (text, f"{name}/{glyph}".encode()) in self._seen_glyphs:
                continue  # the same CID of the same typeface
            self._seen_glyphs.add((text or "", f"{name}/{glyph}".encode()))
            pen = RecordingPen()
            cs = top.CharStrings[glyph]
            cs.draw(pen)
            contours = _glyph_contours(pen.value)
            if not contours:
                continue
            if is_symbol_font(name):
                text = resolver.glyph_map.get(hashlib.sha1(repr(pen.value).encode()).hexdigest()[:12])
            points = np.concatenate(contours)
            known = (text or "", points.tobytes())
            if known in self._seen_glyphs:
                continue
            self._seen_glyphs.add(known)
            key = tuple(sorted(len(c) for c in contours))
            self._index[key].append(_Template(text, points, float(getattr(cs, "width", 1000) or 1000), name))

    def _candidates(self, contours: list[np.ndarray]) -> list[tuple[float, float, float, _Template, np.ndarray]]:
        """(error, x size, y size, template, lower left corner) of the glyphs with this shape."""
        found = []
        templates = self._index.get(tuple(sorted(len(c) for c in contours)))
        if not templates:
            return found
        pts = np.concatenate(contours) * [1, -1]  # y up
        lo, extent = pts.min(0), np.ptp(pts, axis=0)
        if extent.min() <= 0:
            return found
        mean = (pts.mean(0) - lo) / extent
        for t in templates:
            tlo, text = t.low, t.extent
            if text.min() <= 0 or np.abs(t.mean - mean).max() > MAX_ERROR:
                continue
            scale = extent / text
            # Any bar of a kanji is a stretched full stop, so a plain box must keep its proportions.
            most = 1.5 if len(t.points) <= 4 else 2.5
            if not 1 / most <= scale[0] / scale[1] <= most:
                continue
            q = (t.points - tlo) * scale + lo
            dist = np.abs(q[:, None, :] - pts[None, :, :]).max(2)
            error = max(dist.min(0).max(), dist.min(1).max()) / extent.max()
            if error <= MAX_ERROR:
                found.append((float(error), scale[0] * 1000, scale[1] * 1000, t, lo - tlo * scale))
        return found

    def read(self, page: pymupdf.Page) -> list[list[OutlineChar]]:
        """Characters of every filled path of the page, one list per path."""
        out = []
        for drawing in page.get_drawings():
            if drawing["type"] != "f":
                continue
            contours = _path_contours(drawing)
            groups = []
            i = read = 0
            while i < len(contours):
                for n in range(min(MAX_CONTOURS, len(contours) - i), 0, -1):
                    cand = self._candidates(contours[i : i + n])
                    if cand:
                        groups.append(cand)
                        i += n
                        read += n
                        break
                else:
                    self.unread[f"outline:{len(contours[i])}"] += 1
                    i += 1
            if read * 2 < len(contours):
                continue  # a mark such as the framed 指定; the odd bar in it that looks like "-" is not text
            # A dot or a bar has the same shape in many sizes: take the one whose size agrees with the rest.
            sizes = Counter(round(c[2] * 2) / 2 for g in groups for c in {round(c[2] * 2): c for c in g}.values())
            usual = sizes.most_common(1)[0][0]
            line: list[tuple[float, OutlineChar]] = []
            for g in groups:
                _e, sx, sy, t, corner = min(g, key=lambda c: (abs(c[2] - usual) > 0.3, abs(c[1] / c[2] - 1) > 0.02, c[3].text is None, c[0]))
                if not t.text or sy > MAX_SIZE:  # course diagrams, frames
                    continue
                c = OutlineChar(t.text, corner[0], -corner[1] - 0.88 * sy, corner[0] + t.advance * sx / 1000, -corner[1] + 0.12 * sy, -corner[1], sy)
                line.append((corner[0] + t.low[0] * sx / 1000, c))
            # Paths are drawn from right to left.  Sort by the ink: the boxes of ")(" overlap.
            out.append([c for _x, c in sorted(line, key=lambda p: p[0])])
        return out
