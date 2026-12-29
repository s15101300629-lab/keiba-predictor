"""Low level text extraction: characters with positions, grouped into lines."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import pymupdf

from .glyphs import GlyphResolver, is_symbol_font

# The A4-landscape pages are printed as two columns ("halves").  The right half is the
# left one shifted by this many points, so table columns can be addressed with one
# set of x coordinates.
RIGHT_HALF_OFFSET = 411.0


@dataclass
class Char:
    x0: float
    y0: float
    x1: float
    y1: float
    oy: float  # baseline
    t: str
    size: float
    span: int  # global span sequence number (keeps drawing order inside a span)
    idx: int

    @property
    def cx(self) -> float:
        return (self.x0 + self.x1) / 2

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) / 2


@dataclass
class Line:
    y: float
    chars: list[Char] = field(default_factory=list)

    @property
    def x0(self) -> float:
        return self.chars[0].x0

    def text(self, space_factor: float = 0.6) -> str:
        return chars_text(self.chars, space_factor)


def order_chars(chars: list[Char]) -> list[Char]:
    """Sort by x, but keep the drawing order of characters inside one span.

    Full-width brackets have overlapping boxes ("）（"), so pure x sorting can swap them.
    """
    blocks: dict[int, list[Char]] = {}
    for c in chars:
        blocks.setdefault(c.span, []).append(c)
    ordered = sorted(blocks.values(), key=lambda b: min(c.x0 for c in b))
    return [c for b in ordered for c in sorted(b, key=lambda c: c.idx)]


def chars_text(chars: list[Char], space_factor: float = 0.6) -> str:
    out = []
    prev = None
    for c in order_chars(chars):
        if prev is not None and c.x0 - prev.x1 > space_factor * max(c.size, prev.size):
            out.append(" ")
        out.append(c.t)
        prev = c
    return "".join(out)


def group_lines(chars: list[Char], tol: float = 1.0) -> list[Line]:
    lines: list[Line] = []
    for c in sorted(chars, key=lambda c: (c.oy, c.x0)):
        if lines and abs(lines[-1].y - c.oy) <= tol:
            lines[-1].chars.append(c)
        else:
            lines.append(Line(c.oy, [c]))
    for ln in lines:
        ln.chars = order_chars(ln.chars)
    return lines


def page_chars(page: pymupdf.Page, resolver: GlyphResolver, outlines: Callable[[pymupdf.Page], list] | None = None) -> tuple[list[Char], list[Char]]:
    """Return (left_half, right_half) characters; right half x is shifted to align."""
    trace = page.get_texttrace()
    # PDFs from 2026-12-12 on (creator "DIGI/EW") draw nearly all text with the EdiF fonts.
    # Only their pages get the extra handling below, so older PDFs convert exactly as before.
    n_all = sum(len(s["chars"]) for s in trace)
    n_sym = sum(len(s["chars"]) for s in trace if is_symbol_font(s["font"]))
    new_format = n_all > 0 and n_sym > 0.5 * n_all

    codes: dict[tuple[str, float, float], int] = {}
    visible: set[tuple[str, float, float]] = set()
    # New format: text hidden by a clipping path is left out (some pages are drawn twice, once
    # outside the clip).  get_texttrace() ignores clipping, so keep the characters that the
    # clipped extraction also returns.  (Older PDFs hang punctuation outside clips: not there.)
    flags = pymupdf.TEXTFLAGS_RAWDICT | pymupdf.TEXT_CLIP if new_format else pymupdf.TEXTFLAGS_RAWDICT
    for block in page.get_text("rawdict", flags=flags)["blocks"]:
        for line in block.get("lines", []):
            for span in line["spans"]:
                for ch in span["chars"]:
                    ox, oy = ch["origin"]
                    key = (span["font"], round(ox, 1), round(oy, 1))
                    visible.add(key)
                    if is_symbol_font(span["font"]):
                        codes[key] = ord(ch["c"])

    mid = page.rect.width / 2
    left: list[Char] = []
    right: list[Char] = []
    idx = 0
    for sidx, span in enumerate(trace):
        font = span["font"]
        symbol = is_symbol_font(font)
        size = span["size"]
        span_chars: list[tuple[Char, list[Char]]] = []
        for unicode, gid, origin, bbox in span["chars"]:
            idx += 1
            key = (font, round(origin[0], 1), round(origin[1], 1))
            if new_format and key not in visible:
                continue
            x0, y0, x1, y1 = bbox
            if symbol:
                t = resolver.text(font, codes.get(key), gid, y1 - y0, keep_tall=new_format)
            else:
                t = chr(unicode) if unicode > 0 else ""
                if unicode == 0xFFFD:
                    t = resolver.text_of_gid(font, gid)
            if not t or t.isspace():
                continue
            target, dx = (left, 0.0) if (x0 + x1) / 2 < mid else (right, RIGHT_HALF_OFFSET)
            c = Char(x0 - dx, y0, x1 - dx, y1, origin[1], t, size, sidx, idx)
            target.append(c)
            span_chars.append((c, target))
        if new_format:
            _left_to_right([c for c, _t in span_chars])
    if outlines:  # digits and symbols drawn as paths (outlines.py)
        sidx = len(trace)
        for run in outlines(page):
            sidx += 1
            for o in run:
                idx += 1
                target, dx = (left, 0.0) if (o.x0 + o.x1) / 2 < mid else (right, RIGHT_HALF_OFFSET)
                target.append(Char(o.x0 - dx, o.y0, o.x1 - dx, o.y1, o.oy, o.text, o.size, sidx, idx))
    if new_format:
        left, right = _drop_overdrawn(left), _drop_overdrawn(right)
    return left, right


def _left_to_right(chars: list[Char]) -> None:
    """New format: some spans are drawn right to left in places (the sign of 馬体重の増減 comes
    after its digit, printed to its left).  Renumber such a span in x order, since lines keep
    the drawing order inside a span."""
    for a, b in zip(chars, chars[1:]):
        if b.x0 < a.x0 - 0.5 * (a.x1 - a.x0):
            idxs = sorted(c.idx for c in chars)
            for c, i in zip(sorted(chars, key=lambda c: (c.x0, c.idx)), idxs):
                c.idx = i
            return


def _drop_overdrawn(chars: list[Char]) -> list[Char]:
    """New format: keep only the last-drawn character where two are printed in the same place
    (a corrected value is printed over the old one, e.g. 斤量 "55" then "54" on top)."""
    last: dict[tuple[int, int, int], Char] = {}
    for c in chars:
        key = (round(c.x0 * 2), round(c.oy * 2), round(c.size * 2))
        if key not in last or c.idx > last[key].idx:
            last[key] = c
    if len(last) == len(chars):
        return chars
    keep = {id(c) for c in last.values()}
    return [c for c in chars if id(c) in keep]
