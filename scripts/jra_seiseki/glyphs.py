"""Decode JRA's custom "EdiF" symbol fonts embedded in the 成績表 PDFs.

JRA draws circled numbers (人気, 払戻の組番), fractions (着差 ½ ¾ ¼), marks such as
(地) / [外] / (混合) and some 外字 kanji with subsetted Type1 fonts that have no
ToUnicode map, so ordinary text extraction returns control characters for them.

Each glyph is identified by a hash of its outline (with subroutines inlined), which is
stable across PDFs, and looked up in ``glyph_map.json``.  The font program is chosen
by matching the PDF ``/Differences`` encoding against the glyph id reported by MuPDF,
because several distinct subset fonts can share the same base name on one page.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
from dataclasses import dataclass
from pathlib import Path

import pymupdf
from fontTools.cffLib import CFFFontSet
from fontTools.pens.recordingPen import RecordingPen

GLYPH_MAP_PATH = Path(__file__).with_name("glyph_map.json")

# Glyphs whose em box is at least this tall (pt) are course diagrams; they carry no text.
DIAGRAM_MIN_HEIGHT = 13.0
UNKNOWN = "〓"


def load_glyph_map() -> dict[str, str]:
    return json.loads(GLYPH_MAP_PATH.read_text(encoding="utf-8"))


@dataclass
class _SymbolFont:
    encoding: dict[int, str]
    charset: list[str]
    hashes: dict[str, str]


def _parse_differences(text: str) -> dict[int, str]:
    enc: dict[int, str] = {}
    code = 0
    for tok in re.findall(r"/[^\s/\]\[]+|\d+", text):
        if tok.startswith("/"):
            enc[code] = tok[1:]
            code += 1
        else:
            code = int(tok)
    return enc


def is_symbol_font(name: str) -> bool:
    return "EdiF" in name


class GlyphResolver:
    def __init__(self, doc: pymupdf.Document, glyph_map: dict[str, str] | None = None, match_shapes: bool = True):
        self.glyph_map = glyph_map if glyph_map is not None else load_glyph_map()
        self.fonts: dict[str, list[_SymbolFont]] = {}
        self.unknown: dict[str, int] = {}
        self.outlines: dict[str, list] = {}  # hash -> recorded outline
        self.matched: dict[str, str | None] = {}  # hash -> text read from the shape (glyph_match)
        self._matcher = None
        self._match_shapes = match_shapes
        self._doc = doc
        self._codes: dict[tuple[str, int], str] | None = None
        seen: set[int] = set()
        for page in doc:
            for xref, _ext, ftype, basefont, *_ in page.get_fonts(full=True):
                # ふつうは Type1。1ページで使う字が多いと Type0（CID フォント）で入ることがある（2026-12-26 の中山5R が初）
                if ftype not in ("Type1", "Type0") or not is_symbol_font(basefont) or xref in seen:
                    continue
                seen.add(xref)
                font = self._load(doc, xref, self.outlines)
                if font:
                    self.fonts.setdefault(basefont.split("+")[-1], []).append(font)

    @staticmethod
    def _load(doc: pymupdf.Document, xref: int, outlines: dict[str, list]) -> _SymbolFont | None:
        try:
            _name, _ext, _type, buf = doc.extract_font(xref)
            cff = CFFFontSet()
            cff.decompile(io.BytesIO(buf), None)
        except Exception:  # noqa: BLE001 - malformed / non-CFF font: just skip it
            return None
        top = cff[cff.fontNames[0]]
        charset = list(top.charset)
        encoding: dict[int, str] = {}
        if not isinstance(top.Encoding, str):
            encoding = {i: n for i, n in enumerate(top.Encoding) if n != ".notdef"}
        kind, value = doc.xref_get_key(xref, "Encoding")
        if kind == "xref":
            _k, diff = doc.xref_get_key(int(value.split()[0]), "Differences")
            encoding.update(_parse_differences(diff))
        elif kind == "dict":
            m = re.search(r"/Differences\s*\[(.*?)\]", value, re.S)
            if m:
                encoding.update(_parse_differences(m.group(1)))
        hashes = {}
        for name in charset:
            pen = RecordingPen()
            top.CharStrings[name].draw(pen)
            hashes[name] = hashlib.sha1(repr(pen.value).encode()).hexdigest()[:12]
            outlines.setdefault(hashes[name], pen.value)
        return _SymbolFont(encoding, charset, hashes)

    def glyph_hash(self, font: str, code: int | None, gid: int) -> str | None:
        candidates = self.fonts.get(font, [])
        found = {
            f.hashes[f.charset[gid]]
            for f in candidates
            if gid < len(f.charset) and code is not None and f.encoding.get(code) == f.charset[gid]
        }
        if not found:
            found = {f.hashes[f.charset[gid]] for f in candidates if gid < len(f.charset)}
        return found.pop() if len(found) == 1 else None

    def text(self, font: str, code: int | None, gid: int, height: float, keep_tall: bool = False) -> str:
        """Text for one symbol glyph ('' for decorations, UNKNOWN when unmapped).

        keep_tall: the PDFs from 2026-12-12 on print the race number with a tall EdiF glyph,
        so a labelled glyph counts there even when it is tall.
        """
        h = self.glyph_hash(font, code, gid)
        if keep_tall and h is not None and self.glyph_map.get(h):
            return self.glyph_map[h]
        if keep_tall and h is not None and height < 2 * DIAGRAM_MIN_HEIGHT and (t := self._match(h)) and t.isdigit():
            return t  # 2020-05-09 (same kind of PDF): the race number is a glyph without a label
        if height >= DIAGRAM_MIN_HEIGHT:
            return ""
        if h is not None and h in self.glyph_map:
            return self.glyph_map[h]
        if h is not None:
            t = self._match(h)
            if t is not None:
                return t
        key = h or f"ambiguous:{font}:{gid}"
        self.unknown[key] = self.unknown.get(key, 0) + 1
        return UNKNOWN

    def text_of_gid(self, font: str, gid: int) -> str:
        """Text of a CID glyph whose code has no Unicode on this page (U+FFFD), taken from the other pages.

        One page of 2020-1fukushima1 lost the Unicode of its digits; the CIDs are the same everywhere.
        """
        if self._codes is None:
            self._codes = {}
            for page in self._doc:
                for span in page.get_texttrace():
                    for code, g, _o, _b in span["chars"]:
                        if code > 0 and code != 0xFFFD:
                            self._codes[(span["font"], g)] = chr(code)
        return self._codes.get((font, gid), chr(0xFFFD))

    def _match(self, h: str) -> str | None:
        """Read an unlabelled glyph by its shape (see glyph_match)."""
        if not self._match_shapes:
            return None
        from .glyph_match import REF_PATH

        if not REF_PATH.exists():
            return None
        if h not in self.matched:
            if self._matcher is None:
                from .glyph_match import GlyphMatcher

                self._matcher = GlyphMatcher()
            self.matched[h] = self._matcher.match(self.outlines.get(h))
        return self.matched[h]
