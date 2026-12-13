"""Read glyphs by their shape (for the PDFs JRA makes from 2026-12-12 on).

From the 2026-12-12 PDFs (creator "DIGI/EW") almost all text is drawn with the "EdiF" Type1
fonts that have no Unicode map.  Their outlines are the same typefaces as the CID fonts of the
older PDFs (FutoGo / FutoMin / Ryumin ...), redrawn, so the outline hash does not match but the
rendered shape does.

``glyph_ref.npz`` holds the rendered shapes of characters whose Unicode is known (the CID fonts,
named Type1 glyphs and labelled EdiF glyphs of the older PDFs).  A glyph missing from
``glyph_map.json`` is matched against it:

1. the glyph drawn in its em box (keeps size and position: ア/ァ, ー/一 differ) — cosine
   similarity >= 0.97 and >= 0.03 above the best *other* character;
2. otherwise the glyph stretched to fill the box (condensed text, digits placed differently)
   — >= 0.97 and >= 0.05 above the best other character.

Anything else stays unknown (〓) and shows up in ``unknown_glyphs`` of the manifest; label it with
``python -m jra_seiseki.glyph_tool sheet/add``.

    python -m jra_seiseki.glyph_match build out.npz old1.pdf old2.pdf ...   # rebuild the reference
"""

from __future__ import annotations

import hashlib
import io
import sys
from pathlib import Path

import numpy as np

REF_PATH = Path(__file__).with_name("glyph_ref.npz")
SIZE = 40
EM_MIN, EM_MARGIN = 0.97, 0.03
STRETCH_MIN, STRETCH_MARGIN = 0.97, 0.05
_FULLWIDTH_DIGITS = str.maketrans("０１２３４５６７８９", "0123456789")


def _bbox(rec) -> tuple[float, float, float, float] | None:
    pts = [p for _op, args in rec for p in args]
    if not pts:
        return None
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return min(xs), min(ys), max(xs), max(ys)


def _render(rec, matrix) -> np.ndarray:
    from fontTools.pens.freetypePen import FreeTypePen
    from fontTools.pens.recordingPen import replayRecording
    from fontTools.pens.transformPen import TransformPen

    pen = FreeTypePen(None)
    replayRecording(rec, TransformPen(pen, matrix))
    return np.asarray(pen.array(width=SIZE, height=SIZE, contain=False), dtype=np.float32)


def render_em(rec) -> np.ndarray:
    """Glyph in its 1000-unit em box (baseline 12% above the bottom)."""
    s = SIZE / 1000
    return _render(rec, (s, 0, 0, s, 0, 0.12 * SIZE))


def render_stretch(rec) -> np.ndarray:
    """Glyph stretched to fill the box (aspect ratio dropped)."""
    x0, y0, x1, y1 = _bbox(rec) or (0, 0, 1, 1)
    kx = (SIZE - 2) / max(x1 - x0, 1)
    ky = (SIZE - 2) / max(y1 - y0, 1)
    return _render(rec, (kx, 0, 0, ky, -x0 * kx + 1, -y0 * ky + 1))


def _unit(a: np.ndarray) -> np.ndarray:
    a = a.reshape(len(a), -1).astype(np.float32) if a.ndim == 3 else a.ravel().astype(np.float32)
    n = np.linalg.norm(a, axis=-1, keepdims=a.ndim == 2)
    return a / (n + 1e-6)


class GlyphMatcher:
    def __init__(self, path: Path = REF_PATH):
        z = np.load(path)
        # Full-width digits count as ASCII (what the older PDFs gave as text), also when
        # comparing with the runner-up.
        self.chars = [str(c).translate(_FULLWIDTH_DIGITS) for c in z["chars"]]
        self.em = _unit(z["em"])
        self.stretch = _unit(z["stretch"])

    def _best(self, ref: np.ndarray, img: np.ndarray) -> tuple[str, float, float]:
        s = ref @ _unit(img)
        order = np.argsort(-s)
        c1 = self.chars[order[0]]
        other = next((float(s[i]) for i in order[1:] if self.chars[i] != c1), 0.0)
        return c1, float(s[order[0]]), other

    def match(self, rec) -> str | None:
        if not rec:
            return None
        c, s1, s2 = self._best(self.em, render_em(rec))
        if s1 >= EM_MIN and s1 - s2 >= EM_MARGIN:
            return c
        c, s1, s2 = self._best(self.stretch, render_stretch(rec))
        if s1 >= STRETCH_MIN and s1 - s2 >= STRETCH_MARGIN:
            return c
        return None


# --- building the reference from older PDFs ------------------------------------------------


def _cid_unicode(cid2code: Path | None) -> dict[int, str]:
    """Adobe-Japan1 CID -> Unicode (UniJIS-UTF32 column of Adobe's cid2code.txt)."""
    out: dict[int, str] = {}
    if not cid2code:
        return out
    import unicodedata

    for line in cid2code.read_text(encoding="utf-8").splitlines():
        if line.startswith("#") or line.startswith("CID"):
            continue
        f = line.split("\t")
        if len(f) > 21 and f[21] != "*":
            ch = chr(int(f[21].split(",")[0].rstrip("v"), 16))
            if 0x2F00 <= ord(ch) <= 0x2FDF:  # Kangxi radicals -> ideographs
                ch = unicodedata.normalize("NFKC", ch)
            out[int(f[0])] = ch
    return out


def build(out: Path, pdfs: list[str], cid2code: Path | None = None) -> None:
    """Collect (character, outline) pairs from older PDFs and save their renderings.

    The Unicode of a CID glyph is what MuPDF extracts for it in those PDFs (so the text matches
    what the parser saw before); CIDs never extracted fall back to Adobe's cid2code table.
    """
    from collections import Counter, defaultdict

    import pymupdf
    from fontTools import agl
    from fontTools.cffLib import CFFFontSet
    from fontTools.pens.recordingPen import RecordingPen

    from .glyphs import load_glyph_map

    glyph_map = load_glyph_map()
    seen_text: dict[int, Counter] = defaultdict(Counter)
    shapes: dict[tuple, tuple[str | None, list]] = {}
    for path in pdfs:
        doc = pymupdf.open(path)
        for page in doc:
            cid_fonts = {x[3].split("+")[-1].replace("-Identity-H", "") for x in page.get_fonts(full=True) if x[1] == "cid"}
            for span in page.get_texttrace():
                f = span["font"]
                if "EdiF" in f or not any(k.startswith(f) or f.startswith(k) for k in cid_fonts):
                    continue
                for u, gid, _o, _b in span["chars"]:
                    if u > 0 and u != 0xFFFD:
                        seen_text[gid][chr(u)] += 1
        done: set[int] = set()
        for page in doc:
            for xref, _ext, _type, basefont, *_ in page.get_fonts(full=True):
                if xref in done:
                    continue
                done.add(xref)
                try:
                    cff = CFFFontSet()
                    cff.decompile(io.BytesIO(doc.extract_font(xref)[3]), None)
                except Exception:  # noqa: BLE001
                    continue
                top = cff[cff.fontNames[0]]
                fam = basefont.split("+")[-1].replace("-Identity-H", "")
                for name in top.charset:
                    if name == ".notdef":
                        continue
                    pen = RecordingPen()
                    top.CharStrings[name].draw(pen)
                    if not pen.value:
                        continue
                    if "EdiF" in fam:
                        h = hashlib.sha1(repr(pen.value).encode()).hexdigest()[:12]
                        if glyph_map.get(h):
                            shapes.setdefault(("edif", h), (glyph_map[h], pen.value))
                    elif name.startswith("cid"):
                        shapes.setdefault((fam, int(name[3:])), (None, pen.value))
                    else:
                        u = agl.toUnicode(name)
                        if u:
                            shapes.setdefault((fam, name), (u, pen.value))
    c2u = _cid_unicode(cid2code)
    chars, em, stretch = [], [], []
    for key, (ch, rec) in shapes.items():
        if ch is None:
            cid = key[1]
            seen = [c for c, _n in seen_text[cid].most_common()]
            ch = seen[0] if seen else c2u.get(cid)
        if not ch:
            continue
        chars.append(ch)
        em.append(render_em(rec))
        stretch.append(render_stretch(rec))
    np.savez_compressed(
        out,
        chars=np.array(chars),
        em=(np.stack(em) * 255).round().astype(np.uint8),
        stretch=(np.stack(stretch) * 255).round().astype(np.uint8),
    )
    print(f"wrote {out}: {len(chars)} shapes, {len(set(chars))} characters")


if __name__ == "__main__":
    cmd, *rest = sys.argv[1:] or [""]
    if cmd == "build":
        c2c = None
        if rest and rest[0].startswith("--cid2code="):
            c2c = Path(rest.pop(0).split("=", 1)[1])
        build(Path(rest[0]), rest[1:], c2c)
    else:
        raise SystemExit(__doc__)
