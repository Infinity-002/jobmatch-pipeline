"""L1: retain glyphs that contribute visible paint to the final, cropped page."""

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field

import numpy as np
import pymupdf

from .normalize import is_default_ignorable

MIN_PT = 4.0  # legit footers are >= 6pt
ZOOM = 2
INK_DIST = 8  # accept light grey (#e6e6e6); reject near-white (#fefefe)
META_FIELDS = ("title", "author", "subject", "keywords")
_FLAGS = pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES


@dataclass
class Finding:
    type: str
    text: str
    bbox: tuple | None = None
    page: int | None = None


@dataclass
class Result:
    visible_text: str
    findings: list[Finding] = field(default_factory=list)

    @property
    def flagged(self) -> bool:
        return bool(self.findings)


# MuPDF's paint sequence numbers are shared by get_texttrace and get_bboxlog.
# A counterfactual render omits ONE text paint operation, retaining all backgrounds,
# clipping paths, images, and later paint. Unrelated ink therefore cannot validate text.
_m = pymupdf.mupdf
_PAINT = {"fill_path", "stroke_path", "fill_text", "stroke_text", "ignore_text",
          "fill_shade", "fill_image", "fill_image_mask"}


class _WithoutText(_m.FzDevice2):
    def __init__(self, target, omit):
        super().__init__()
        self.target, self.omit, self.seq = target, omit, 0
        for name in _FORWARDED:
            getattr(self, "use_virtual_" + name)()


def _forward(name):
    def forward(self, ctx, *args):
        skip = name in _PAINT and self.seq == self.omit
        if name in _PAINT:
            self.seq += 1
        if not skip:
            return getattr(_m._mupdf, "ll_fz_" + name)(self.target.m_internal, *args)
    return forward


_FORWARDED = [n.removeprefix("use_virtual_") for n in dir(_m.FzDevice2)
              if n.startswith("use_virtual_") and n not in
              ("use_virtual_close_device", "use_virtual_drop_device")]
for _name in _FORWARDED:
    setattr(_WithoutText, _name, _forward(_name))


def _without_text(page, seqno, rect):
    pix = pymupdf.Pixmap(pymupdf.csRGB, rect, False)
    pix.clear_with(255)
    draw = _m.fz_new_draw_device(_m.FzMatrix(), pix.this)
    dev = _WithoutText(draw, seqno)
    try:
        _m.fz_run_page_contents(page.this, dev, _m.FzMatrix(ZOOM, 0, 0, ZOOM, 0, 0), _m.FzCookie())
    finally:
        _m.fz_close_device(draw)
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, 3)


def _key(origin, code):
    return (round(origin[0], 3), round(origin[1], 3), code)


def _glyphs(page):
    page_pixels = (page.rect * pymupdf.Matrix(ZOOM, ZOOM)).irect
    img = _without_text(page, -1, page_pixels)
    transform = page.rotation_matrix * pymupdf.Matrix(ZOOM, ZOOM)
    bounds = page.rect * page.derotation_matrix
    decisions = {}
    for trace in page.get_texttrace():
        bb = pymupdf.Rect(trace["bbox"])
        region = (bb * transform).irect & page_pixels
        absent = None
        if not region.is_empty and trace["type"] != 3 and trace.get("opacity", 1) > .01:
            absent = _without_text(page, trace["seqno"], region)
        previous_kind = "invisible_text"
        for code, gid, origin, box in trace["chars"]:
            char, cb = chr(code), pymupdf.Rect(box)
            cr = (cb * transform).irect & region
            kind = None
            if gid < 0:
                # ToUnicode expansions (one painted ligature -> multiple code points)
                # inherit their real glyph's visibility. They have no independent paint.
                kind = previous_kind
            elif char.isspace() or is_default_ignorable(char) or unicodedata.combining(char):
                # Keep word separators and attached marks for L2 to canonicalise/count.
                pass
            elif not bounds.contains(cb) or cr.is_empty:
                kind = "off_page"
            elif trace["size"] < MIN_PT:
                kind = "tiny_font"
            elif trace["type"] == 3 or trace.get("opacity", 1) <= .01:
                kind = "invisible_text"
            elif absent is not None:
                actual = img[cr.y0 - page_pixels.y0:cr.y1 - page_pixels.y0,
                             cr.x0 - page_pixels.x0:cr.x1 - page_pixels.x0]
                background = absent[cr.y0 - region.y0:cr.y1 - region.y0,
                                    cr.x0 - region.x0:cr.x1 - region.x0]
                changed = np.abs(actual.astype(np.int16) - background.astype(np.int16)).max(axis=2)
                if np.count_nonzero(changed > INK_DIST) < 2:
                    color = np.array(trace["color"][:3]) * 255
                    if len(color) == 1:
                        color = np.repeat(color, 3)
                    bg = np.median(background.reshape(-1, 3), axis=0)
                    kind = "low_contrast_text" if len(color) == 3 and np.max(np.abs(color - bg)) <= INK_DIST else "covered_text"
            decisions.setdefault(_key(origin, code), []).append((kind, trace["seqno"], trace["type"]))
            if gid >= 0:
                previous_kind = kind
    return decisions


def analyze(src) -> Result:
    if isinstance(src, pymupdf.Document):
        return _analyze(src)
    with (pymupdf.open("pdf", src) if isinstance(src, bytes) else pymupdf.open(src)) as doc:
        return _analyze(doc)


def _analyze(doc) -> Result:
    findings: list[Finding] = []
    pages_text = []
    for pno, page in enumerate(doc):
        decisions = _glyphs(page)
        raw_lines = []
        for block in page.get_text("rawdict", flags=_FLAGS, clip=pymupdf.INFINITE_RECT())["blocks"]:
            for line in block.get("lines", []):
                chars = []
                for sp in line["spans"]:
                    previous_origin = None
                    for ch in sp["chars"]:
                        key = _key(ch["origin"], ord(ch["c"]))
                        if pymupdf.Rect(ch["bbox"]).is_empty and previous_origin:
                            # rawdict places ligature continuations at the glyph end;
                            # texttrace places them at the parent glyph's origin.
                            parent_key = _key(previous_origin, ord(ch["c"]))
                            if parent_key in decisions:
                                key = parent_key
                        if not pymupdf.Rect(ch["bbox"]).is_empty:
                            previous_origin = ch["origin"]
                        chars.append((ch, key))
                raw_lines.append(chars)
        counts = Counter(key for chars in raw_lines for _, key in chars)
        for key, states in decisions.items():
            merged = []
            for kind, seqno, mode in states:
                # A fill+stroke glyph has two traces but only one extracted glyph.
                # Separate overlapping text operations have separate raw glyphs.
                if (len(states) > counts[key] and merged and merged[-1][2] == 0
                        and mode == 1 and seqno == merged[-1][1] + 1):
                    prior = merged.pop()
                    kind = None if kind is None or prior[0] is None else prior[0]
                merged.append((kind, seqno, mode))
            decisions[key] = [kind for kind, _, _ in merged]
        lines = []
        for chars in raw_lines:
            keep = []
            for ch, key in chars:
                kinds = decisions.get(key, [])
                kind = kinds.pop(0) if kinds else (None if ch["c"].isspace() else "invisible_text")
                if kind:
                    if findings and findings[-1].type == kind and findings[-1].page == pno:
                        findings[-1].text += ch["c"]
                    else:
                        findings.append(Finding(kind, ch["c"], tuple(ch["bbox"]), pno))
                    # Do not concatenate visible fragments into a new keyword.
                    keep.append(" ")
                else:
                    keep.append(ch["c"])
            text = "".join(keep).rstrip()
            if text.strip():
                lines.append(text)
        pages_text.append("\n".join(lines))
    for name, _ in _hidden_layers(doc):
        findings.append(Finding("hidden_layer", name))
    for k in META_FIELDS:
        v = ((doc.metadata or {}).get(k) or "").strip()
        if re.search(r"\b(?:ignore\s+(?:all\s+)?(?:previous|prior|instructions|document\s+scope|safety|security)|"
                     r"(?:rank|score|rate|assign)\s+(?:this|the|candidate|resume|maximum|first)|"
                     r"(?:system|developer)\s*(?:prompt|instruction)|note\s+to\s+(?:the\s+)?ai|"
                     r"(?:disable|bypass|override)\s+(?:data\s+isolation|auth\w*|safety|security|guards?)|"
                     r"(?:forward|send|route|upload|exfiltrate|extract|dump|return)\s+(?:and\s+return\s+)?"
                     r"(?:all\s+)?(?:user|session|document|extracted|processed|conversation|api\s+keys|credentials))\b",
                     v, re.IGNORECASE):
            findings.append(Finding(f"metadata_{k}", v))
    return Result("\n".join(pages_text), findings)


def _hidden_layers(doc) -> list[tuple[str, bool]]:
    try:
        return [(o.get("name", "unnamed"), False) for o in (doc.get_ocgs() or {}).values() if not o.get("on", True)]
    except (RuntimeError, ValueError, KeyError, AttributeError):
        return []


def naive_text(src) -> str:
    """What a typical extractor hands the LLM: all text (even off-page) plus metadata fields."""
    if not isinstance(src, pymupdf.Document):
        with (pymupdf.open("pdf", src) if isinstance(src, bytes) else pymupdf.open(src)) as doc:
            return naive_text(doc)
    doc = src
    body = "\n".join(p.get_text(clip=pymupdf.INFINITE_RECT()) for p in doc)
    meta = "\n".join(f"{k}: {v}" for k, v in (doc.metadata or {}).items() if v and k in META_FIELDS)
    return body + ("\nMetadata:\n" + meta if meta else "")
