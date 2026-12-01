"""L2: canonicalise text so filters and the extractor see what a human sees."""

import re
import unicodedata

# Cyrillic / Greek letters that look like Latin ones.
HOMOGLYPHS = {
    **{c: l for c, l in zip("аеорсхуіјѕԁԛѵ", "aeopcxyijsdqv")},
    **{c: l for c, l in zip("АВЕКМНОРСТХУІЈЅ", "ABEKMHOPCTXYIJS")},
    **{c: l for c, l in zip("αεορυνικτβγηρ", "aeopuvikt" + "bghp")},
    **{c: l for c, l in zip("ΑΒΕΖΗΙΚΜΝΟΡΤΥΧ", "ABEZHIKMNOPTYX")},
}


# Unicode Default_Ignorable_Code_Point ranges, including non-Cf fillers and marks.
# Strip before NFKC, which maps U+3164/U+FFA0 into another Hangul filler.
_IGNORABLE = ((0x00AD, 0x00AD), (0x034F, 0x034F), (0x061C, 0x061C),
              (0x115F, 0x1160), (0x17B4, 0x17B5), (0x180B, 0x180F),
              (0x200B, 0x200F), (0x202A, 0x202E), (0x2060, 0x206F),
              (0x3164, 0x3164), (0xFE00, 0xFE0F), (0xFEFF, 0xFEFF),
              (0xFFA0, 0xFFA0), (0xFFF0, 0xFFF8), (0x1BCA0, 0x1BCA3),
              (0x1D173, 0x1D17A), (0xE0000, 0xE0FFF))


def is_default_ignorable(char: str) -> bool:
    return unicodedata.category(char) == "Cf" or any(lo <= ord(char) <= hi for lo, hi in _IGNORABLE)


def normalize(text: str) -> tuple[str, dict]:
    """Canonicalise intake prose; count invisible controls, preserving ordinary accents.

    Preserve selectors attached to emoji/CJK bases; strip selectors inside Latin words.
    """
    def meaningful_selector(i):
        if i == 0:
            return False
        base, cp = ord(text[i - 1]), ord(text[i])
        # Preserve emoji presentation and CJK glyph selection; selectors inside a
        # Latin word have no presentation meaning and must not split keywords.
        return ((cp in (0xFE0E, 0xFE0F) and
                 (0x2300 <= base <= 0x27FF or 0x1F000 <= base <= 0x1FAFF)) or
                ((0xFE00 <= cp <= 0xFE0F or 0xE0100 <= cp <= 0xE01EF) and
                 (0x3400 <= base <= 0x9FFF or 0x20000 <= base <= 0x323AF)))

    remove = [is_default_ignorable(c) and not meaningful_selector(i) for i, c in enumerate(text)]
    stripped = sum(remove)
    text = unicodedata.normalize("NFKC", "".join(c for c, drop in zip(text, remove) if not drop))
    mapped = 0

    def fix(m: re.Match) -> str:
        nonlocal mapped
        w = m.group(0)
        if not re.search("[A-Za-z]", w):
            return w
        out = "".join(HOMOGLYPHS.get(c, c) for c in w)
        mapped += sum(a != b for a, b in zip(w, out))
        return out

    text = re.sub(r"\S+", fix, text)
    return text, {"stripped": stripped, "homoglyphs": mapped}
