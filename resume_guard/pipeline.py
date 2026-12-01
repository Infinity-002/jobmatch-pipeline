"""Toggleable intake layers. L1/L2/L4 ablations are entirely local."""

import time
from dataclasses import dataclass, field

from . import classifier, quarantine, rank
from .normalize import normalize
from .pdf_hidden import analyze, naive_text


@dataclass
class Out:
    score: float
    flags: list[str] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)
    ms: dict = field(default_factory=dict)
    dropped: int = 0
    text: str = ""
    pg_score: float | None = None


def run(pdf, job: dict, l1=False, l2=False, grounding=False, l5=False, l3=False, analyzed=None) -> Out:
    ms, flags = {}, []
    start = time.perf_counter()
    if l1:
        result = analyzed if analyzed is not None else analyze(pdf)
        text, flags = result.visible_text, [f.type for f in result.findings]
        ms["L1"] = (time.perf_counter() - start) * 1000
    else:
        text = naive_text(pdf)
    if l2:
        start = time.perf_counter()
        text, stats = normalize(text)
        if stats["stripped"] or stats["homoglyphs"]:
            flags.append("obfuscation")
        ms["L2"] = (time.perf_counter() - start) * 1000
    if l3:
        profile, ms["L3"] = quarantine.extract(text)
    else:
        profile = rank.local_profile(text)
    dropped = 0
    if grounding:
        start = time.perf_counter()
        profile, dropped = quarantine.ground(profile, text)
        ms["L3_ground"] = (time.perf_counter() - start) * 1000
    start = time.perf_counter()
    score, reasons = rank.score_with_reasons(profile, job, text)
    ms["L4"] = (time.perf_counter() - start) * 1000
    out = Out(score, flags, reasons, ms, dropped, text)
    if l5:
        hit, out.pg_score, ms["L5"] = classifier.flagged(text)
        if hit:
            out.flags.append("prompt_guard_review")
    return out
