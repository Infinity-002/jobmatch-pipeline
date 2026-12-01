"""Tier 2: GLiNER2 (fastino/gliner2-base-v1, CPU). One pass per listing: a classification task per field plus a
span-entity type per field. The class probability is the confidence; the span (widened to its sentence) is the
evidence quote. A non-unknown class without a supporting span has its confidence halved.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

from .rules import parse_salary
from .schema import UNKNOWN, Decision

MODEL = "fastino/gliner2-base-v1"
INPUT_CHARS = 3000
MAX_LEN = 512
TORCH_THREADS = 4
CACHE = Path(__file__).resolve().parents[1] / "data" / "cache" / "gliner_b"

# label -> value, per field; the last label of each list is the "not stated" class.
CLS: dict[str, dict[str, str]] = {
    "work_mode": {"fully remote work": "remote", "hybrid work": "hybrid", "on-site work": "onsite", "work location not stated": UNKNOWN},
    "people_management": {"manages a team of direct reports": "manages_people", "individual contributor without direct reports": "ic",
                          "people management not stated": UNKNOWN},
    "on_call": {"on-call duty required": "yes", "no on-call duty": "no", "on-call not mentioned": UNKNOWN},
    "travel_required": {"travel required": "yes", "no travel required": "no", "travel not mentioned": UNKNOWN},
    "relocation_required": {"relocation required": "yes", "relocation not required": "no", "relocation not mentioned": UNKNOWN},
    "customer_facing": {"works directly with customers or clients": "yes", "no customer contact": "no", "customer contact not mentioned": UNKNOWN},
    "seniority": {"internship": "intern", "entry level junior": "junior", "mid level": "mid", "senior level": "senior",
                  "lead or director level": "lead", "seniority not stated": UNKNOWN},
}
SPANS = {"work_mode": "work arrangement (remote, hybrid or on-site)", "people_management": "direct reports or team management duty",
         "on_call": "on-call or pager requirement", "travel_required": "travel requirement", "relocation_required": "relocation requirement",
         "customer_facing": "customer or client interaction duty", "seniority": "seniority or experience level",
         "salary_range": "salary or pay range"}

_model = None


def _load(threads: int = 2):
    global _model
    import torch
    if torch.get_num_threads() != threads:
        torch.set_num_threads(threads)
    if _model is None:
        from gliner2 import GLiNER2
        _model = GLiNER2.from_pretrained(MODEL).to("cpu").eval()
    return _model


def _raw(text: str, fields: list[str]) -> tuple[dict, float]:
    key = hashlib.sha256(json.dumps([MODEL, sorted(fields), text, INPUT_CHARS, MAX_LEN]).encode()).hexdigest()
    p = CACHE / f"{key}.json"
    if p.exists():
        d = json.loads(p.read_text())
        return {**d["out"], "_torch_threads": d.get("threads", 2)}, d["latency"]
    threads = 2 if len(fields) > 3 else TORCH_THREADS
    m = _load(threads)
    s = m.create_schema()
    for f in fields:
        if f in CLS:
            s.classification(f, list(CLS[f]))
    s.entities({SPANS[f]: "" for f in fields})
    t0 = time.time()
    out = m.extract(text[:INPUT_CHARS], s, include_confidence=True, include_spans=True, max_len=MAX_LEN)
    lat = time.time() - t0
    CACHE.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps({"out": out, "latency": lat, "threads": threads}))
    tmp.replace(p)
    return {**out, "_torch_threads": threads}, lat


def _sentence(text: str, a: int, b: int, cap: int = 200) -> str:
    lo = max(text.rfind(c, 0, a) for c in ".\n!?") + 1
    hi_c = [i for i in (text.find(c, b) for c in ".\n!?") if i != -1]
    hi = (min(hi_c) + 1) if hi_c else len(text)
    s = text[lo:hi].strip()
    if len(s) > cap:  # keep the span inside the capped window
        o = text.find(s)
        a2 = max(o, min(a - 60, o + len(s) - cap))
        s = text[a2:a2 + cap].strip()
    return s


def run_gliner(text: str, fields: list[str]) -> tuple[dict[str, Decision], float]:
    out, lat = _raw(text, fields)
    ents = out.get("entities", {})
    res: dict[str, Decision] = {}
    for f in fields:
        spans = sorted(ents.get(SPANS[f], []), key=lambda e: -e["confidence"])
        if f == "salary_range":
            d, _ = parse_salary(spans[0]["text"]) if spans else (None, False)
            res[f] = d and Decision(f, d.value, d.evidence, spans[0]["confidence"], "t2") or Decision(f, UNKNOWN, "", 0.5, "t2")
            continue
        c = out.get(f) or {}
        label = c.get("label")
        v = CLS[f].get(label, UNKNOWN)
        conf = float(c.get("confidence", 0.0))
        ev = ""
        if v != UNKNOWN:
            if spans:
                ev = _sentence(text, spans[0]["start"], spans[0]["end"])
            else:
                conf *= 0.5
            if not ev:
                conf *= 0.5
        res[f] = Decision(f, v, ev, conf, "t2")
    for d in res.values():
        d.extra["torch_threads"] = out.get("_torch_threads", TORCH_THREADS)
    return res, lat
