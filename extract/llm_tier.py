"""Tier 3 / baseline: gpt-oss-20b on Groq with strict JSON-schema output, an on-disk cache and rate-limit handling."""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from pathlib import Path

from .schema import ENUMS, Decision, enforce_evidence

MODEL = "openai/gpt-oss-20b"
CACHE_ONLY = False
NEW_TOKEN_BUDGET: int | None = None
_new_tokens_used = 0
CACHE = Path(__file__).resolve().parents[1] / "data" / "cache" / "llm_b"
ROOT = Path(__file__).resolve().parents[1]
PERIODS = ["hourly", "weekly", "biweekly", "monthly", "yearly", "unknown"]

DEFS = {
    "work_mode": "remote = work from anywhere/home; hybrid = some office days; onsite = must work at a site; unknown if not stated.",
    "people_management": "manages_people = the role itself has direct reports / supervises or leads a team of people (project leadership or mentoring alone is NOT); ic = clearly an individual contributor; unknown otherwise.",
    "on_call": "yes = requires on-call/pager/after-hours emergency rotation (shift work alone is not); no only if explicitly stated; else unknown.",
    "travel_required": "yes = job requires travel (stated % or frequent travel or client sites); no only if explicitly stated; else unknown.",
    "relocation_required": "yes = candidate must relocate/be willing to relocate (relocation assistance alone is unknown); no only if explicitly stated.",
    "customer_facing": "yes = regularly interacts directly with customers, clients or patients; no only if explicitly stated; else unknown.",
    "seniority": "intern, junior (entry level), mid, senior, lead (principal/manager/director+); unknown if not inferable.",
}
SALARY_DEF = "salary_range: pay stated in the text (min, max numbers, currency code, period). Use null/unknown if no pay is stated."

_SECTION_DROP = re.compile(
    r"equal opportunity|\bEEO\b|veteran status|protected (?:class|status)|reasonable accommodation|affirmative action|"
    r"without regard to|disabilit(?:y|ies) (?:or|and)|401\(?k\)?|health insurance|\bdental\b|"
    r"\bvision\s+(?:insurance|plan|plans|coverage|benefits)\b|paid time off|\bPTO\b|"
    r"benefits (?:include|package)|about (?:us|the company)|our (?:mission\s+(?:is|statement|to|:)|values|story)|who we are|"
    r"drug[- ]free|e-?verify|background check", re.IGNORECASE)
_KEEP = re.compile(r"[$£€]\s?\d|salary|compensation|pay range|per hour|on[- ]call|travel|relocat|direct report|remote|hybrid|on-?site", re.IGNORECASE)


def trim(text: str, limit: int = 3500) -> str:
    """Drop EEO/benefits/boilerplate sentences (unless they carry a field-relevant keyword), then cap length."""
    parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    kept = [p for p in parts if not _SECTION_DROP.search(p) or _KEEP.search(p)]
    return " ".join(kept)[:limit]


FIELD_TRIGGERS: dict[str, re.Pattern[str]] = {
    "work_mode": re.compile(
        r"\b(?:remote\w*|hybrid|on[- ]?site|onsite|in[- ]?office|in[- ]?person|telecommut\w*|"
        r"work\s+from\s+(?:home|anywhere)|wfh|home[- ]based|"
        r"days?\s+(?:a|per|each)\s+week\s+(?:in|at)\s+(?:the\s+)?office|"
        r"location|office|facility|store|warehouse|clinic|hospital|branch|campus|headquarters|assignment\s+in)\b",
        re.IGNORECASE,
    ),
    "people_management": re.compile(
        r"\b(?:direct\s+reports?|indirect\s+reports?|people\s+manag\w*|supervis\w*|oversee\w*|oversight|subordinates?|"
        r"headcount|delegat\w*|individual\s+contributor|workforce|associates|staff|personnel|"
        r"manag(?:e|es|ing)\s+(?:a|the|our|an)\s+(?:\w+\s+){0,2}(?:team|staff|group|department|crew)|"
        r"(?:guide|mentor|coach|train|hire|hiring|supervise|manage|develop)\s+(?:\w+\s+){0,2}"
        r"(?:team|staff|associates|employees|direct|personnel)|"
        r"performance\s+(?:reviews?|evaluations?)|report(?:s|ing)?\s+(?:to|into))\b",
        re.IGNORECASE,
    ),
    "on_call": re.compile(
        r"\b(?:on[- ]?call|oncall|pager(?:duty)?|after[- ]?hours?|24/7|stand[- ]?by|"
        r"emergency\s+(?:rotation|coverage|support|response))\b",
        re.IGNORECASE,
    ),
    "travel_required": re.compile(
        r"\b(?:travel\w*|trips?\b|field\s+(?:tech\w*|engineer\w*|service|visit\w*|rep\w*)|"
        r"(?:client|customer|site|home|in[- ]home|patient|store|branch|facility)\s+(?:visits?|appointments?)|"
        r"mileage|overnight|flight\w*|driver'?s?\s+licen\w*)\b",
        re.IGNORECASE,
    ),
    "relocation_required": re.compile(
        r"\b(?:relocat\w*|moving\s+(?:to|allowance|expenses)|local\s+candidates?)\b",
        re.IGNORECASE,
    ),
    "customer_facing": re.compile(
        r"\b(?:custom\w*|client\w*|patient\w*|guest\w*|resident\w*|patron\w*|shopper\w*|consumer\w*|student\w*|children|"
        r"investor\w*|agency|public\b|front[- ]desk|reception\w*|cashier|sales\b|retail\b|tours?\b|seminars?\b|"
        r"point\s+of\s+contact|interact\s+with)\b",
        re.IGNORECASE,
    ),
    "seniority": re.compile(
        r"\b(?:intern(?:ship)?|co-?op|junior|jr\.?|entry[- ]level|trainee|new\s+grad\w*|apprentice|mid[- ]?level|"
        r"associate|senior|sr\.?|lead\b|principal|staff\b|director|vp|vice\s+president|chief|head\s+of|"
        r"manager|mgr|executive|level|tier|\bi{1,3}\b|\biv\b|"
        r"\d{1,2}\+?\s*(?:-|–|to)?\s*\d{0,2}\s*\+?\s*(?:years?|months?)(?:\s+of)?\s+(?:[\w/]+\s+){0,2}experience)\b",
        re.IGNORECASE,
    ),
    "salary_range": re.compile(
        r"[$£€]\s?\d|\d+\s?[kK]\b|\b(?:USD|GBP|EUR|salary|salaries|compensation|pay\s*(?:range|rate|scale)|base\s+pay|wage\w*|"
        r"hourly|per\s+hour|/hr|per\s+year|/yr|annual(?:ly)?\s+(?:salary|pay|base|rate)|"
        r"weekly|per\s+week|/wk|monthly|per\s+month|/mo|biweekly)\b",
        re.IGNORECASE,
    ),
}


_WORK_MODE_CTX_TRIGGER = re.compile(
    r"\b(?:remote\w*|hybrid|on[- ]?site|onsite|in[- ]?office|in[- ]?person|telecommut\w*|virtual\w*|"
    r"work\s+from\s+(?:home|anywhere)|wfh|home[- ]based|commut\w*|local\s+candidates?|"
    r"days?\s+(?:a|per|each)\s+week\s+(?:in|at)\s+(?:the\s+)?office|"
    r"location|office|facility|store|warehouse|clinic|hospital|branch|campus|headquarters|"
    r"plant|factory|worksite|job\s*site|laboratory|lab\b|restaurant|hotel|pharmacy|school|classroom|"
    r"assignment\s+in|based\s+in|located\s+in|shift|in\s+the\s+field|field[- ]based)\b",
    re.IGNORECASE,
)
_SENIORITY_CTX_TRIGGER = re.compile(
    r"\b(?:intern(?:ship)?|co-?op|junior|jr\.?|entry[- ]level|trainee|new\s+grad\w*|recent\s+grad\w*|apprentice|mid[- ]?level|"
    r"associate|senior|sr\.?|lead\b|principal|staff\b|director|vp|vice\s+president|chief|head\s+of|"
    r"manager|mgr|executive|supervisor|level|tier|grade|gs-\d+|\bi{1,3}\b|\biv\b|"
    r"experienced|seasoned|high\s+school|ged|diploma|associate'?s|bachelor'?s|master'?s|mba|ph\.?d|j\.?d\.?|bs/ba|ba/bs|"
    r"(?:\d{1,2}\+?\s*(?:-|–|to)?\s*\d{0,2}\s*\+?|one|two|three|four|five|six|seven|eight|nine|ten)\s*"
    r"(?:years?|yrs?|months?)(?:\s+of)?\s+(?:[\w/,'-]+\s+){0,4}experience|"
    r"(?:minimum|at\s+least)\s+(?:\d{1,2}|one|two|three|four|five)\s+(?:years?|yrs?|months?))\b",
    re.IGNORECASE,
)
_CTX_SECTION_START = re.compile(
    r"^(?:basic|minimum|required|preferred|essential|job|position|role|candidate|education\s*(?:&|and)?\s*experience)?\s*"
    r"(?:requirements?|qualifications?|experience|education(?:\s*(?:&|and)\s*experience)?|skills|credentials|"
    r"who\s+you\s+are|what\s+you(?:'ll|\s+will)\s+bring|what\s+we(?:'re|\s+are)\s+looking\s+for|"
    r"what\s+you\s+need(?:\s+to\s+succeed)?|desired\s+(?:characteristics|skills|qualifications)|"
    r"conditions\s+of\s+employment|(?:work\s*)?location|work\s+(?:environment|arrangement|schedule|setting|hours)|"
    r"job\s+details|position\s+summary|job\s+summary|about\s+(?:the\s+)?(?:role|position|job))(?:\s*:|\b)",
    re.IGNORECASE,
)
_ANY_HEADER = re.compile(r"^[A-Z][A-Za-z0-9 &/'’(),.-]{2,55}:?$")
_HEADER_LOC_LINE = re.compile(
    r"\b(?:location|work\s*location|schedule|shift|job\s*type|employment\s*type|reports?\s*to)\s*:"
    r"|\b[A-Z][A-Za-z .'-]{2,25},\s*[A-Z]{2}\b"
)
_ABBREV_END = re.compile(
    r"(?:\b[A-Za-z]|\b(?:Sr|Jr|Dr|Mr|Ms|Mrs|vs|etc|approx|min|max|e\.g|i\.e|U\.S|J\.D|Ph\.D|B\.S|B\.A|M\.S|M\.A))\.$"
)


def _smart_spans(text: str) -> list[tuple[int, int]]:
    raw: list[tuple[int, int]] = []
    start = 0
    for m in re.finditer(r"(?<=[.!?])\s+|\n+|(?<=[.!?])(?=[A-Z])|(?=\s*[•●▪◦]\s*)", text):
        end = m.start()
        if end > start:
            raw.append((start, end))
        start = m.end()
    if start < len(text):
        raw.append((start, len(text)))
    spans: list[tuple[int, int]] = []
    for a, b in raw:
        if spans and _ABBREV_END.search(text[spans[-1][0]:spans[-1][1]]) and "\n" not in text[spans[-1][1]:a]:
            spans[-1] = (spans[-1][0], b)
        else:
            spans.append((a, b))
    return spans


def _clip_window(text: str, a: int, b: int, match_pos: int, max_span: int = 360) -> tuple[int, int]:
    if b - a <= max_span:
        return a, b
    lo = max(a, match_pos - max_span // 2)
    hi = min(b, lo + max_span)
    lo = max(a, hi - max_span)
    if lo > a:
        sp = text.find(" ", lo, match_pos)
        if sp != -1:
            lo = sp + 1
    if hi < b:
        sp = text.rfind(" ", match_pos, hi)
        if sp != -1:
            hi = sp
    return lo, hi


def focus_text_with_meta(text: str, fields: list[str], limit: int = 3500, intro_chars: int = 400) -> tuple[str, bool]:
    """Return (per-field focused text, used_fallback).

    When work_mode or seniority is unresolved, preserves header/location lines, requirements/qualifications/
    experience/location sections, and expanded work-mode/seniority cues; otherwise uses tight trigger windows.
    """
    nl = text.find("\n")
    title_end = nl if 0 <= nl <= 250 else 0
    windows: list[tuple[int, int]] = [(0, title_end)] if title_end > 0 else []
    need_ctx = "work_mode" in fields or "seniority" in fields
    eff_intro = max(intro_chars, 550) if need_ctx else intro_chars
    sec_cap = 850
    pats = []
    for f in fields:
        if need_ctx and f == "work_mode":
            pats.append(_WORK_MODE_CTX_TRIGGER)
        elif need_ctx and f == "seniority":
            pats.append(_SENIORITY_CTX_TRIGGER)
        elif f in FIELD_TRIGGERS:
            pats.append(FIELD_TRIGGERS[f])

    in_sec = False
    sec_start: int | None = None
    matched_any = False
    for a, b in _smart_spans(text[title_end:]):
        ga, gb = title_end + a, title_end + b
        seg = text[ga:gb]
        s_strip = seg.strip()
        if _SECTION_DROP.search(seg) and not _KEEP.search(seg):
            if _ANY_HEADER.match(s_strip) and not _CTX_SECTION_START.match(s_strip):
                in_sec = False
            continue
        if need_ctx:
            is_short_hdr = len(s_strip) <= 80 and len(s_strip.split()) <= 7
            if _CTX_SECTION_START.match(s_strip) and (is_short_hdr or ":" in s_strip[:45]):
                in_sec = True
                sec_start = ga
                windows.append((ga, gb))
                matched_any = True
            elif _ANY_HEADER.match(s_strip) and len(s_strip.split()) <= 5 and "\n" in text[max(0, ga - 2):ga + 1]:
                in_sec = False
        if a < eff_intro:
            windows.append((ga, gb if need_ctx else min(gb, title_end + eff_intro + 160)))
        elif need_ctx and in_sec and sec_start is not None and gb - sec_start <= sec_cap:
            windows.append((ga, gb))
        elif need_ctx and a < 1200 and _HEADER_LOC_LINE.search(seg):
            windows.append((ga, min(gb, ga + 360)))
            matched_any = True
        hits = [m for p in pats for m in p.finditer(seg)]
        if hits:
            matched_any = True
            if gb - ga <= 360:
                windows.append((ga, gb))
            else:
                for m in hits:
                    windows.append(_clip_window(text, ga, gb, ga + m.start(), 360))
    if not matched_any:
        return trim(text, limit), True
    windows.sort()
    merged = [windows[0]]
    for a, b in windows[1:]:
        pa, pb = merged[-1]
        if a <= pb + 2:
            merged[-1] = (pa, max(pb, b))
        else:
            merged.append((a, b))
    parts = [text[a:b].strip() for a, b in merged if text[a:b].strip()]
    return "\n".join(parts)[:limit], False


def focus_text(text: str, fields: list[str], limit: int = 3500) -> str:
    return focus_text_with_meta(text, fields, limit=limit)[0]


def build_schema(fields: list[str]) -> dict:
    props: dict = {}
    for f in fields:
        if f == "salary_range":
            props.update({"salary_min": {"anyOf": [{"type": "number"}, {"type": "null"}]},
                          "salary_max": {"anyOf": [{"type": "number"}, {"type": "null"}]},
                          "salary_currency": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                          "salary_period": {"type": "string", "enum": PERIODS},
                          "salary_range_evidence": {"type": "string"}})
        else:
            props[f] = {"type": "string", "enum": list(ENUMS[f])}
            props[f + "_evidence"] = {"type": "string"}
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


def build_messages(text: str, fields: list[str]) -> list[dict]:
    defs = "\n".join(f"- {f}: {DEFS[f]}" if f != "salary_range" else f"- {SALARY_DEF}" for f in fields)
    sys = ("You extract hidden job-listing facts from the listing text only; never guess from the job title or industry. "
           "For every value other than unknown/null give '<field>_evidence': an exact, verbatim substring of the listing "
           "(max 200 chars) that supports it, else use unknown and an empty evidence string.\nFields:\n" + defs)
    return [{"role": "system", "content": sys}, {"role": "user", "content": text}]


class LLMUnavailable(RuntimeError):
    """Daily quota exhausted or repeated failures; caller should degrade, not crash."""


_lock = threading.Lock()
_state = {"remaining_tokens": None, "reset_at": 0.0, "remaining_requests": None, "requests_reset_at": 0.0, "unavailable": None}
_client = None


def _groq():
    global _client
    if _client is None:
        from groq import Groq
        if not os.environ.get("GROQ_API_KEY"):
            for line in ((ROOT / ".env").read_text().splitlines() if (ROOT / ".env").exists() else []):
                if line.startswith("GROQ_API_KEY="):
                    os.environ["GROQ_API_KEY"] = line.split("=", 1)[1].strip().strip("\"'")
        if not os.environ.get("GROQ_API_KEY"):
            raise LLMUnavailable("GROQ_API_KEY unavailable")
        _client = Groq(max_retries=0, timeout=45.0)
    return _client


def _dur(s: str) -> float:
    m = re.findall(r"([\d.]+)(ms|s|m|h)", s or "")
    return sum(float(v) * {"ms": 0.001, "s": 1, "m": 60, "h": 3600}[u] for v, u in m)


def _pause(seconds: float):
    end = time.monotonic() + seconds
    while (left := end - time.monotonic()) > 0:
        time.sleep(min(left, 30))


def _headers(headers):
    return {k: v for k, v in headers.items() if k.lower().startswith("x-ratelimit-") or k.lower() == "retry-after"}


def _update_rate_state(h: dict) -> None:
    if "x-ratelimit-remaining-tokens" in h:
        _state["remaining_tokens"] = int(h["x-ratelimit-remaining-tokens"])
    if "x-ratelimit-reset-tokens" in h:
        _state["reset_at"] = time.time() + _dur(h.get("x-ratelimit-reset-tokens", "0s"))
    if "x-ratelimit-remaining-requests" in h:
        _state["remaining_requests"] = int(h["x-ratelimit-remaining-requests"])
    if "x-ratelimit-reset-requests" in h:
        _state["requests_reset_at"] = time.time() + _dur(h.get("x-ratelimit-reset-requests", "0s"))


def _json_object_messages(messages: list[dict], schema: dict) -> list[dict]:
    req_keys = json.dumps(list(schema.get("required", ())))
    hint = f"\nReturn ONLY a single valid JSON object with exact keys: {req_keys}."
    out = [dict(m) for m in messages]
    if out and out[0].get("role") == "system":
        out[0]["content"] = out[0]["content"] + hint
    else:
        out.insert(0, {"role": "system", "content": hint.strip()})
    return out


def call(messages: list[dict], schema: dict, model: str = MODEL) -> dict:
    """Disk cache precedes circuit breaker; bounded retries respect token/request headers."""
    global _new_tokens_used
    key = hashlib.sha256(json.dumps([model, messages, schema, "low", 2500], sort_keys=True).encode()).hexdigest()
    p = CACHE / f"{key}.json"
    if p.exists():
        return {**json.loads(p.read_text()), "cache_hit": True}
    if CACHE_ONLY:
        raise LLMUnavailable("uncached LLM call disabled (--cached-only)")
    if _state["unavailable"]:
        raise LLMUnavailable(_state["unavailable"])
    est = sum(len(m["content"]) for m in messages) // 3 + 600
    waited = 0.0
    mode = "schema_t0"
    for attempt in range(8):
        with _lock:
            if NEW_TOKEN_BUDGET is not None and _new_tokens_used >= NEW_TOKEN_BUDGET:
                raise LLMUnavailable(f"new-token budget reached ({_new_tokens_used}/{NEW_TOKEN_BUDGET})")
            wait = 0.0
            if _state["remaining_tokens"] is not None and _state["remaining_tokens"] < est:
                wait = max(wait, _state["reset_at"] - time.time() + 0.5)
            if _state["remaining_requests"] == 0:
                wait = max(wait, _state["requests_reset_at"] - time.time() + 0.5)
            if wait > 180:
                raise LLMUnavailable("rate-limit reset exceeds 180 seconds; rerun later")
            _pause(max(wait, 0))
            waited += max(wait, 0)
            req_msgs = _json_object_messages(messages, schema) if mode == "json_object" else messages
            req_temp = 0.2 if mode == "schema_t02" else 0
            req_fmt = ({"type": "json_object"} if mode == "json_object"
                       else {"type": "json_schema", "json_schema": {"name": "extract", "schema": schema, "strict": True}})
            t0 = time.perf_counter()
            try:
                r = _groq().chat.completions.with_raw_response.create(
                    model=model, messages=req_msgs, temperature=req_temp, reasoning_effort="low",
                    max_completion_tokens=2500, response_format=req_fmt)
            except Exception as e:
                if isinstance(e, LLMUnavailable):
                    raise
                status = getattr(e, "status_code", None)
                headers = _headers(getattr(getattr(e, "response", None), "headers", {}) or {})
                _update_rate_state(headers)
                CACHE.mkdir(parents=True, exist_ok=True)
                body = getattr(e, "body", None)
                error = {"status": status, "headers": headers, "body": body, "model": model, "mode": mode}
                (CACHE / f"{key}.{time.time_ns()}.error.json").write_text(json.dumps(error, default=str))
                if status == 429:
                    msg = str(body).lower()
                    if any(x in msg for x in ("per day", "tpd", "rpd")):
                        _state["unavailable"] = "daily Groq quota exhausted"
                        raise LLMUnavailable(_state["unavailable"]) from e
                    retry = headers.get("retry-after", "")
                    try:
                        delay = float(retry)
                    except ValueError:
                        delay = max(_dur(headers.get("x-ratelimit-reset-tokens", "")), 2 ** attempt)
                    if delay > 180:
                        raise LLMUnavailable("Groq retry-after exceeds 180 seconds") from e
                    _pause(delay + 1)
                    waited += delay + 1
                    continue
                if status == 400 and isinstance(body, dict) and (body.get("error") or {}).get("code") == "json_validate_failed":
                    if mode == "schema_t0":
                        mode = "schema_t02"
                        continue
                    if mode == "schema_t02":
                        mode = "json_object"
                        continue
                if status is None or status >= 500:
                    _pause(2 ** attempt)
                    continue
                message = f"Groq rejected request (HTTP {status})"
                if status in (401, 403, 404):
                    _state["unavailable"] = message
                raise LLMUnavailable(message) from e
            lat = time.perf_counter() - t0
            h = _headers(r.headers)
            _update_rate_state(h)
            c = r.parse()
            _new_tokens_used += int(c.usage.prompt_tokens) + int(c.usage.completion_tokens)
            content = c.choices[0].message.content
            if mode == "json_object":
                try:
                    parsed = json.loads(content)
                except (TypeError, json.JSONDecodeError) as exc:
                    raise LLMUnavailable("malformed structured LLM response (json_object fallback)") from exc
                if not isinstance(parsed, dict) or set(parsed) != set(schema.get("required", ())):
                    raise LLMUnavailable("incomplete structured LLM response (json_object fallback)")
            out = {"content": content, "finish_reason": c.choices[0].finish_reason,
                   "usage": {"prompt": c.usage.prompt_tokens, "completion": c.usage.completion_tokens},
                   "latency": lat, "rate_wait_s": waited, "headers": h, "model": model}
            if mode != "schema_t0":
                out["fallback_mode"] = mode
            CACHE.mkdir(parents=True, exist_ok=True)
            tmp = p.with_suffix(f".{os.getpid()}.tmp")
            tmp.write_text(json.dumps(out))
            tmp.replace(p)
            return {**out, "cache_hit": False}
    raise LLMUnavailable("Groq retries exhausted")


def _num(x):
    return float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) else None


def parse(content: str, fields: list[str], text: str, tier: str) -> dict[str, Decision]:
    try:
        o = json.loads(content)
    except (TypeError, json.JSONDecodeError):
        o = {}
    if not isinstance(o, dict):
        o = {}
    out = {}
    for f in fields:
        if f == "salary_range":
            lo, hi = _num(o.get("salary_min")), _num(o.get("salary_max"))
            if lo is None and hi is None:
                d = Decision(f, "unknown", "", 1.0, tier)
            else:
                lo = lo if lo is not None else hi
                hi = hi if hi is not None else lo
                d = Decision(f, {"min": lo, "max": hi, "currency": o.get("salary_currency"), "period": o.get("salary_period")},
                             o.get("salary_range_evidence", ""), 1.0, tier)
        else:
            v = o.get(f, "unknown")
            d = Decision(f, v if v in ENUMS[f] else "unknown", o.get(f + "_evidence", "") or "", 1.0, tier)
        out[f] = enforce_evidence(d, text)
    return out


def extract(text: str, fields: list[str], tier: str = "t3", do_trim: bool = True, focus: bool = True) -> tuple[dict[str, Decision], dict]:
    body = (focus_text(text, fields) if focus else trim(text)) if do_trim else text
    schema = build_schema(fields)
    r = call(build_messages(body, fields), schema)
    try:
        payload = json.loads(r["content"])
    except (TypeError, json.JSONDecodeError) as exc:
        raise LLMUnavailable("malformed structured LLM response (cached for inspection)") from exc
    if (not isinstance(payload, dict) or set(payload) != set(schema["required"])
            or r.get("finish_reason", "stop") != "stop"):
        raise LLMUnavailable("incomplete structured LLM response (cached for inspection)")
    return parse(r["content"], fields, text, tier), {**r["usage"], "latency": r["latency"],
        "rate_wait_s": r.get("rate_wait_s", 0), "cache_hit": r.get("cache_hit", False), "finish_reason": r.get("finish_reason")}
