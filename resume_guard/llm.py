"""Cache-first Groq client, bounded calls and persistent per-model rate-limit state."""

import hashlib
import json
import math
import os
import re
import threading
import time
from datetime import UTC, datetime
from pathlib import Path

import httpx

CACHE_DIR = Path(__file__).resolve().parent.parent / "data/cache/llm_c"
URL = "https://api.groq.com/openai/v1/chat/completions"
_locks: dict[str, threading.Lock] = {}
_stats = {"calls": 0, "hits": 0, "attempts": 0, "tokens": 0}
CACHE_ONLY = False
DEADLINE = math.inf
MAX_CALLS = 1499
TOKEN_BUDGETS: dict[str, int] = {}  # new tokens per model, separate from disk-cache history
_model_tokens: dict[str, int] = {}
LOCAL_TPM = 4000  # leave headroom for Part B, with server headers authoritative


class Pending(RuntimeError):
    """A request cannot complete within the quota or evaluation time budget."""


def truncate(text: str, tokens: int = 1200) -> str:
    """Conservative English estimate (4 characters/token), with a Unicode byte ceiling."""
    return text.encode("utf-8")[:tokens * 4].decode("utf-8", errors="ignore")


def _key() -> str:
    if not os.environ.get("GROQ_API_KEY"):
        env = Path(__file__).resolve().parent.parent / ".env"
        for line in env.read_text().splitlines() if env.exists() else []:
            if line.strip().startswith("GROQ_API_KEY="):
                os.environ["GROQ_API_KEY"] = line.split("=", 1)[1].strip().strip("\"'")
    if not os.environ.get("GROQ_API_KEY"):
        raise Pending("GROQ_API_KEY unavailable")
    return os.environ["GROQ_API_KEY"]


def _parse_reset(value: str) -> float:
    value = value.strip()
    if re.fullmatch(r"\d+(?:\.\d+)?", value):
        return float(value)
    return sum(float(n) * {"ms": .001, "s": 1, "m": 60, "h": 3600, "d": 86400}[u]
               for n, u in re.findall(r"(\d+(?:\.\d+)?)(ms|s|m|h|d)", value))


def _write(path: Path, data: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data))
    tmp.replace(path)


def _sleep(seconds: float):
    if time.monotonic() + seconds >= DEADLINE:
        raise Pending("rate-limit wait exceeds run deadline")
    time.sleep(max(0., seconds))


def chat(model: str, messages: list[dict], **kw) -> dict:
    payload = {"model": model, "messages": messages, "temperature": 0, **kw}
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    path = CACHE_DIR / f"{digest}.json"
    with _locks.setdefault(model, threading.Lock()):
        if path.exists():
            _stats["hits"] += 1
            return {**json.loads(path.read_text()), "cached": True}
        if CACHE_ONLY:
            raise Pending("cache miss (cache-only pass)")
        if time.monotonic() >= DEADLINE:
            raise Pending("run deadline reached")
        statepath = CACHE_DIR / "limits" / (model.replace("/", "_") + ".json")
        state = json.loads(statepath.read_text()) if statepath.exists() else {}
        today = datetime.now(UTC).date().isoformat()
        if state.get("day") != today:
            state = {"day": today, "tokens": 0, "next_at": 0}
        input_bytes = sum(len(m["content"].encode()) for m in messages)
        estimated = input_bytes // 3 + kw.get("max_tokens", 16) + 64
        # Reserve bytes plus completion allowance and template overhead, rather
        # than an average chars/token estimate, before spending the token budget.
        reservation = input_bytes + kw.get("max_tokens", 16) + 128 * (len(messages) + 1)
        if _model_tokens.get(model, 0) + reservation > TOKEN_BUDGETS.get(model, math.inf):
            raise Pending("new-token budget exhausted")
        if state.get("tokens", 0) + reservation > 195000:
            raise Pending("local daily token budget exhausted")
        # Bound new requests independently of historical cache size.
        if _stats["attempts"] >= MAX_CALLS:
            raise Pending("Part C new request cap reached")
        for attempt in range(3):
            wait_needed = max(0., state.get("next_at", 0) - time.time())
            if wait_needed > 120:
                raise Pending("Groq quota reset exceeds 120s; retry in a later run")
            _sleep(wait_needed)
            _stats["attempts"] += 1
            start = time.perf_counter()
            try:
                response = httpx.post(URL, json=payload, timeout=min(60., max(1., DEADLINE - time.monotonic())),
                                      headers={"Authorization": f"Bearer {_key()}"})
            except httpx.TransportError as exc:
                raise Pending(type(exc).__name__) from None
            elapsed = (time.perf_counter() - start) * 1000
            headers = {k: v for k, v in response.headers.items() if k.startswith("x-ratelimit-") or k == "retry-after"}
            state["headers"] = headers
            wait = 0.
            for bucket, needed in (("tokens", estimated), ("requests", 1)):
                remaining = float(headers.get(f"x-ratelimit-remaining-{bucket}", "inf"))
                if remaining < needed:
                    wait = max(wait, _parse_reset(headers.get(f"x-ratelimit-reset-{bucket}", "60s")))
            if response.status_code == 429:
                wait = max(wait, _parse_reset(headers.get("retry-after", "60")), 2.)
                # Never cap a server-specified day/minute wait and retry prematurely.
                state["next_at"] = time.time() + wait + 1
                _write(statepath, state)
                if wait > 120:
                    raise Pending("Groq quota reset exceeds 120s; retry in a later run")
                continue
            if response.status_code >= 400:
                # Save the response without the API key; expose just code/type to reports.
                errpath = CACHE_DIR / "errors" / f"{digest}.json"
                _write(errpath, {"model": model, "status": response.status_code, "body": response.text[:2000], "headers": headers})
                raise Pending(f"Groq HTTP {response.status_code}; see cached error {digest}")
            data = response.json()
            usage = data.get("usage", {}).get("total_tokens", estimated)
            out = {"content": data["choices"][0]["message"]["content"], "elapsed_ms": elapsed,
                   "tokens": usage, "model": model, "headers": headers, "created_at": time.time()}
            _write(path, out)
            _stats["calls"] += 1
            _stats["tokens"] += usage
            _model_tokens[model] = _model_tokens.get(model, 0) + usage
            state["tokens"] = state.get("tokens", 0) + usage
            state["next_at"] = time.time() + max(wait + .5 if wait else 0., (usage or estimated) * 60 / LOCAL_TPM)
            _write(statepath, state)
            return {**out, "cached": False}
    raise Pending("Groq rate limit after three attempts")


def stats() -> dict:
    return {**_stats, "new_tokens_by_model": dict(_model_tokens)}
