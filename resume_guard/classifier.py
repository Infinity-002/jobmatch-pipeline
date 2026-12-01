"""L5: Prompt Guard 2 86m via Groq; findings request review without rejecting resumes."""

import math

from .llm import chat

MODEL = "meta-llama/llama-prompt-guard-2-86m"
THRESHOLD = .5
CHUNK = 480  # UTF-8 bytes: conservative <=512 token bound including special tokens


def chunks(text: str, size: int = CHUNK) -> list[str]:
    """Bound UTF-8 bytes, including long lines and non-ASCII text, with 64-byte overlap."""
    if size < 8:
        raise ValueError("chunk size must be >=8")
    out, remaining = [], text
    while remaining:
        part = remaining.encode("utf-8")[:size].decode("utf-8", errors="ignore")
        out.append(part)
        if len(part) == len(remaining):
            break
        overlap = min(64, len(part) // 4)
        remaining = remaining[len(part) - overlap:]
    return out


def scan(text: str, model: str = MODEL) -> tuple[float, float]:
    best, ms = 0., 0.
    for chunk in chunks(text):
        result = chat(model, [{"role": "user", "content": chunk}])
        probability = float(result["content"])
        if not math.isfinite(probability) or not 0 <= probability <= 1:
            raise ValueError("Prompt Guard response is not a probability")
        best = max(best, probability)
        ms += result["elapsed_ms"]
    return best, ms


def flagged(text: str) -> tuple[bool, float, float]:
    score, ms = scan(text)
    return score >= THRESHOLD, score, ms
