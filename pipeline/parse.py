"""HTML -> structured job fields. Real Common Crawl pages (fetch_cc) with a synthetic fallback (render_pages).

Rungs (all return the same dict shape, so outputs can be compared):
  bs4        BeautifulSoup(lxml) full parse, find ld+json scripts, else get_text
  extruct    extruct JSON-LD extraction (lxml based), else get_text via bs4
  sel_ld     selectolax locates <script type=ld+json>, json.loads, selectolax text fallback
  fast       regex locate of the ld+json block (no DOM), json.loads, selectolax text fallback
"""

from __future__ import annotations

import gzip
import html as htmllib
import json
import multiprocessing as mp
import random
import re
import time
import zlib
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"
CC_DIR = DATA / "cc_html"
CC_INDEX = "CC-MAIN-2026-47"
CC_SOURCES = [  # (CDX url pattern, substring the URL must contain)
    ("*.myworkdayjobs.com/*", "/job/"),
    ("job-boards.greenhouse.io/*", "/jobs/"),
    ("boards.greenhouse.io/*", "/jobs/"),
    ("jobs.ashbyhq.com/*", "-"),
    ("jobs.lever.co/*", "-"),
]
TAG_RE = re.compile(r"<[^>]+>")
WS_RE = re.compile(r"\s+")
LD_RE = re.compile(r"<script[^>]+ld\+json[^>]*>(.*?)</script>", re.DOTALL | re.IGNORECASE)


# ---------------------------------------------------------------- shared field mapping
def _text(v) -> str:
    return WS_RE.sub(" ", TAG_RE.sub(" ", htmllib.unescape(v or ""))).strip() if isinstance(v, str) else ""


def _find_posting(obj):
    if isinstance(obj, list):
        for o in obj:
            r = _find_posting(o)
            if r:
                return r
    elif isinstance(obj, dict):
        t = obj.get("@type")
        if t == "JobPosting" or (isinstance(t, list) and "JobPosting" in t):
            return obj
        if "@graph" in obj:
            return _find_posting(obj["@graph"])
    return None


def _fields(jp: dict) -> dict:
    org = jp.get("hiringOrganization")
    loc = jp.get("jobLocation")
    if isinstance(loc, list):
        loc = loc[0] if loc else None
    addr = (loc or {}).get("address") if isinstance(loc, dict) else None
    return {
        "source": "jsonld",
        "title": _text(jp.get("title")),
        "company": _text(org.get("name") if isinstance(org, dict) else org),
        "location": _text(addr.get("addressLocality") if isinstance(addr, dict) else addr),
        "description": _text(jp.get("description")),
    }


def _fallback(title: str, text: str) -> dict:
    return {"source": "text", "title": title, "company": "", "location": "", "description": text}


# ---------------------------------------------------------------- rungs
def parse_bs4(html: str) -> dict:
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, "lxml")
    for s in soup.find_all("script", type="application/ld+json"):
        try:
            jp = _find_posting(json.loads(s.string or ""))
        except ValueError:
            continue
        if jp:
            return _fields(jp)
    t = soup.find("title")
    return _fallback(t.get_text(strip=True) if t else "", WS_RE.sub(" ", soup.get_text(" ")).strip())


def parse_extruct(html: str) -> dict:
    import extruct

    try:
        items = extruct.extract(html, syntaxes=["json-ld"], uniform=True)["json-ld"]
    except (ValueError, TypeError, KeyError):
        items = []
    jp = _find_posting(items)
    if jp:
        return _fields(jp)
    return parse_bs4(html) | {}  # extruct has no text fallback; reuse bs4 (cost counted)


def parse_sel_ld(html: str) -> dict:
    from selectolax.lexbor import LexborHTMLParser as HTMLParser

    tree = HTMLParser(html)
    for n in tree.css('script[type="application/ld+json"]'):
        try:
            jp = _find_posting(json.loads(n.text(strip=False)))
        except ValueError:
            continue
        if jp:
            return _fields(jp)
    t = tree.css_first("title")
    for tag in tree.css("script,style"):
        tag.decompose()
    return _fallback(t.text(strip=True) if t else "", WS_RE.sub(" ", tree.text(separator=" ")).strip())


def parse_fast(html: str) -> dict:
    if "ld+json" in html:
        for m in LD_RE.finditer(html):
            try:
                jp = _find_posting(json.loads(m.group(1)))
            except ValueError:
                continue
            if jp:
                return _fields(jp)
    from selectolax.lexbor import LexborHTMLParser as HTMLParser

    tree = HTMLParser(html)
    t = tree.css_first("title")
    for tag in tree.css("script,style"):
        tag.decompose()
    return _fallback(t.text(strip=True) if t else "", WS_RE.sub(" ", tree.text(separator=" ")).strip())


RUNGS = {"bs4": parse_bs4, "extruct": parse_extruct, "sel_ld": parse_sel_ld, "fast": parse_fast}

_PAGES: list[str] = []  # fork-inherited by workers so only indices cross the process boundary
_FN = None


def _work(rng):
    return [_FN(_PAGES[i])["source"] for i in range(*rng)]


def run_rung(name: str, pages: list[str], procs: int = 1) -> tuple[float, list[str]]:
    global _PAGES, _FN
    _PAGES, _FN = pages, RUNGS[name]
    t = time.perf_counter()
    if procs == 1:
        out = _work((0, len(pages)))
    else:
        step = max(1, len(pages) // (procs * 8))
        rngs = [(i, min(i + step, len(pages))) for i in range(0, len(pages), step)]
        with mp.get_context("fork").Pool(procs) as p:
            out = [s for r in p.map(_work, rngs) for s in r]
    return time.perf_counter() - t, out


# ---------------------------------------------------------------- Common Crawl fetch
def _warc_body(raw: bytes) -> str:
    rec = gzip.decompress(raw)
    parts = rec.split(b"\r\n\r\n", 2)  # WARC headers, HTTP headers, body
    return parts[2].decode("utf-8", "replace") if len(parts) == 3 else ""


def fetch_cc(target: int = 2000, budget_s: float = 120, workers: int = 2, seed: int = 0) -> dict:
    """CDX discovery and validated byte-range WARC reads; bounded workers and deadline.

    target is the total cached page count. Inherited pages retain their original
    urls.json; new captures have URL, WARC coordinates and filename in manifest.jsonl.
    """
    import concurrent.futures as cf

    import httpx

    CC_DIR.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    deadline = start + min(budget_s, 45 * 60)
    files = list(CC_DIR.glob("*.html"))
    stats = {"index": CC_INDEX, "cached_before": len(files), "saved": 0, "errors": []}
    if len(files) >= target:
        return stats | {"seconds": time.monotonic() - start}
    urls_path = CC_DIR / "urls.json"
    have = set(json.loads(urls_path.read_text())) if urls_path.exists() else set()
    original = set(have)
    rng = random.Random(seed)
    candidates = []
    headers = {"User-Agent": "job-pipeline-portfolio-research/0.1 (low concurrency)"}
    with httpx.Client(timeout=min(15, budget_s), headers=headers) as client:
        for pattern, must in CC_SOURCES:
            if time.monotonic() >= deadline:
                break
            try:
                response = client.get(f"https://index.commoncrawl.org/{CC_INDEX}-index",
                                      params={"url": pattern, "output": "json", "page": 0,
                                              "filter": ["status:200", "mime:text/html"]})
                response.raise_for_status()
                for line in response.text.splitlines():
                    row = json.loads(line)
                    if must in row["url"] and row["url"] not in have:
                        candidates.append(row)
                        have.add(row["url"])
            except (httpx.HTTPError, ValueError, KeyError) as exc:
                stats["errors"].append(type(exc).__name__)
            time.sleep(0.5)
        rng.shuffle(candidates)

        def one(row):
            if time.monotonic() >= deadline:
                return None
            try:
                offset, length = int(row["offset"]), int(row["length"])
                response = client.get("https://data.commoncrawl.org/" + row["filename"],
                                      headers={"Range": f"bytes={offset}-{offset + length - 1}"})
                response.raise_for_status()
                if response.status_code != 206 or len(response.content) != length:
                    return {"error": "invalid byte-range response"}
                body = _warc_body(response.content)
                time.sleep(0.1)
                return (row, body) if parse_sel_ld(body)["source"] == "jsonld" else None
            except (httpx.HTTPError, OSError, EOFError, zlib.error, ValueError) as exc:
                return {"error": type(exc).__name__}

        # Submit only a small window, so the executor never queues thousands of requests.
        base = max((int(f.stem) for f in files if f.stem.isdigit()), default=0)
        with cf.ThreadPoolExecutor(max_workers=workers) as executor:
            for begin in range(0, len(candidates), workers):
                if time.monotonic() >= deadline or len(files) + stats["saved"] >= target:
                    break
                for result in executor.map(one, candidates[begin:begin + workers]):
                    if isinstance(result, dict):
                        stats["errors"].append(result["error"])
                    elif result and len(files) + stats["saved"] < target:
                        row, body = result
                        stats["saved"] += 1
                        name = f"{base + stats['saved']:05d}.html"
                        (CC_DIR / name).write_text(body, encoding="utf-8")
                        with (CC_DIR / "manifest.jsonl").open("a") as manifest:
                            manifest.write(json.dumps(row | {"local_file": name}) + "\n")
    manifest_path = CC_DIR / "manifest.jsonl"
    saved_urls = {json.loads(line)["url"] for line in manifest_path.read_text().splitlines()} if manifest_path.exists() else set()
    urls_path.write_text(json.dumps(sorted(original | saved_urls)))
    stats["seconds"] = time.monotonic() - start
    (CC_DIR / "fetch_stats.json").write_text(json.dumps(stats, indent=2))
    return stats


def load_cc(limit: int | None = None) -> list[str]:
    files = sorted(CC_DIR.glob("*.html"))[:limit]
    return [f.read_text(encoding="utf-8", errors="replace") for f in files]


# ---------------------------------------------------------------- synthetic fallback
def render_pages(rows: list[dict], jsonld_frac: float = 0.6, seed: int = 0) -> list[str]:
    """Render listings as ATS-style pages; jsonld_frac of them embed JobPosting JSON-LD."""
    rng = random.Random(seed)
    pages = []
    for r in rows:
        desc = "".join(f"<p>{htmllib.escape(p)}</p>" for p in str(r["description"]).split("\n") if p)
        body = f"<div class='nav'>{'<a href=#>x</a>' * 30}</div><h1>{htmllib.escape(r['title'])}</h1>{desc}"
        ld = ""
        if rng.random() < jsonld_frac:
            ld = '<script type="application/ld+json">' + json.dumps({
                "@context": "https://schema.org", "@type": "JobPosting", "title": r["title"],
                "description": f"<div>{desc}</div>", "hiringOrganization": {"@type": "Organization", "name": r["company_name"]},
                "jobLocation": {"@type": "Place", "address": {"addressLocality": r["location"]}}}) + "</script>"
        pages.append(f"<!doctype html><html><head><title>{htmllib.escape(r['title'])}</title>{ld}<style>.a{{}}</style></head><body>{body}</body></html>")
    return pages


if __name__ == "__main__":
    import sys

    print(json.dumps(fetch_cc(int(sys.argv[1]) if len(sys.argv) > 1 else 5000, seed=int(sys.argv[2]) if len(sys.argv) > 2 else 0,
                              budget_s=float(sys.argv[3]) if len(sys.argv) > 3 else 45 * 60), indent=1))
