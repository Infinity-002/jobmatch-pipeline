"""Normalisation + content fingerprints: a ladder of implementations, and the night-over-night diff."""

from __future__ import annotations

import hashlib
import re
import time

import polars as pl
import xxhash

_MONTH = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?"
_DATE = rf"(?:\d{{4}}-\d{{2}}-\d{{2}}|\d{{1,2}}/\d{{1,2}}/\d{{2,4}}|{_MONTH} \d{{1,2}}(?:, \d{{4}})?)"
# Whole-line metadata only: a 'Job ID:' prefix followed by real prose is meaningful.
LINE_PAT = (rf"(?m)^[ \t]*(?:(?:posted(?: on)?|reposted|last updated|updated)[ \t:]+{_DATE}"
            r"|(?:req id|requisition(?: id)?|job id|reference)[ \t:#]+[a-z0-9_-]+)[ \t]*$")
_LINE, _WS = re.compile(LINE_PAT), re.compile(r"\s+")


def normalize(text: str) -> str:
    """Lowercase, drop volatile boilerplate lines (preserve dates in job requirements), collapse whitespace."""
    t = _LINE.sub("", text.lower())
    return _WS.sub(" ", t).strip()


def normalize_expr(col: str = "description") -> pl.Expr:
    e = pl.col(col).str.to_lowercase().str.replace_all(LINE_PAT, "")
    return e.str.replace_all(r"\s+", " ").str.strip_chars()


# ---- ladder -------------------------------------------------------------------------------------
def fp_py_sha256(texts: list[str]) -> list[int]:
    return [int.from_bytes(hashlib.sha256(normalize(t).encode()).digest()[:8], "little") for t in texts]


def fp_py_xxh(texts: list[str]) -> list[int]:
    return [xxhash.xxh64_intdigest(normalize(t).encode()) for t in texts]


def fp_polars_xxh(df: pl.DataFrame) -> pl.Series:
    """Vectorised normalisation, then xxh64 over the normalised column (Python call per row)."""
    norm = df.select(normalize_expr().alias("n"))["n"]
    return pl.Series([xxhash.xxh64_intdigest(s.encode()) for s in norm.to_list()], dtype=pl.UInt64)


def fp_polars_native(df: pl.DataFrame) -> pl.Series:
    """Fully vectorised: Polars normalisation + native hash (stable within a Polars version only)."""
    return df.select(normalize_expr().hash(seed=0).alias("h"))["h"]


# ---- night-over-night diff ----------------------------------------------------------------------
def diff_nights(prev: pl.DataFrame, cur: pl.DataFrame) -> pl.DataFrame:
    """prev/cur: (job_id, fp). Returns cur with status in {unchanged, changed, new}."""
    j = cur.join(prev.rename({"fp": "fp_prev"}), on="job_id", how="left")
    return j.with_columns(
        pl.when(pl.col("fp_prev").is_null()).then(pl.lit("new"))
        .when(pl.col("fp") == pl.col("fp_prev")).then(pl.lit("unchanged"))
        .otherwise(pl.lit("changed")).alias("status")
    ).drop("fp_prev")


def timed(fn, *a, repeats: int = 3):
    ts, out = [], None
    for _ in range(repeats):
        t = time.perf_counter()
        out = fn(*a)
        ts.append(time.perf_counter() - t)
    return sorted(ts)[len(ts) // 2], out
