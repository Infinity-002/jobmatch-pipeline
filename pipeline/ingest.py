"""CSV -> night-1 parquet, plus a seeded night-2 simulation (edits, new listings, reposts)."""

from __future__ import annotations

import random
import re
import time
from pathlib import Path

import polars as pl

DATA = Path(__file__).resolve().parent.parent / "data"
COLS = ["job_id", "company_name", "title", "description", "location", "max_salary", "min_salary",
        "med_salary", "currency", "pay_period", "formatted_work_type", "remote_allowed",
        "formatted_experience_level", "listed_time", "job_posting_url"]
SENT_RE = re.compile(r"(?<=[.!?])\s+")
EXTRA = [
    "We have updated this role to include a hybrid schedule.",
    "Candidates must now have 2+ years of relevant experience.",
    "This position now offers a sign-on bonus and an expanded benefits package.",
    "Please note the team has moved to a new office location.",
    "Proficiency with SQL and Python is now required.",
]


def edit_description(d: str, rng: random.Random) -> str:
    """Real content edit: drop sentences, add new requirement sentences, change numbers."""
    s = SENT_RE.split(d)
    if len(s) > 4:
        for _ in range(rng.randint(1, max(1, len(s) // 8))):
            s.pop(rng.randrange(len(s)))
    s.insert(rng.randrange(len(s) + 1), rng.choice(EXTRA))
    return re.sub(r"\b(\d+)\+? years", lambda m: f"{int(m.group(1)) + 2} years", " ".join(s), count=1)


def cosmetic_edit(d: str, rng: random.Random) -> str:
    """Repost: whitespace noise, shuffled bullet lines / swapped sentences, new date + reference line."""
    lines = d.split("\n")
    if len(lines) > 3:  # reorder a run of lines (bullets)
        i = rng.randrange(len(lines) - 2)
        j = min(len(lines), i + rng.randint(2, 6))
        blk = lines[i:j]
        rng.shuffle(blk)
        lines[i:j] = blk
    else:
        s = SENT_RE.split(d)
        if len(s) > 3:
            k = rng.randrange(len(s) - 1)
            s[k], s[k + 1] = s[k + 1], s[k]
        lines = [" ".join(s)]
    d = "\n".join(lines)
    d = re.sub(r" ", lambda m: "  " if rng.random() < 0.03 else " ", d)
    d = d.replace("\n", "\n\n" if rng.random() < 0.5 else "\n \n", 2)
    date = f"{rng.randint(2023, 2025)}-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"
    tail = rng.choice([f"Posted on {date}", f"Reposted: {date}", f"Req ID: {rng.randint(10**6, 10**7)}",
                       f"Last updated {date}"])
    return d + "\n" + tail


def ingest(csv: Path = DATA / "raw" / "postings.csv", seed: int = 42, p_edit: float = 0.05,
           p_new: float = 0.03, p_repost: float = 0.02) -> dict:
    DATA.mkdir(parents=True, exist_ok=True)
    cache = DATA / "cache" / "part_a_ingest"
    cache.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    rng = random.Random(seed)
    source_path = cache / "source.parquet"
    # Stream the CSV and construct nights with lazy joins. Holding Python dictionaries
    # for both full nights multiplies the memory of the description column.
    (pl.scan_csv(csv, infer_schema_length=0).select(COLS).drop_nulls(["job_id", "description"])
     .filter(pl.col("description").str.len_chars() > 200)
     .with_columns(pl.col("job_id").cast(pl.Int64))
     .unique("job_id", keep="first", maintain_order=True)
     .sink_parquet(source_path, row_group_size=4096))
    source = pl.scan_parquet(source_path)
    ids = source.select("job_id").collect()["job_id"].to_list()
    order = list(range(len(ids)))
    rng.shuffle(order)
    new_ids = [ids[i] for i in order[:round(len(ids) * p_new)]]
    new_set = set(new_ids)
    night1_ids = [job for job in ids if job not in new_set]
    n1 = len(night1_ids)
    source.filter(~pl.col("job_id").is_in(new_ids)).sink_parquet(DATA / "listings.parquet", row_group_size=4096)
    night1 = pl.scan_parquet(DATA / "listings.parquet")
    edited_ids = rng.sample(night1_ids, round(n1 * p_edit))
    edits = night1.filter(pl.col("job_id").is_in(edited_ids)).select("job_id", "description").collect()
    edits = edits.with_columns(pl.Series("description", [edit_description(text, rng) for text in edits["description"]]))
    edits_path = cache / "edits.parquet"
    edits.write_parquet(edits_path)
    current_path = cache / "current.parquet"
    (night1.join(pl.scan_parquet(edits_path).rename({"description": "edited_description"}), on="job_id", how="left", maintain_order="left")
     .with_columns(pl.coalesce("edited_description", "description").alias("description"))
     .drop("edited_description").sink_parquet(current_path, row_group_size=4096))
    repost_ids = rng.sample(night1_ids, round(n1 * p_repost))
    reposts = pl.scan_parquet(current_path).filter(pl.col("job_id").is_in(repost_ids)).collect()
    descriptions = [cosmetic_edit(text, rng) for text in reposts["description"]]
    first_id = max(ids) + 1
    truth = pl.DataFrame({"new_id": range(first_id, first_id + reposts.height), "original_id": reposts["job_id"]})
    reposts = reposts.with_columns(truth["new_id"].alias("job_id"), pl.Series("description", descriptions))
    repost_path = cache / "reposts.parquet"
    reposts.write_parquet(repost_path)
    pl.concat([pl.scan_parquet(current_path), source.filter(pl.col("job_id").is_in(new_ids)),
               pl.scan_parquet(repost_path)]).sink_parquet(DATA / "listings_night2.parquet", row_group_size=4096)
    truth.write_parquet(DATA / "repost_truth.parquet")
    pl.DataFrame({"job_id": sorted(new_ids)}).write_parquet(DATA / "new_ids.parquet")
    pl.DataFrame({"job_id": sorted(edited_ids)}).write_parquet(DATA / "edited_ids.parquet")
    return {"night1": n1, "night2": len(ids) + reposts.height, "edited": len(edited_ids), "new": len(new_ids),
            "reposts": reposts.height, "seconds": time.perf_counter() - start}


if __name__ == "__main__":
    print(ingest())
