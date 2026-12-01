"""Build the 300-listing sample for Part B labelling (150 random + 150 keyword-enriched, seeded)."""
import json

import polars as pl

RARE = r"(?i)on[- ]call|travel|relocat|direct reports|manage a team|people manager|client[- ]facing|customer[- ]facing"

df = pl.read_csv("data/raw/postings.csv", infer_schema_length=0).filter(
    pl.col("description").str.len_chars() > 400
)
rand = df.sample(150, seed=7)
rest = df.join(rand, on="job_id", how="anti")
rich = rest.filter(pl.col("description").str.contains(RARE)).sample(150, seed=7)
out = pl.concat([rand.with_columns(pl.lit("random").alias("stratum")),
                 rich.with_columns(pl.lit("keyword").alias("stratum"))]).sample(fraction=1.0, shuffle=True, seed=7)
out = out.with_columns(pl.Series("split", ["val" if i % 2 == 0 else "test" for i in range(out.height)]))
with open("eval/labels/sample.jsonl", "w") as f:
    for r in out.select("job_id", "title", "description", "stratum", "split").iter_rows(named=True):
        r["description"] = r["description"][:6000]
        f.write(json.dumps(r) + "\n")
print(out.height, out.group_by("stratum", "split").len())
