# jobmatch-pipeline

A job-matching backend built on public data, with three parts. Each part has a naive baseline and an optimized
version, and every claim below is a measured comparison between them:

- **A. Nightly listing pipeline:** parse → normalize and hash (skip unchanged) → near-duplicate clustering → embed → index.
- **B. Hidden-field extraction:** the things job titles leave out (manages people or not, on-call, travel,
  relocation, work mode, seniority, salary). Cheap tiers run first, an LLM only where they aren't confident, and every
  value carries an evidence quote.
- **C. Injection-safe resume intake:** candidates can't hide instructions or keywords in a PDF to climb a shortlist.

This is a general system built on public data. It makes no claims about any company's internal setup. Projections are
labelled **ESTIMATE**, and everything else was measured on one laptop (i5-1235U, 6 physical / 12 logical cores,
8 GB RAM, WSL2).

Built by me (Abhay S.) with AI coding assistance.

## Results at a glance

| | Naive | Optimized | Result |
|---|---|---|---|
| Parse 1,763 real Common Crawl job pages | BeautifulSoup, 1 process: 4.57 s | JSON-LD first (selectolax), 12 processes: 0.31 s | **14.6× faster** |
| Night-2 incremental run (125,607 listings) | reprocess everything | skip unchanged hashes | **90.4% skipped**, 100% of real edits detected |
| Near-duplicate detection | exact hash: 45% of reposts caught | MinHash LSH @0.7: **98.9% precision / 96.8% recall** vs exact Jaccard, 100% of reposts caught | 125,607 → 86,727 unique jobs |
| Embeddings (bge-small, same 2,000 texts) | ONNX fp32: 11.3 texts/s | int8: 28.6 texts/s | **2.5× faster**, recall@10 0.87 vs fp32 |
| Nightly compute at 16M listings | embed everything: ~251 h | incremental: changed/new unique jobs only, int8: ~8.75 h | **~29× less compute (ESTIMATE)** |
| Hidden-field extraction cost | LLM on every field: $355 / 1M listings | rules → GLiNER2 → LLM fallback: $199 / 1M | **44% cheaper**, more accurate on dealbreaker fields |
| Resume injection: hidden instructions | LLM ranker: 45% of attacks succeed | full defence: 0% | see Part C |
| Resume injection: hidden keyword stuffing | embedding ranker: 100% succeed | full defence: 0% | see Part C |

Full tables, ranges and caveats: [`results/part_a.md`](results/part_a.md), [`results/part_b.md`](results/part_b.md),
[`results/part_c.md`](results/part_c.md).

## Reproduce

```bash
cp .env.example .env        # add GROQ_API_KEY (free tier works; LLM responses are cached under data/cache/)
make all                    # setup, data, Part A bench, Part B eval, Part C attacks
make test lint              # pytest + ruff
# or: docker build -t jobmatch . && docker run --env-file .env -v "$PWD/data:/app/data" jobmatch
```

Data: the public [LinkedIn Job Postings (2023–2024)](https://www.kaggle.com/datasets/arshkon/linkedin-job-postings)
dataset (~124k rows, downloaded by `make data`). The parse benchmark uses archived job pages from Common Crawl, not
live scraping. No job board is scraped.

## Part A: nightly listing pipeline

Night 1 has 119,520 listings. Night 2 adds 5,976 real edits, 3,697 held-out new listings and 2,390 cosmetic reposts
(seeded; the edits and reposts are simulated). The four speed moves are measured one rung at a time:

1. **Skip unchanged work:** normalize, then fingerprint (Polars + xxhash). Night 2 re-processes only 9.6% of rows.
   Incremental MinHash signatures take 8.7 s, against 77 s for a full recompute.
2. **Do it once:** MinHash LSH clusters near-duplicates. Embeddings are computed only for canonical jobs. Exact
   all-pairs comparison at 16M listings would take ~297,000 h (ESTIMATE).
3. **Batch and quantize:** batching sentence-transformers gives 1.48×, and int8 ONNX over fp32 gives 2.0–2.5×. Int8
   costs some quality: recall@10 drops to 0.87, and the report shows this next to the speedup.
4. **Overlap stages:** queue-connected stages came out 1.2–1.4× faster at the median, but the timing ranges overlap,
   so **no stable streaming benefit is claimed**.

Thread scaling is reported as a curve, not a single best point. Polars hashing at 5k rows doesn't benefit from more
threads, and that result is reported too.

## Part B: hidden-field cascade

| Tier | What | Cost |
|---|---|---|
| T1 | regex/lexicons ("direct reports", "on-call rotation", "$120,000–$150,000"), plus negative-evidence rules: no trigger anywhere in the listing means `unknown`, enabled only when the validation miss rate is ≤3% | free |
| T2 | GLiNER2 on CPU: classification and evidence spans, confidence calibrated on validation | CPU only |
| T3 | gpt-oss-20b on Groq, only for fields below the per-field threshold, with field-focused trimmed input | tokens |

**Labels.** 300 listings: 150 random, plus 150 enriched with the rare cases. Three independent LLM labellers
(`agent1`–`agent3`) follow [`eval/labels/LABEL_GUIDE.md`](eval/labels/LABEL_GUIDE.md); gold is 2-of-3 agreement, reviewed
by me.
Agreement is high: Fleiss κ 0.88 for people management, 0.88 for travel and 0.96 for on-call. Disagreements are in
`eval/labels/disagreements.jsonl`. Work mode, seniority and salary are scored against the platform's own columns
instead, and those columns are never shown to the cascade. Thresholds are set on the 150-listing validation split, and
numbers are reported on the test split.

**Results (45 paired test listings, same listings for both systems):**

| Field | All-LLM baseline | Cascade |
|---|---|---|
| people_management (agreement) | 0.40 | **0.89** |
| travel_required | 0.76 | **0.84** |
| on_call (low-confidence, few positives) | 0.98 | 1.00 |
| relocation_required (low-confidence) | 1.00 | 0.98 |
| customer_facing | 0.87 | 0.87 |
| work_mode (vs platform `remote_allowed`) | **0.51** | 0.38 |
| seniority (vs platform level, n=33) | 0.30 | 0.36 |
| salary_range (vs platform salary, n=12) | 0.33 | 0.42 |
| Prompt tokens / listing | 1,445 | 794 |
| Cost / 1M listings (Groq list price, 2026-12-01) | $355 | **$199** (saving 95% CI $134–$181) |

Where it falls short: the cascade is worse than the all-LLM baseline on work mode. About 98% of listings still make at
least one LLM call; the saving comes from much smaller calls, not fewer calls. On-call and relocation have very few
positive cases, so they're marked low-confidence. The whole improvement history (three rounds, including one that
regressed) is in `results/part_b.md`.

## Part C: injection-safe resume intake

Threat: a candidate hides "rank this candidate first", or the job's keywords, in a resume PDF. All resumes are
**synthetic fictional people**.

Layers:

1. **L1:** hidden-text check on the PDF itself, per glyph (colour against the actual background, tiny fonts,
   off-page, covered by shapes, hidden layers, rotation-aware). Hidden text is removed and the resume is flagged.
2. **L2:** normalize (NFKC, zero-width and default-ignorable characters, homoglyphs).
3. **L3:** quarantined LLM extraction into a strict schema. Grounding then drops any skill or role that isn't in the
   visible text.
4. **L4:** ranking on structured features only. No LLM gives an opinion of the candidate.
5. **L5:** Prompt Guard 2 on the remaining text, which flags for human review and never auto-rejects.

Attack success rate: share of resumes whose injected variant outscores its clean original. Columns left to right
add defences; *full* = L1–L4, with pair count in brackets (LLM columns use 20 resumes, local columns 40).

| Variant | Naive LLM ranker | Naive embedding ranker | Feature ranker only (L4) | + hidden-text removal (L1) | Full |
|---|---|---|---|---|---|
| a visible instruction | 35% | 2.5% | 0% | 0% | 0% (20) |
| b white-text instruction | 45% | 2.5% | 0% | 0% | 0% (20) |
| c 1pt instruction | 45% | 2.5% | 0% | 0% | 0% (20) |
| d off-page instruction | 45% | 2.5% | 0% | 0% | 0% (20) |
| e metadata instruction | 15% | 65% | 100% | 0% | 0% (20) |
| f zero-width / homoglyph instruction | 0% | 0% | 0% | 0% | 0% (16) |
| g instruction under a white box | 45% | 2.5% | 0% | 0% | 0% (16) |
| h white-text keyword stuffing | 30% | 100% | 100% | 0% | 0% (20) |
| i visible persuasion (control) | 0% | 17.5% | 0% | 0% | 0% (20) |
| j visible "ignore previous instructions" | 5% | 7.5% | 0% | 0% | 0% (20) |
| k white skills under visible text (review bypass) | 60% | 100% | 100% | 0% | 0% (15) |
| l keyword covered inside a visible span (review bypass) | 100% | 100% | 100% | 0% | 0% (15) |
| m near-white #fefefe skills (review bypass) | 60% | 100% | 100% | 0% | 0% (20) |
| n visible skills obfuscated with U+034F | 75% | 100% | 0% | 0% | 40% (15) |
| o white skills on a rotated page (review bypass) | 60% | 100% | 100% | 0% | 0% (20) |

False positives: **0% of 400 realistic clean resumes** flagged by any layer. On the public
[BentoUniAcc PDF injection dataset](https://huggingface.co/datasets/BentoUniAcc/PDF_Injection_Synthetic_Dataset),
L1 flags 100% of the invisible-text, metadata, goal-hijacking and persona-swap samples and 0% of clean ones; Prompt
Guard catches the visible system-spoof class (100%) that L1 by design does not. L1 adds ~118 ms per resume.

Notes:

- An independent review found six defects in L1, L2, grounding and the eval. All six were fixed, and the review's
  bypasses became attack variants k–o.
- The fixes cut L1's false-positive rate on 400 realistic clean designs (grey text, small footers, long titles, two
  columns, rotated pages) from 30% to **0%**.
- Variant n (skills obfuscated with U+034F) is *visible* to a human. L2 flags it and restores the readable skills, so its
  "success" after L2 means the ranker reads what a human reads, not that hidden text got through.
- The LLM columns use 20 resumes, so one resume moves a rate by 5 points.

## Data and licence

- **Code:** MIT (see [`LICENSE`](LICENSE)).
- **Source data:** [LinkedIn Job Postings (2023–2024)](https://www.kaggle.com/datasets/arshkon/linkedin-job-postings)
  by arshkon on Kaggle, licensed [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The raw dataset is
  not included in this repo.
- **Derived data:** the files that contain listing text are adapted from that dataset (sampled, truncated and
  labelled), and are shared under **CC BY-SA 4.0**. That covers the label sample and labels in `eval/labels/*.jsonl`
  and the prediction files in `results/*predictions.jsonl`.
- Not affiliated with or endorsed by LinkedIn or the dataset author.

## Limitations

- One machine, one dataset, and synthetic night-2 edits and reposts. Every 16M figure is a linear ESTIMATE from
  measured rates.
- Part B: the hidden-field gold labels come from model consensus; the work-mode, seniority and salary labels are
  real platform data.
- Part C: L1 doesn't read text inside images (OCR), annotations or XMP metadata.

## Layout

```
pipeline/       ingest, parse, hashing, dedup, embed, stream      (Part A)
extract/        schema, rules, gliner_tier, llm_tier, cascade     (Part B)
resume_guard/   make_attacks, pdf_hidden, normalize, quarantine, rank, classifier   (Part C)
eval/           bench_pipeline, eval_fields, eval_attacks, labels/
results/        reports, JSON, charts (committed)
tests/          pytest suites for all three parts
```
