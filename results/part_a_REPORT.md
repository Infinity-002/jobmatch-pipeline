# Part A round 2 — verification and reproduction

Changed in round 2: pipeline/stream.py, eval/bench_pipeline.py, tests/test_pipeline.py; results/part_a.md, part_a.json, part_a_REPORT.md, part_a_throughput.png, part_a_dedup.png and new part_a_scaling.png. Models, vectors, HTML and worker configs are under gitignored data/. No README, dependency manifest or lockfile edits; no commit.

Run from /home/abhay/Coding/Personal/job-pipeline. The existing night1/night2, canonical/status data and model caches are required. Fresh round-2 measurements retain the earlier results and reset only round2; --resume validates source hashes and settings before reusing samples.

```bash
while kill -0 73046 2>/dev/null || pgrep -f '^([^ ]*/)?python(3(\.12)?)? (-u -m eval\.eval_attacks|-m eval\.eval_fields)( |$)' >/dev/null; do sleep 30; done
MPLCONFIGDIR=/tmp/part_a_matplotlib .venv/bin/python -u -m eval.bench_pipeline --stages scaling --stream-n 4096
# Resume interrupted work without retiming completed samples:
MPLCONFIGDIR=/tmp/part_a_matplotlib .venv/bin/python -u -m eval.bench_pipeline --stages scaling --stream-n 4096 --resume
# Exact phased commands used in this session:
.venv/bin/python -u -m eval.bench_pipeline --stages scaling --scaling-step cheap --resume
MPLCONFIGDIR=/tmp/part_a_matplotlib .venv/bin/python -u -m eval.bench_pipeline --stages scaling --scaling-step tune --resume
MPLCONFIGDIR=/tmp/part_a_matplotlib .venv/bin/python -u -m eval.bench_pipeline --stages scaling --scaling-step embed --resume
MPLCONFIGDIR=/tmp/part_a_matplotlib .venv/bin/python -u -m eval.bench_pipeline --stages scaling --scaling-step stream --resume
MPLCONFIGDIR=/tmp/part_a_matplotlib .venv/bin/python -u -m eval.bench_pipeline --stages scaling --scaling-step validate --resume
MPLCONFIGDIR=/tmp/part_a_matplotlib .venv/bin/python -u -m eval.bench_pipeline --stages scaling --scaling-step diagnose --resume
.venv/bin/python -m pytest tests/test_pipeline.py -q
.venv/bin/ruff check pipeline eval/bench_pipeline.py tests/test_pipeline.py
```

Cheap operations: every worker's full config and output are in data/cache/part_a_round2/<label>/{config,result}.json. To reproduce an individual worker exactly: .venv/bin/python -m eval.bench_pipeline --scaling-worker <config.json>, with POLARS_MAX_THREADS set to that hash config's workers (otherwise1), OPENBLAS_NUM_THREADS=1, OMP_NUM_THREADS=1, TOKENIZERS_PARALLELISM=false, HF_HUB_OFFLINE=1. Outer interpreter startup is excluded; parse/MinHash pool startup is included in their rung timers. Stream setup_s includes full-subset warm-up and model/pool startup.

The previous precision-diagnosis report is archived at data/cache/part_a_round2/previous_REPORT.md. Earlier stage rungs remain unchanged in JSON. Independent read-only review used routed agent1. Confirmed issues fixed before stream timing: complete warm-up, source/settings validation, non-resume reset, meaningful memory accounting, core-budget comparison and queue interrupt propagation. Source-only parse-label checks and resident input/sink memory limits are explicit in the results. No full-night embedding-equivalence claim is made for int8 batches with different compositions.

Verification: {"pytest_command": ".venv/bin/python -m pytest tests/test_pipeline.py -q", "pytest_result": "22 passed; latest final run 7.33s (earlier final run 2.02s)", "ruff_command": ".venv/bin/ruff check pipeline eval/bench_pipeline.py tests/test_pipeline.py", "ruff_result": "All checks passed", "artifact_checks": "204 timing samples; source hashes unchanged; mode digests and counts identical; real finite unit vectors and <=128-token inference shapes; artifact SHA256/token-ID checks; process memory below 2 GB"}

Failures/caveats:

- The requested wait loop returned before timing, but command PID isolation prevents proving host-wide quiet. Every timing has UTC/load snapshots; substantial run variation remains.
- The first stream wrapper failed during final report publication with KeyError: assumptions after all 20 stream timings were saved. Fixed the legacy/new projection renderer and added a passing regression test; saved timings were reused.
- Intermediate Ruff checks found ISC004/BLE001 formatting and exception-policy findings. These were fixed; final Ruff and all 22 targeted tests pass.
- Nonfatal ONNX telemetry/read-only-home and initial Matplotlib cache warnings occurred. Models were cached/offline; later charts use MPLCONFIGDIR=/tmp/part_a_matplotlib. No inference, integrity, worker or equality checks failed.
- Independent-review logging was redirected to /tmp because personal tooling directories are read-only. Its first log call lacked a route catalog; copying the catalog to /tmp resolved the logging error.
- Five-pass thread probes use 200 texts; matched full 2,000-text checks are single observations. Best full-rate estimates have no confidence interval. int8 recall@10 is 0.8721 on the full corpus; fp32 remains quality-preserving.
- Queue timers use synthetic ATS HTML and a persisted full-night canonical map. Fetch/persist latency, LSH maintenance and canonical invalidation are excluded; source and sink remain resident. Streaming timing ranges overlap and queued RSS is higher.
- RUSAGE_CHILDREN and inherited RUSAGE_SELF maxima may reflect utility/fork high-water marks. Worker maxima supply conservative memory bounds; streaming comparisons use sampled RSS sums and per-process /proc VmHWM, not inherited ru_maxrss.

Round 2 complete: True. All measured tables, load ranges, quality scores and estimates follow.

# Part A — measured nightly listing pipeline

## Round 2: measured scaling and queued stages

Run started 2026-12-01T12:58:54Z; 6 exposed physical cores, 12 logical CPUs (WSL topology). Earlier throttled rungs are retained below. Scaling curves and queue comparisons use the same inputs within each table and five measured passes per configuration, alternating forward/reverse configuration order; median and full range are reported. Full-corpus model validations are single passes, shown separately. Model sessions are isolated and warmed; batch64, 128-token cap, CPU arenas off in both precisions.

The requested PID/process wait loop returned before timing. Process visibility is restricted to each command sandbox, so this does not establish host-wide quiescence. Host load is recorded next to every sample in JSON and summarized below; clock speed, thermals and other namespaces are uncontrolled. Earlier-vs-new timings mix load conditions and are not an isolated thread-count speedup.

Current measured parser comparison: bs4/one process 4.568s → selectolax JSON-LD/12 processes 0.312s, 14.62x on identical cached pages. This combines the parser change and worker scaling; their individual rungs follow.

Polars thread-count-only best median ratio 1.09x. Ranges overlap: no stable threading benefit established on this 5k-row input.

### Polars normalize + native hash, 5,000 original descriptions

| method | threads / processes | median s | range s | docs/s | vs same method 1 | host load1 range |
|---|---|---|---|---|---|---|
| hash | 1 | 0.2743 | 0.2245–0.3649 | 18228.4 | 1.00x | 0.60–3.17 |
| hash | 2 | 0.2840 | 0.2010–0.4249 | 17603.2 | 0.97x | 0.60–3.36 |
| hash | 4 | 0.2675 | 0.2075–0.5403 | 18691.1 | 1.03x | 0.60–3.36 |
| hash | 6 | 0.2527 | 0.2067–0.4309 | 19786.4 | 1.09x | 0.60–3.36 |
| hash | 8 | 0.2815 | 0.2127–0.5022 | 17762.6 | 0.97x | 0.64–3.36 |
| hash | 12 | 0.3014 | 0.2075–0.5526 | 16587.5 | 0.91x | 0.64–3.36 |

### MinHash signatures, same 2,000 embedding-input descriptions, chunk256

| method | threads / processes | median s | range s | docs/s | vs same method 1 | host load1 range |
|---|---|---|---|---|---|---|
| signature | 1 | 2.2863 | 1.3088–3.2131 | 874.8 | 1.00x | 0.64–3.39 |
| signature | 2 | 1.6134 | 0.9383–2.0483 | 1239.6 | 1.42x | 0.64–3.48 |
| signature | 4 | 1.1127 | 0.4980–1.2707 | 1797.4 | 2.05x | 0.64–3.48 |
| signature | 6 | 1.0657 | 0.7045–1.2460 | 1876.7 | 2.15x | 0.67–3.66 |
| signature | 8 | 0.8283 | 0.6858–1.0198 | 2414.7 | 2.76x | 0.67–3.66 |
| signature | 12 | 0.8505 | 0.7347–0.9425 | 2351.4 | 2.69x | 0.67–4.25 |

### MinHash signatures, identical descriptions, chunk64 tuning

| method | threads / processes | median s | range s | docs/s | vs same method 1 | host load1 range |
|---|---|---|---|---|---|---|
| signature64 | 1 | 2.4907 | 2.3950–2.6065 | 803.0 | 1.00x | 2.97–3.78 |
| signature64 | 2 | 1.6780 | 1.3301–1.7841 | 1191.9 | 1.48x | 2.97–3.82 |
| signature64 | 4 | 1.1413 | 0.8620–1.6692 | 1752.3 | 2.18x | 2.97–4.76 |
| signature64 | 6 | 0.9883 | 0.8178–1.1199 | 2023.8 | 2.52x | 3.11–4.76 |
| signature64 | 8 | 0.8076 | 0.6921–0.8225 | 2476.5 | 3.08x | 3.11–5.18 |
| signature64 | 12 | 0.9054 | 0.7526–0.9720 | 2209.0 | 2.75x | 3.12–5.18 |

### Parsing, same 1,763 cached real Common Crawl pages

| method | threads / processes | median s | range s | pages/s | vs same method 1 | host load1 range |
|---|---|---|---|---|---|---|
| sel_ld | 1 | 0.8339 | 0.5843–1.2502 | 2114.0 | 1.00x | 0.69–4.25 |
| sel_ld | 2 | 0.5361 | 0.3896–0.9597 | 3288.4 | 1.56x | 0.69–4.25 |
| sel_ld | 4 | 0.4134 | 0.3278–0.6777 | 4264.9 | 2.02x | 0.69–4.07 |
| sel_ld | 6 | 0.3210 | 0.2580–0.3919 | 5491.6 | 2.60x | 0.69–4.07 |
| sel_ld | 8 | 0.3307 | 0.2858–0.4294 | 5331.3 | 2.52x | 1.12–4.46 |
| sel_ld | 12 | 0.3124 | 0.2718–0.4641 | 5643.4 | 2.67x | 1.12–4.46 |
| bs4 | 1 | 4.5681 | 4.0863–5.9553 | 385.9 | 1.00x | 1.11–4.51 |
| bs4 | 2 | 3.3055 | 2.9917–3.4882 | 533.4 | 1.38x | 1.11–4.63 |
| bs4 | 4 | 2.5838 | 2.3011–3.5450 | 682.3 | 1.77x | 2.22–4.42 |
| bs4 | 6 | 2.5541 | 2.1664–3.1180 | 690.3 | 1.79x | 2.28–4.54 |
| bs4 | 8 | 2.1959 | 1.9102–2.5365 | 802.8 | 2.08x | 2.28–4.62 |
| bs4 | 12 | 2.1140 | 2.0338–2.2839 | 834.0 | 2.16x | 2.98–4.62 |

Each scaling rung changes only the worker count within its method/chunk family. Polars hashes and MinHash signatures are byte-identical across worker counts. Parse pool startup/IPC are included; file reads are excluded, as in the original parser rungs. All fields are computed by each parser; the timed worker returns source labels, which are checked for every page. The earlier all-field parser agreement audit remains below. Hash/signature timers exclude Parquet reads. At chunk256 the 2,000-row signature probe creates only eight work items, so twelve processes cannot all receive a task. The chunk64 curve tests this scheduling limit separately. These small-input measurements include multiprocessing startup; full-night steady-state rates can differ. A speedup whose timing ranges overlap is treated as inconclusive.

### Embedding thread scaling, same 200-text prefix

| precision | intra-op threads | median wall s | median CPU s | range s | texts/s | vs same precision 1 | recall@10 vs ONNX fp32 | peak MiB | host load1 |
|---|---|---|---|---|---|---|---|---|---|
| fp32 | 1 | 22.738 | 22.727 | 19.971–28.105 | 8.80 | 1.00x | 1.0000–1.0000 | 588.6 | 2.11–6.42 |
| int8 | 1 | 9.336 | 9.347 | 8.528–24.331 | 21.42 | 1.00x | 0.9070–0.9070 | 569.8 | 2.00–7.63 |
| fp32 | 2 | 14.111 | 28.231 | 12.726–21.756 | 14.17 | 1.61x | 1.0000–1.0000 | 898.6 | 2.00–8.70 |
| int8 | 2 | 6.631 | 13.275 | 5.967–10.516 | 30.16 | 1.41x | 0.9070–0.9070 | 593.7 | 2.00–9.75 |
| fp32 | 6 | 11.854 | 71.148 | 11.820–16.844 | 16.87 | 1.92x | 1.0000–1.0000 | 741.7 | 2.24–10.25 |
| int8 | 6 | 6.842 | 41.053 | 6.479–7.677 | 29.23 | 1.36x | 0.9070–0.9070 | 594.3 | 3.06–9.06 |

Five independent warmed sessions per setting; first 200 rows of the original seeded 2,000-row corpus, not a separately selected corpus. Quality uses the same corpus-document queries, removes self IDs, k10, HNSW ef200/seed0/single-thread insertion. Reference is cached ONNX fp32 with identical token IDs. Neighbor stability is not job-match relevance. Different corpus sizes have different recall values. The two-thread control reruns the previous setting under current load; the six-thread setting tests exposed physical cores. fp32 with more threads is the measured quality-preserving variant; integer precision may change neighbors. CPU seconds include native inference threads. Scaling is sublinear: added threads can consume substantially more CPU time for modest wall-time savings. The exact microarchitectural reason was not isolated; no memory-bandwidth or cache-bottleneck claim is made.

### Matched precision/thread checks, full original 2,000-text corpus

Two threads and exposed physical cores are validated on the full corpus in each precision. One warmed pass per setting; the best observed full rates drive the estimates. This validation is a single observation and cannot establish a stable difference by itself.

| precision | threads | seconds | texts/s | vs fp32, same threads | recall@10 vs ONNX fp32 | recall@10 vs ST fp32 | peak MiB | host load1 |
|---|---|---|---|---|---|---|---|---|
| fp32 | 2 | 176.496 | 11.33 | 1.00x | 1.0000 | 0.9999 | 797.2 | 3.69–4.09 |
| int8 | 2 | 69.850 | 28.63 | 2.53x | 0.8721 | 0.8721 | 763.2 | 3.15–6.06 |
| fp32 | 6 | 135.447 | 14.77 | 1.00x | 1.0000 | 0.9999 | 1061.9 | 3.79–6.32 |
| int8 | 6 | 67.104 | 29.80 | 2.02x | 0.8721 | 0.8721 | 739.4 | 4.00–7.52 |

### Queue-connected parse → normalize/hash/skip → signatures → embed canonical

Seed42 sample of night2; ATS-style JSON-LD HTML rendered from public descriptions (SYNTHETIC HTML, not fetched historical pages). Prior hashes are prepared from equivalently rendered/parsed night1 pages, avoiding false changes caused by HTML text cleanup. The persisted full-night canonical map is shared by both modes; only changed/new canonical IDs reach embedding. Parsing and hashing still process every input. The timer spans all four stages and consumes every output; file reads, synthetic rendering, model/pool initialization and warm-up are excluded. This is end-to-end stage execution with warm resources, not fetch-to-persist latency. Startup is recorded separately.

| mode | pool / model threads | median s | range s | peak process-tree MiB | max live-process HWM MiB | parsed / signed / embedded | host load1 |
|---|---|---|---|---|---|---|---|
| completion | 8 / 2 | 9.295 | 8.394–15.811 | 1394.4 | 495.8 | 4096 / 376 / 210 | 3.38–4.87 |
| queued | 8 / 2 | 7.661 | 6.720–9.006 | 1411.4 | 513.0 | 4096 / 376 / 210 | 3.29–4.93 |
| completion_budget | 4 / 2 | 10.045 | 8.603–10.707 | 949.6 | 561.9 | 4096 / 376 / 210 | 3.91–4.99 |
| queued_budget | 4 / 2 | 7.166 | 5.772–8.809 | 991.0 | 533.8 | 4096 / 376 / 210 | 3.64–4.77 |

isolated: median completion/queue ratio 1.213x. Timing ranges overlap: no stable streaming benefit established. Configuration: 8 spawned pool processes, 2 embedding threads, int8, chunk128, queue capacity2.

budget: median completion/queue ratio 1.402x. Timing ranges overlap: no stable streaming benefit established. Configuration: 4 spawned pool processes, 2 embedding threads, int8, chunk128, queue capacity2.

The isolated setting uses five-pass probe-selected stage optima; the budget setting caps the sum of pool processes and embedding threads at exposed physical cores. Within each setting both modes have byte-identical ordered IDs, hashes, signatures and vectors across all runs. Full-subset warm-up primes every actual embedding batch shape and pool task path before timing. Process-tree RSS is sampled every20ms and sums RSS (shared pages can be counted twice). The individual-process column uses kernel /proc VmHWM for live processes, including setup. Raw ru_maxrss remains in JSON but can inherit pre-exec high-water marks and is not used for streaming memory comparisons. Inputs and sink outputs stay resident in both modes, so this does not demonstrate out-of-core source or sink memory savings. The LSH lookup/rebuild, canonical-map maintenance and downstream index persistence are outside this experiment.

### Limiter evidence, outside headline timers

Separate cProfile diagnostics on 100 real cached pages show BeautifulSoup DOM construction in bs4.builder._lxml.feed/start as its dominant cost; selectolax spends its time in the native parser and text-cleanup regexes. The 5,000-row hash diagnostic is dominated by the native Polars collect call, and the 200-text signature diagnostic by datasketch.update_batch/hashfunc.sha1_hash32 and shingle_set. These profiles include first-use imports and supply no headline throughput figures. Inference CPU-seconds show the configured native threads doing CPU work; six threads consume far more CPU time for sublinear wall-time savings. The exact hardware bottleneck and effects of clock/load variation were not isolated. Profile summaries are data/cache/part_a_round2/diagnostic_{bs4_100,sel_ld_100,native_hash_5000,signature_200}.txt; reproduce with --scaling-step diagnose --resume.

### 16M/night incremental compute — ESTIMATE

Empirical night2 changed/new fraction 0.096038; canonical among changed/new 0.583188. Together 0.056008 of all listings are embedded per night. This uses the measured joint status/canonical count, rather than assuming duplicates are distributed independently of changes. Selected settings: hash 6 threads; signatures 8 processes/chunk64; embedding threads {'fp32': 6, 'int8': 6}.

| variant | embedded/night ESTIMATE | hash h | signature h | embed h | selected compute h |
|---|---|---|---|---|---|
| earlier throttled ST batch64, all rows | 16,000,000 | 2.19 | 3.48 | 245.18 | 250.85 |
| current rerun fp32, all rows | 16,000,000 | 0.24 | 5.08 | 300.99 | 306.32 |
| best measured int8, all rows | 16,000,000 | 0.22 | 1.79 | 149.12 | 151.14 |
| incremental int8, changed/new canonical | 896,128 | 0.22 | 0.17 | 8.35 | 8.75 |
| incremental fp32, changed/new canonical | 896,128 | 0.22 | 0.17 | 16.86 | 17.25 |

All values are linear ESTIMATES on this 6-physical/12-logical-CPU WSL machine, with the measured length distribution, batch64 and 128-token cap. Rungs execute serially in the arithmetic; no additional streaming multiplier is assumed. Full rates include tokenization, inference, pooling and normalization. Hash rates come from 5,000 rows, signature rates from 2,000, and embedding rates from the full 2,000-row validation. These estimates exclude HTML fetching/parsing, storage and network I/O, cache assembly, model loading, persisted LSH updates/reclustering, representative invalidations, HNSW updates and drift in load or text length. Canonical changes can require reembedding additional representatives; no full incremental index-maintenance implementation is measured. No dollar cost is measured: this is CPU elapsed-time cost only, with no feasibility claim for 16M nightly capacity. The earlier ST baseline is historical and confounded by load; the current fp32/all-row and incremental fp32 rows provide stronger practical comparators.

## Earlier throttled measurements (retained)

Hardware: 12th Gen Intel(R) Core(TM) i5-1235U; 12 logical cores; 8.0 GB RAM; Linux 6.18.58.1-microsoft-standard-WSL2; shared host

UTC run: 2026-12-01T10:01:09Z. Process limit 3; model threads 2. Shared machine; timings are noisy.

Cheap operations: median of 3 runs. Full all-pairs, full-night signatures/clustering and model rungs: one measured run; model warm-up excluded. Model loading and disk reads excluded from rung rates but included in command wall time.

Night 1: 119,520; night 2: 125,607; real edits: 5,976; held-out new: 3,697; cosmetic reposts: 2,390. Seed 42. New listings are held out from the public CSV; edits and reposts are simulated, not observed historical events.

## HTML (1,763 pages)

Source: **real cached Common Crawl ATS HTML**; 41.3% have JobPosting JSON-LD. All parser rungs use the same bytes. Cache predates this run; its inherited urls.json lists source URLs but does not map each filename to a WARC coordinate. New fetches have manifest.jsonl. Fetch result: `{"note": "using cached pages; no fetch requested"}`.

| rung | processes | pages/s | vs bs4 1 process | all-field agreement vs bs4 |
|---|---|---|---|---|
| bs4 | 1 | 105.5 | 1.00x | 1.000 |
| bs4 | 3 | 162.8 | 1.54x | 1.000 |
| sel_ld | 1 | 496.8 | 4.71x | 0.999 |
| sel_ld | 3 | 1,624.7 | 15.40x | 0.999 |

BeautifulSoup uses lxml with JSON-LD first and text fallback; selectolax locates JSON-LD then json.loads, with its own text fallback. Agreement is a consistency check, not human-labelled extraction accuracy. Multiprocess includes pool startup and result IPC, excludes file reading.

## Normalize and hash (5,000 descriptions)

| rung | docs/s | speedup |
|---|---|---|
| loop + sha256 | 2,028.2 | 1.00x |
| loop + xxh64 | 2,469.9 | 1.22x |
| Polars normalization + Python xxh64 | 6,805.4 | 3.36x |
| Polars normalization + native hash | 7,098.3 | 3.50x |

Python/Polars normalization agreement 1.000; xxh64 values also checked identical. Native Polars hashes use a different algorithm, version 2.2.0; persist version metadata and invalidate on upgrades. Polars uses 1 native thread(s); Python rungs use one. Volatile posting/reference lines stripped; content dates preserved.

Night 2: {'changed': 5976, 'unchanged': 113544, 'new': 6087}; **90.40% skipped downstream**. Hash 13.556s + ID/hash join 0.026s. Real-edit detection 1.000000. Hashing is still required for every row; the nightly hash timer includes streaming Parquet reads.

## Dedup

5,000-row seeded sample, enriched with 250 known repost pairs. 128-permutation datasketch affine32 MinHash; 3-word shingles; normalized description only (no company/location blocking).

| exact baseline / signature work | seconds | note |
|---|---|---|
| Python exact all-pairs Jaccard (1,000 prefix rows) | 4.176 | 499,500 comparisons; prefix only |
| sparse exact Jaccard | 3.021 | all 5,000 rows, all pairs; stronger exact baseline |
| parallel MinHash signatures | 2.497 | add LSH time below |

Exact Python all-pairs at 16M: **297,262 hours ESTIMATE** from the 1,000-row prefix pair-count ratio; no such full run was attempted. Signature rates on identical up-to-2,000-text prefix: 1 process 1275.9/s vs 3 processes 1920.0/s.

| threshold | signature filter | true pairs | LSH pairs | precision | recall | known repost recall | signature+LSH s |
|---|---|---|---|---|---|---|---|
| 0.5 | False | 1656 | 1894 | 0.844 | 0.965 | 1.000 | 3.330 |
| 0.5 | True | 1656 | 1631 | 0.971 | 0.957 | 1.000 | 3.336 |
| 0.7 | False | 1260 | 1300 | 0.942 | 0.972 | 1.000 | 3.239 |
| 0.7 | True | 1260 | 1234 | 0.989 | 0.968 | 1.000 | 3.220 |
| 0.9 | False | 867 | 779 | 0.933 | 0.839 | 0.920 | 3.139 |
| 0.9 | True | 867 | 739 | 0.978 | 0.834 | 0.920 | 3.203 |

Full night 125,607: exact hash canonical 109,255, known-repost cluster recall 0.448, group time 0.009s (fingerprinting excluded). Full MinHash signatures 77.074s.

| threshold | canonical jobs | known repost cluster recall | largest cluster | LSH+cluster seconds |
|---|---|---|---|---|
| 0.5 | 78151 | 1.000 | 604 | 7.937 |
| 0.7 | 86727 | 1.000 | 604 | 4.453 |
| 0.9 | 95251 | 0.943 | 582 | 2.103 |

Default threshold 0.7. Full LSH verified connectivity is evaluated one band at a time to bound memory; no bucket-star shortcut. Connected components can bridge below-threshold pairs. Canonical = smallest job_id; mappings saved. Sample pair recall and full cluster recall are different metrics.

Incremental signatures: 12,063 changed/new rows, 8.734s including cache assembly vs full 77.074s. Cache assembly checked byte-identical against full night 2; unchanged cache initialized from equivalent night-2 text, then independently verified on 256 old-text rows. This is a timed cache-reuse simulation, not a separately timed full night-1 signature run. Full signatures+cluster 81.526s vs incremental hash+diff+signatures+full cluster 26.769s. This comparison excludes disk I/O, embedding, parsing and persisted LSH maintenance; it is not full end-to-end latency.

Known repost truth covers only synthetic reposts. Existing duplicates include multi-location advertisements; content-only dedup may merge distinct vacancies. Precision vs exact Jaccard measures lexical agreement, not business identity accuracy.

## Embeddings — BAAI/bge-small-en-v1.5

Embed UTC run: 2026-12-01T12:47:43Z. Same 2,000 seeded texts for every runtime/batch rung; truncation 128 tokens everywhere; 2 CPU threads. Input hash `bc1d3b40243021a3896deff58c47f0b8f57a1973e0538f4b5297b005d1d8dfad`. Single measured pass per costly model rung, after 32-text and measured-batch-shape warm-up. No instruction prefix. Additional ONNX fp32 batch-64 rung isolates runtime from batch size. Int8 uses pinned Xenova onnx/model_quantized.onnx; its parent fp32 graph is byte-identical to BAAI's export (SHA256 828e1496d7fabb79cfa4dcd84fa38625c0d3d21da474a00f08db0f559940cf35). FastEmbed's default Qdrant graph was fp16, not int8. ONNX CPU memory arenas disabled in both precisions, batch capped at 64 to bound memory. Models loaded once per runtime, loading excluded; rung timers include tokenization, inference, pooling and normalization; saving vectors is excluded. Actual inference input shapes are audited in JSON; tokenizer IDs match across all backends.

Verified measurements reused from UTC runs: `{"st": "2026-12-01T12:34:28Z", "fp32": "2026-12-01T12:34:28Z"}`. Their inputs and settings match this invocation.

| rung | texts | seconds | texts/s | vs batch 1 | cosine vs ST fp32 | recall@10 vs ST fp32 | 16M embed h ESTIMATE |
|---|---|---|---|---|---|---|---|
| st batch 1 | 2000 | 163.789 | 12.21 | 1.00x | 1.00000 | 1.000 | 363.98 |
| st batch 64 | 2000 | 110.329 | 18.13 | 1.48x | 1.00000 | 1.000 | 245.18 |
| fp32 batch 64 | 2000 | 124.066 | 16.12 | 1.32x | 1.00000 | 1.000 | 275.70 |
| int8 batch 64 | 2000 | 55.277 | 36.18 | 2.96x | 0.99649 | 0.872 | 122.84 |

| rung | retained / original texts | seconds | original listings/s | vs batch 1 | retained recall@10 | 16M embed h ESTIMATE |
|---|---|---|---|---|---|---|
| int8 batch 64, canonical only | 1392 / 2000 | 41.739 | 47.92 | 3.92x | 0.880 | 92.75 |

**Measured canonical-only rung:** retained fraction 0.6960. Retained-corpus recall@10 compares the same retained IDs in ST fp32 and int8; removed jobs are not in that quality corpus. Canonical embedding rates exclude hashing, signature and clustering cost. Full-rung recall uses 1,000 self-document queries, excludes self IDs explicitly, hnswlib cosine k=10, ef=200, seed 0, single-threaded insertion. Repeated fp32 index control recall 1.000. It measures neighbour stability, not matching relevance; ties/ANN approximation affect scores. Per-rung 16M hours are linear ESTIMATES of embedding compute only on this hardware, with the same length distribution and no I/O, model loading or contention changes; the canonical estimate assumes the measured retained fraction. They are not measured nightly capacity.

HNSW saved at data/canonical_hnsw.bin over a documented random subset of 2,000/86,727 canonical jobs; real job IDs as labels. Quantized embedding 58.301s; build 0.154s; query p50/p99 0.104/0.253 ms; recall@10 vs brute force 1.000 (includes self, ef=100). Worker peak RSS MB and cold setup times: `{"st": {"load_s": 7.231051437000133, "peak_rss_mb": 1170.9921875, "token_ids_sha256": "87a2ed0eb485e2673483ccfad0fd5cfe3e3298734bdfbbf22df557707b2e305f", "max_input_tokens": 128, "artifact": {"revision": null, "source": "BAAI/bge-small-en-v1.5"}, "tokenization_audit_s": 2.472579051001958}, "fp32": {"load_s": 0.495122727999842, "peak_rss_mb": 1170.9921875, "token_ids_sha256": "87a2ed0eb485e2673483ccfad0fd5cfe3e3298734bdfbbf22df557707b2e305f", "max_input_tokens": 128, "artifact": {"source": "BAAI/bge-small-en-v1.5", "model_file": "/home/abhay/Coding/Personal/job-pipeline/data/fe_cache/models--BAAI--bge-small-en-v1.5/snapshots/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a/onnx/model.onnx", "sha256": "828e1496d7fabb79cfa4dcd84fa38625c0d3d21da474a00f08db0f559940cf35", "bytes": 133093490, "providers": ["CPUExecutionProvider"]}, "tokenization_audit_s": 3.154940242999146}, "int8": {"load_s": 0.5759338130010292, "peak_rss_mb": 1106.16015625, "token_ids_sha256": "87a2ed0eb485e2673483ccfad0fd5cfe3e3298734bdfbbf22df557707b2e305f", "max_input_tokens": 128, "artifact": {"source": "Xenova/bge-small-en-v1.5", "model_file": "/home/abhay/Coding/Personal/job-pipeline/data/fe_cache/models--Xenova--bge-small-en-v1.5/snapshots/ea104dacec62c0de699686887e3f920caeb4f3e3/onnx/model_quantized.onnx", "sha256": "6c9c6101a956d62dfb5e7190c538226c0c5bb9cb27b651234b6df063ee7dbfe4", "bytes": 34014426, "providers": ["CPUExecutionProvider"]}, "tokenization_audit_s": 3.209624013998109}}`.

## 16M/night — ESTIMATE

ESTIMATE of selected compute only, not end-to-end capacity. Linear compute scaling from measured subsets at 128 tokens, same hardware and process/thread limits. Canonical fraction of all sampled rows assumed for changed/new rows. Excludes HTML fetch/parse, storage, cache read/write, LSH index rebuild/query, cluster invalidation, HNSW updates, model loads and contention changes; LSH memory at 16M has not been demonstrated. No feasibility claim.

Changed/new fraction 0.0960; canonical fraction 0.6960.

| pipeline | hash h | signatures h | embed h | selected compute h |
|---|---|---|---|---|
| batch1 reference | 2.19 | 3.48 | 363.98 | 369.65 |
| batched baseline | 2.19 | 3.48 | 245.18 | 250.85 |
| incremental optimized | 0.63 | 0.22 | 8.91 | 9.76 |

Batch 1 is the requested reference rung. The batch-64 baseline is a practical comparator; batching, quantization and incremental processing have separate measured effects above. Estimates do not establish that one machine can process 16M listings within a night.

Whole-command wall time 1.7s. Parent peak RSS 107.0 MB. Stage timings: `{"ingest": 57.72499175399935, "parse": 118.09614997999961, "hash": 90.79601615899992, "dedup": 131.33066654499999, "embed": 1714.1999855180002, "scaling": 2044.1181241959966}`.
