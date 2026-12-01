# Part B report

Evaluation date: 2026-12-01. Seeded LLM test subset: 45/150 (seed=20261201). Complete paired test listings: 45/45. Cached-only LLM mode: False.

**Budgeted seeded test subset.** Baseline + Tier 3 were run on a seeded subset of n=45/150 test listings (seed=20261201) to stay under the ~180k gpt-oss-20b token budget shared with Part C. Val threshold tuning still used all n=150 listings.

## Files

- extract/schema.py: field enums, decisions, salary validation, evidence enforcement, and dealbreaker filter.
- extract/rules.py: text-only regex and lexicon extraction.
- extract/gliner_tier.py: float32 GLiNER2 CPU classifications and spans, cached per model and input.
- extract/llm_tier.py: field-focused and trimmed selective extraction, full-text all-fields baseline, strict JSON, disk cache, and rate-limit handling.
- extract/cascade.py: val-only per-field threshold calibration and batched escalation.
- eval/labels/consensus.py: partial/malformed vote validation, consensus, evidence, pairwise Cohen and Fleiss kappa.
- eval/labels/{gold.jsonl,disagreements.jsonl,consensus_report.json}: regenerated label outputs and input hashes.
- eval/eval_fields.py and tests/test_extract.py: evaluation command and focused verification.
- results/part_b.md, part_b.json, part_b_accuracy_tiers.png: full tables, machine-readable results, and chart.
- results/part_b_predictions.jsonl and part_b_large_predictions.jsonl: auditable per-listing predictions and usage.
- results/part_b_run.log, part_b_cpu_probe.json, part_b_review.md, part_b_environment.json: run evidence, CPU probe, review, and installed versions.

## Exact reproduction commands

```sh
cd /home/abhay/Coding/Personal/job-pipeline
.venv/bin/python -m pytest tests/test_extract.py -q
.venv/bin/ruff check extract/ eval/eval_fields.py eval/labels/consensus.py tests/test_extract.py
wc -l eval/labels/raw/agent2_00.jsonl
.venv/bin/python -m eval.labels.consensus
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 .venv/bin/python -m eval.eval_fields --test-n 45 --large 1000 --t3-cap-large 5 --max-new-tokens 50000
```

Model assets must be present or downloadable. GROQ_API_KEY is loaded from .env without printing it. Successful cached calls reuse their original token counts and inference durations. Reruns do not remeasure those model calls.

## Paired test results

Hidden-field metrics mean agreement with 3-model consensus labels. Platform fields use noisy column proxies. Wilson intervals describe agreement and non-unknown precision. Macro-F1 intervals use a seeded percentile bootstrap. on_call and relocation_required are marked low-confidence due to rare positives (~12 and ~9 in 300-listing gold).

All-fields gpt-oss-20b baseline:

| Field | n | Agreement/match (Wilson 95%) | Macro-F1 (bootstrap 95%) | Non-unknown precision (Wilson 95%); n | Unknown rate |
|---|---:|---|---|---|---:|
| work_mode | 45 | 0.511 (0.370–0.650) | 0.413 (0.198–0.536) | 0.920 (0.750–0.978); 25 | 0.444 |
| people_management | 45 | 0.400 (0.270–0.545) | 0.413 (0.337–0.486) | 0.900 (0.699–0.972); 20 | 0.556 |
| on_call (low-conf) | 45 | 0.978 (0.884–0.996) | 0.663 (0.650–1.000) | 1.000 (0.510–1.000); 4 | 0.911 |
| travel_required | 45 | 0.756 (0.613–0.858) | 0.507 (0.410–0.861) | 0.824 (0.590–0.938); 17 | 0.622 |
| relocation_required (low-conf) | 45 | 1.000 (0.921–1.000) | 1.000 (1.000–1.000) | 1.000 (0.342–1.000); 2 | 0.956 |
| customer_facing | 45 | 0.867 (0.738–0.937) | 0.855 (0.723–0.953) | 0.963 (0.817–0.993); 27 | 0.400 |
| seniority | 33 | 0.303 (0.174–0.473) | 0.250 (0.102–0.380) | 0.455 (0.269–0.653); 22 | 0.333 |
| salary_range | 12 | 0.333 (0.138–0.609) | 0.308 (0.111–0.444) | 1.000 (0.510–1.000); 4 | 0.667 |

Cascade:

| Field | n | Agreement/match (Wilson 95%) | Macro-F1 (bootstrap 95%) | Non-unknown precision (Wilson 95%); n | Unknown rate |
|---|---:|---|---|---|---:|
| work_mode | 45 | 0.378 (0.251–0.524) | 0.342 (0.152–0.463) | 0.850 (0.640–0.948); 20 | 0.556 |
| people_management | 45 | 0.889 (0.765–0.952) | 0.617 (0.549–0.662) | 0.952 (0.842–0.987); 42 | 0.067 |
| on_call (low-conf) | 45 | 1.000 (0.921–1.000) | 1.000 (1.000–1.000) | 1.000 (0.566–1.000); 5 | 0.889 |
| travel_required | 45 | 0.844 (0.712–0.923) | 0.891 (0.751–0.953) | 0.941 (0.730–0.990); 17 | 0.622 |
| relocation_required (low-conf) | 45 | 0.978 (0.884–0.996) | 0.828 (0.489–1.000) | 1.000 (0.207–1.000); 1 | 0.978 |
| customer_facing | 45 | 0.867 (0.738–0.937) | 0.855 (0.731–0.952) | 0.963 (0.817–0.993); 27 | 0.400 |
| seniority | 33 | 0.364 (0.222–0.534) | 0.322 (0.138–0.436) | 0.600 (0.387–0.781); 20 | 0.394 |
| salary_range | 12 | 0.417 (0.193–0.680) | 0.385 (0.125–0.556) | 1.000 (0.566–1.000); 5 | 0.583 |

## Rare positive-class metrics (`on_call`, `relocation_required` — low confidence)

| System | Field (low-confidence) | TP / Pred yes | Gold yes n | Pos precision (Wilson 95%) | Pos recall (Wilson 95%) |
|---|---|---:|---:|---|---|
| Baseline (paired) | on_call (low-conf) | 4 / 4 | 4 | 1.000 (0.510–1.000) | 1.000 (0.510–1.000) |
| Baseline (paired) | relocation_required (low-conf) | 2 / 2 | 2 | 1.000 (0.342–1.000) | 1.000 (0.342–1.000) |
| Cascade (paired) | on_call (low-conf) | 4 / 4 | 4 | 1.000 (0.510–1.000) | 1.000 (0.510–1.000) |
| Cascade (paired) | relocation_required (low-conf) | 1 / 1 | 2 | 1.000 (0.207–1.000) | 0.500 (0.095–0.905) |
| Cheap T1+T2 only (full test n=150) | on_call (low-conf) | 6 / 6 | 7 | 1.000 (0.610–1.000) | 0.857 (0.487–0.974) |
| Cheap T1+T2 only (full test n=150) | relocation_required (low-conf) | 0 / 0 | 4 | n/a (n/a) | 0.000 (0.000–0.490) |

## Tokens and estimated list-price cost

| System | Paired n | Prompt tokens/listing | Completion tokens/listing | Estimated USD/1M listings |
|---|---:|---:|---:|---:|
| baseline | 45 | 1445.0 | 304.2 | 355.17 |
| cascade | 45 | 793.9 | 177.0 | 198.69 |

Measured gpt-oss-20b tokens used: test baseline=78,715, test T3=43,692, large T3=3,942, grand total=126,349. Rates checked 2026-12-01: [Groq official model pricing](https://console.groq.com/docs/model/openai/gpt-oss-20b), $0.17/1M input and $0.36/1M output tokens. groq.com/pricing redirected to the homepage. Costs are estimates from measured tokens, exclude CPU and hosting, and assume no prompt-cache discount.

## Labels, routing, and resource use

| Hidden field | Gold n | Available voter counts | Fleiss kappa |
|---|---:|---|---:|
| people_management | 297 | {3: 296, 2: 1} | 0.875 |
| on_call | 300 | {3: 300} | 0.956 |
| travel_required | 300 | {3: 300} | 0.882 |
| relocation_required | 300 | {3: 300} | 0.924 |
| customer_facing | 300 | {3: 300} | 0.860 |

Field decisions reaching T3: 46.4%; listings needing any call: 97.8%; successful cascade calls: 97.8%. New uncached tokens used in this run: 45,273.


## Validation: negative-evidence rules (<=3% miss-rate gate on val n=150)

| Field | No-trigger val n | Gold non-unknown misses | Miss rate | Enabled in T1 |
|---|---:|---:|---:|---|
| work_mode | 101 / 150 | 4 | 3.96% | False |
| people_management | 96 / 150 | 92 | 95.83% | False |
| on_call | 139 / 150 | 0 | 0.00% | True |
| travel_required | 81 / 150 | 1 | 1.23% | True |
| relocation_required | 136 / 150 | 1 | 0.74% | True |
| customer_facing | 15 / 150 | 1 | 6.67% | False |
| seniority | 26 / 150 | 22 | 84.62% | False |
| salary_range | 60 / 150 | 12 | 20.00% | False |

## Validation: field-focused T3 input vs trim(text, 3500)

Full val escalated listings (n=150): avg chars `2872.6` (trim) -> `1726.8` (focus, -39.9%); fallbacks=1. Hidden-field gold evidence recall on escalated fields: `38/44` (trim) vs `42/44` (focus).
Paired val LLM check (n=10 listings, 21 labelled escalated decisions): prompt tokens/listing `947.9` (trim) -> `802.7` (focus); val agreement `0.333` (trim) vs `0.333` (focus).

## Round 1 / Round 2 / Round 3 comparison

| Metric | Round 1 (trim) | Round 2 (narrow focus) | Round 3 (per-field focus + 400 fix) |
|---|---:|---:|---:|
| Paired n | 44/45 | 43/45 | 45/45 |
| Cascade cost/1M (USD) | 222.246 | 183.593 | 198.689 |
| Baseline cost/1M (USD) | 356.252 | 357.717 | 355.170 |
| Cascade prompt tokens/listing | 953.6 | 722.4 | 793.9 |
| Overall T3 field rate | 46.9% | 46.4% | 46.4% |
| Listings with any LLM call | 97.8% | 97.8% | 97.8% |

| Field | T3 rate (R1 / R2 / R3) | Agreement with Wilson 95% CI (R1 / R2 / R3) | Non-unknown precision with Wilson 95% CI; n (R1 / R2 / R3) |
|---|---:|---|---|
| work_mode | 75.6% / 75.6% / 75.6% | 0.455 (0.317–0.599) / 0.326 (0.205–0.475) / 0.378 (0.251–0.524) | 0.870 (0.679–0.955); 23 / 0.824 (0.590–0.938); 17 / 0.850 (0.640–0.948); 20 |
| people_management | 28.9% / 28.9% / 28.9% | 0.864 (0.733–0.936) / 0.930 (0.814–0.976) / 0.889 (0.765–0.952) | 0.950 (0.835–0.986); 40 / 0.952 (0.842–0.987); 42 / 0.952 (0.842–0.987); 42 |
| on_call | 2.2% / 0.0% / 0.0% | 1.000 (0.920–1.000) / 1.000 (0.918–1.000) / 1.000 (0.921–1.000) | 1.000 (0.566–1.000); 5 / 1.000 (0.566–1.000); 5 / 1.000 (0.566–1.000); 5 |
| travel_required | 35.6% / 35.6% / 35.6% | 0.818 (0.680–0.905) / 0.791 (0.648–0.886) / 0.844 (0.712–0.923) | 0.938 (0.717–0.989); 16 / 0.882 (0.657–0.967); 17 / 0.941 (0.730–0.990); 17 |
| relocation_required | 6.7% / 6.7% / 6.7% | 0.955 (0.849–0.987) / 0.953 (0.845–0.987) / 0.978 (0.884–0.996) | n/a (n/a); 0 / n/a (n/a); 0 / 1.000 (0.207–1.000); 1 |
| customer_facing | 71.1% / 68.9% / 68.9% | 0.818 (0.680–0.905) / 0.884 (0.755–0.949) / 0.867 (0.738–0.937) | 0.958 (0.798–0.993); 24 / 0.963 (0.817–0.993); 27 / 0.963 (0.817–0.993); 27 |
| seniority | 77.8% / 75.6% / 75.6% | 0.406 (0.255–0.577) / 0.323 (0.186–0.499) / 0.364 (0.222–0.534) | 0.650 (0.433–0.819); 20 / 0.588 (0.360–0.784); 17 / 0.600 (0.387–0.781); 20 |
| salary_range | 77.8% / 80.0% / 80.0% | 0.250 (0.089–0.532) / 0.500 (0.254–0.746) / 0.417 (0.193–0.680) | 0.750 (0.301–0.954); 4 / 1.000 (0.610–1.000); 6 / 1.000 (0.566–1.000); 5 |

## Round 0 vs Current (cumulative improvement pass)

Paired n: before=41, after=45. Overall T3 field escalation rate (incl. unresolved): 81.7% -> 46.4% (T1+T2 resolved: 18.3% -> 53.6%). Listings needing any T3 call: 100.0% -> 97.8%. Estimated cascade USD/1M listings on completed pairs: 296.141 -> 198.689 (baseline: 356.607 -> 355.170).

| Field | Escalated to T3 % (Before -> After) | Paired agreement (Before -> After) | Paired non-unknown precision; n (Before -> After) | Full test (n=150) cheap T1+T2 agreement | Full test cheap precision; n |
|---|---:|---:|---:|---:|---:|
| work_mode | 93.3% -> 75.6% | 0.415 -> 0.378 | 0.895 (19) -> 0.850 (20) | 0.073 -> 0.200 | 1.000 (11) -> 0.857 (35) |
| people_management | 100.0% -> 28.9% | 0.463 -> 0.889 | 0.950 (20) -> 0.952 (42) | 0.000 -> 0.604 | n/a (0) -> 0.918 (98) |
| on_call | 2.2% -> 0.0% | 1.000 -> 1.000 | 1.000 (5) -> 1.000 (5) | 0.987 -> 0.993 | 1.000 (8) -> 1.000 (8) |
| travel_required | 80.0% -> 35.6% | 0.780 -> 0.844 | 0.882 (17) -> 0.941 (17) | 0.227 -> 0.673 | 0.966 (29) -> 0.938 (32) |
| relocation_required | 86.7% -> 6.7% | 0.927 -> 0.978 | 0.333 (3) -> 1.000 (1) | 0.140 -> 0.893 | n/a (0) -> n/a (0) |
| customer_facing | 93.3% -> 68.9% | 0.854 -> 0.867 | 1.000 (24) -> 0.963 (27) | 0.120 -> 0.320 | 0.875 (16) -> 0.889 (45) |
| seniority | 100.0% -> 75.6% | 0.276 -> 0.364 | 0.500 (16) -> 0.600 (20) | 0.000 -> 0.354 | n/a (0) -> 0.889 (45) |
| salary_range | 97.8% -> 80.0% | 0.333 -> 0.417 | 1.000 (4) -> 1.000 (5) | 0.104 -> 0.479 | 0.833 (6) -> 0.920 (25) |

Original inference median seconds:

```json
{
  "t1_rules": 0.014898912499120343,
  "t2_gliner2_cpu": 7.711712002754211,
  "t3_llm_when_called": 0.6920671734987991,
  "baseline_llm": 0.7922925689999829,
  "t2_by_recorded_cpu_threads": {
    "2": {
      "n": 117,
      "median_s": 8.361336946487427
    },
    "4": {
      "n": 33,
      "median_s": 5.345726013183594
    }
  }
}
```

Evaluation wall time: 327.2 seconds. Peak process RSS: 83.0 MiB. The shared machine and cached inference durations prevent a controlled end-to-end speedup claim.

## Uniform other-listing holdout (n=1000)

T3 logical listing-attempt cap: 5; attempts: 5; successful calls: 5; T3 tokens: 3,942; unresolved fields: 71.4%.

| Field | n | Agreement/match (Wilson 95%) | Macro-F1 (bootstrap 95%) | Non-unknown precision (Wilson 95%); n | Unknown rate |
|---|---:|---|---|---|---:|
| work_mode | 1000 | 0.217 (0.193–0.244) | 0.268 (0.237–0.418) | 0.893 (0.848–0.926); 243 | 0.757 |
| seniority | 772 | 0.255 (0.226–0.287) | 0.390 (0.343–0.500) | 0.831 (0.778–0.874); 237 | 0.693 |
| salary_range | 301 | 0.518 (0.462–0.574) | 0.464 (0.414–0.510) | 0.796 (0.734–0.846); 196 | 0.349 |

Rules-only and GLiNER-only tables are in part_b.md. No all-LLM baseline was run on this holdout; these are diagnostic scores.

## Orchestration and cache state

The CPU-only worker visited 300 sample and 1000 other listings, with zero LLM calls. Measured worker wall time=2575.7s; peak RSS=2101.0 MiB. It reused earlier completed sample responses. The final command reused the resulting caches and added the remaining API calls. Final command wall time and RSS describe this warm-cache process, not a cold full-system run. Per-tier latencies remain original recorded inference durations.

## Caveats and failures

- Every retained non-unknown extraction has an exact evidence substring of at most 200 characters. Literal faithfulness does not establish semantic support.
- Unknown dealbreakers never pass passes_dealbreaker(). Model-predicted unknown can agree with an unknown label; unavailable/capped calls are scored as failures.
- `on_call` and `relocation_required` have only 12 and 9 positives in 300-listing gold (and even fewer in the test subset); both are marked low-confidence with positive-class precision/recall reported separately.
- Work mode is remote-flag agreement, not four-way ground truth. Missing remote flags do not prove onsite. formatted_work_type describes employment type.
- Salary scoring checks available bounds within 1%, currency, and period. Missing platform salary and seniority labels are excluded independently of predictions.
- The 300 contain keyword enrichment. Consensus is model agreement, not human-verified truth. Small accepted validation counts do not certify a 0.95 precision lower bound.
- GLiNER sees a 3000-character prefix with max_len=512; T3 uses per-field focused context (requirements/qualifications/experience/location sections + cues when work_mode or seniority is unresolved; tight trigger windows otherwise; falling back to trim(3500)). Late facts without triggers or matching sections can be missed.
- Dynamic int8 GLiNER inference was attempted before a tool-runtime failure and never verified. The final implementation uses the verified float32 CPU path.
- A four-thread eight-field pass reached 2,169,300 KiB peak RSS; a two-thread pass still reached 2,164,772 KiB. These are about 2.06–2.07 GiB, slightly above 2 GiB. A strict 2 GiB cap was not achieved. Eight-field misses use two threads; the smaller platform pass uses four. Historical cache timings retain their original settings.
- The initial independent review completed. A follow-up resume failed and a fresh follow-up timed out without a final report. Accepted findings have focused regression checks; no clean follow-up review is claimed.
- No dependencies, README, lockfiles, labeller inputs, or other parts were changed. No commit was created.

LLM failures on test: [].
LLM failures on the holdout: [].

## Round 3 decision and diagnostics

- **Verdict: Round 3 accepted as final.** Round 3 resolves both HTTP-400 `json_validate_failed` errors via a temperature-0.2 / `json_object` fallback (`45/45` complete paired listings vs `43/45` in Round 2), recovers `work_mode` (`0.326 -> 0.378`, precision `0.824 -> 0.850`) and `seniority` (`0.323 -> 0.364`, beating baseline `0.303`), and improves `travel_required` (`0.791 -> 0.844`) and `relocation_required` (`0.953 -> 0.978`), while keeping 69% of Round 2's prompt-token reduction (`953.6 -> 722.4 -> 793.9` prompt tokens/listing; `$198.69/1M` vs `$355.17/1M` baseline and `$222.25/1M` Round 1). Note `people_management` (`0.930 -> 0.889`), `customer_facing` (`0.884 -> 0.867`), and `salary_range` (`0.500 -> 0.417`, n=12) shifted slightly on the newly paired / modified prompts while keeping `0.952–1.000` non-unknown precision.
- **VAL-only selection (before test):** On `val` n=16 listings (`25,449` new tokens across the `n=10` and `n=16` VAL checks), Round 3 reduced prompt tokens `920.9 -> 752.7` (`-18.3%`), kept overall VAL agreement equal to `trim` (`0.368` vs `0.368`, n=38 labelled decisions), and raised `work_mode` agreement `4/13 (0.308) -> 6/13 (0.462)` (`seniority`: `2/11 -> 1/11`).
- **Work-mode label mapping check:** Verified `cascade.is_correct` and `eval_fields.score` map both `hybrid` and `onsite` to `not_marked_remote` (while `unknown` never matches); no metric or mapping bug was found—the Round 2 drop was caused by lost context increasing `unknown_rate` (`0.477 -> 0.605`, recovered to `0.556` in Round 3).

Verification:

```json
{
  "pytest": "105 passed in 0.64s (tests/test_extract.py)",
  "ruff": "All checks passed (extract/ eval/eval_fields.py eval/labels/consensus.py tests/test_extract.py)",
  "eval_fields_exit_code": 0,
  "llm_errors_test": [],
  "llm_errors_large": []
}
```

[Full results and failure examples](part_b.md). [Raw result JSON](part_b.json).
