Not fully accepted. I found 6 defects, and the memory limit is unverified. I read the in-scope files and ran two read-only checks with `.venv/bin/python`. I changed no files. I did not read `.env`. `results/part_b.json` doesn't exist, so there's no end-to-end run to check.

**Defects**

1. **High — unknown dealbreakers still count as correct, and nothing enforces otherwise.**
   - `extract/cascade.py:66-72`: only `work_mode` treats `unknown` as wrong. For `on_call`, `travel_required`, `relocation_required` and `people_management`, `is_correct(f,"unknown","unknown")` returns True. I confirmed this for all of them.
   - `extract/cascade.py:97-99`: `tune` uses that rule to pick `t2_unk`. The base rate of gold `unknown` is already 0.95 for `on_call` (284/299) and 0.97 for `relocation_required` (291/300), per `eval/labels/consensus_report.json`. So the 0.95 precision target is met at the lowest grid value, and T2 "unknown" is accepted for most listings without an LLM call.
   - `extract/cascade.py:100`: `dealbreaker_unknown_is_pass=False` is a hard-coded constant that nothing reads.
   - `extract/cascade.py:122-123` and `eval/eval_fields.py:75`: failed or capped LLM calls become `unknown` with tier `none`, and `score` counts them as agreement whenever gold is `unknown`.
   - The report text at `eval/eval_fields.py:367` says unknown dealbreakers "never pass a candidate filter", and no code backs that claim. An all-`unknown` predictor scores 0.9498 agreement on `on_call`. No test covers this.

2. **Medium — the macro-F1 bootstrap CI is biased low.** `eval/eval_fields.py:102-106` averages over every class seen in the full sample, so a class absent from a resample counts as F1=0. A perfect salary predictor has point F1 1.0 but a bootstrap CI of [0.55, 0.75]. A perfect `on_call` predictor gets [0.667, 1.0]. These CIs don't contain the point estimate, so the reported uncertainty is wrong. `test_salary_scoring_denominator_independent_of_prediction` only checks that lower < upper.

3. **Medium — a single non-429 4xx disables the LLM for the rest of the run.** `extract/llm_tier.py:159-160` sets `_state["unavailable"]` for any such error, including 400 and 413. A single oversized prompt, or a Groq strict-JSON `failed_generation` 400, makes every later uncached baseline and cascade call fail. The paired set `both` (`eval/eval_fields.py:233`) then shrinks silently. The only trace is `llm_errors`.

4. **Medium — the cascade and baseline are not compared with paired uncertainty.**
   - `eval/eval_fields.py:241-242`: `cascade_by_stratum` scores all of `test`, while `baseline_by_stratum` scores only `both`. The denominators differ whenever any pair is incomplete.
   - `eval/eval_fields.py:183-189`: `token_cost` reports means only, with no interval or standard error.
   - There is no paired difference test or CI for cascade versus baseline accuracy. The two sets of Wilson intervals are computed independently, even though the data are paired.

5. **Low — rate-limit retries and the disk cache have no tests.** `extract/llm_tier.py:106-176` handles 429 and 5xx retries, the daily-quota breaker, header-driven waits and the cache. Nothing in `tests/test_extract.py` calls `call`. The only LLM-related test monkeypatches `extract` (line 189).

6. **Low — memory limit is unverified and has little margin.**
   - `results/part_b_precompute.log` shows 1,897,452 KiB RSS, about 1.94e9 bytes, before the full evaluation adds the 1000-listing reservoir, bootstrap and matplotlib.
   - No `peak_rss_kib` has been recorded, because `part_b.json` was never produced.
   - The 2 GB claim is therefore untested for `eval.eval_fields`.

**Checked and fine**
- Enum membership, exact substring, and the ≤200-character evidence limit are enforced.
- `route` and `tune` apply the same `_ok` and `dropped` handling.
- Thresholds are tuned on the val split only.
- Consensus handles partial votes, malformed lines and conflicting duplicates.
- Salary and platform denominators don't depend on the prediction.
- The cost formula and the reservoir sampling are correct.

## Resolution and follow-up status

The findings above describe the earlier implementation, not the final state.

1. Clarified extraction agreement versus eligibility. A model-predicted unknown can agree with an unknown consensus label. `passes_dealbreaker()` rejects unknown and unverified values, with a direct test. Accepted the separate failure-scoring issue: `tier=none` now scores as failure even for an unknown gold label; its sentinel contributes an error to macro-F1.
2. Fixed the macro-F1 bootstrap to average classes present in each resample. Tests prove perfect rare-class and structured-salary predictions retain an interval of [1, 1].
3. Restricted the permanent HTTP breaker to 401/403/404 and daily quota errors. A 400 recovery test proves a later listing can succeed.
4. Matched stratum denominators to completed pairs. Added seeded paired agreement deltas and token/cost intervals.
5. Added request-level tests for 429 retry headers, response/error caching, daily-quota circuit breaking, and per-request 400 recovery.
6. Removed unverified dynamic int8. A real float32 CPU smoke test completed at 1,987,560 KiB peak RSS. The complete evaluation records its own RSS; final artifact validation remains pending until it finishes.

Verification after these changes: 42 focused tests passed; Ruff clean.
A follow-up review resume failed because the CLI could not find its prior session. A fresh read-only follow-up timed out after 300 seconds without a final message. Neither supplied a clean-review claim. The original independent review was completed, and accepted findings were reproduced and addressed locally.
