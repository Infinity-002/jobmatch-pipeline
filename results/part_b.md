# Part B — hidden-field extraction cascade

Run date: 2026-12-01. Val n=150; full test n=150; Seeded LLM test subset: n=45/150 (seed=20261201). complete paired baseline/cascade n=45/45. Cached-only LLM mode: False.

**Budgeted test subset.** To stay within the shared ~180k gpt-oss-20b token budget, baseline and Tier 3 were evaluated on a seeded subset of n=45 listings (seed=20261201) out of the 150-listing test split. Threshold tuning still used all n=150 val listings, and cheap-tier diagnostics cover all 300/150 listings.

All inputs are public job listings. This is a general portfolio system; no claim concerns a company's internal systems.

## Labels and evaluation limits

**Hidden fields are reported as "agreement with 3-model consensus labels", not accuracy.** The intended voters are agent1, agent2 and agent3. Available voters: agent3, agent1, agent2; listings read per voter: {'agent3': 300, 'agent1': 300, 'agent2': 300}; every field valid for all voters: False. Two-of-three agrees; when fewer valid votes are available for a listing/field, all available votes must agree. Single-voter labels are retained with explicit counts; this run must not be described as an independent three-model ground truth. Malformed lines and invalid fields abstain; disagreements and missing votes are saved for human review. The guide permits empty evidence for IC labels; extractors require a nonempty quote.

Platform proxies: remote_allowed=1 maps to remote, all other values to not_marked_remote (absence is NOT evidence of onsite). Hybrid/onsite predictions map to not_marked_remote; unknown never counts as a work-mode match. Full four-way work-mode accuracy cannot be measured from these columns. formatted_work_type is employment type (Full-time/Part-time/etc.), so it supplies no work-location truth. Seniority maps Internship/Entry level/Associate/Mid-Senior level/Director+Executive to intern/junior/mid/senior/lead; missing values are excluded. Salary requires each available min/max bound to match within 1%, plus currency and pay_period. A lone med_salary is a point range; missing salary labels are excluded independent of prediction. Salary macro-F1 uses canonical structured-value classes, so this sparse metric is sensitive to unique ranges. Wilson intervals describe Bernoulli match rates and non-unknown precision. Macro-F1 uses a seeded 500-resample percentile bootstrap over the classes present in each resample; Wilson intervals do not apply to F1. Bootstrap intervals cover only the observed cohort/classes and can collapse to [1,1] for perfect predictions; they do not establish population certainty.

Sample is 150 random + 150 keyword-enriched, split 150/150. Aggregate rates are not population estimates. Stratum-specific metrics are in JSON. The other 1000 are a uniform seeded reservoir excluding the 300, with full source text retained. Labelled sample descriptions were already capped at 6000 chars.

## Paired comparison on the same completed test listings

All-fields gpt-oss-20b baseline (full available listing text):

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

## Cascade across the evaluated test cohort (n=45)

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

Failed/capped calls yield unresolved unknown, counted as failures even when the label is unknown. Model-predicted unknown can agree with an unknown label. The passes_dealbreaker helper rejects unknown and unverified decisions regardless of the allowed-value set. Known precision excludes unknowns; agreement includes them where a valid label exists. No test labels tune thresholds.

## Rare positive-class metrics (`on_call` and `relocation_required` — low confidence)

In the 300-listing gold labels, `on_call` has only 12 `yes` positives and `relocation_required` has only 9 `yes` positives (~95–97% are `unknown`). Because majority-class agreement can exceed 95% even with weak positive recall, both fields are marked **low-confidence** and reported below on the positive (`yes`) class.

| System | Field (low-confidence) | TP / Pred yes | Gold yes n | Pos precision (Wilson 95%) | Pos recall (Wilson 95%) |
|---|---|---:|---:|---|---|
| Baseline (paired) | on_call (low-conf) | 4 / 4 | 4 | 1.000 (0.510–1.000) | 1.000 (0.510–1.000) |
| Baseline (paired) | relocation_required (low-conf) | 2 / 2 | 2 | 1.000 (0.342–1.000) | 1.000 (0.342–1.000) |
| Cascade (paired) | on_call (low-conf) | 4 / 4 | 4 | 1.000 (0.510–1.000) | 1.000 (0.510–1.000) |
| Cascade (paired) | relocation_required (low-conf) | 1 / 1 | 2 | 1.000 (0.207–1.000) | 0.500 (0.095–0.905) |
| Cheap T1+T2 only (full test n=150) | on_call (low-conf) | 6 / 6 | 7 | 1.000 (0.610–1.000) | 0.857 (0.487–0.974) |
| Cheap T1+T2 only (full test n=150) | relocation_required (low-conf) | 0 / 0 | 4 | n/a (n/a) | 0.000 (0.000–0.490) |

## Tier mix and LLM routing

No usable structured fields/JSON-LD; bypassed. Platform columns are evaluation labels only.

T1 regex/lexicons cover explicit phrases plus conservative IC and full-text absence-unknown rules (for on_call, travel_required, relocation_required; salary_range stays disabled due to >3% val miss rate). T2 uses fastino/gliner2-base-v1 on CPU (2 Torch threads for all eight fields, 4 for the three platform fields), classification plus evidence spans, a 3000-character prefix and max_len=512, with 5-fold OOF-checked Platt/isotonic calibration on val where it improves coverage at target precision. Facts later in a listing can be missed; missing evidence is rejected. T2 is run on every listing for calibration/diagnostics; its CPU latency must be included in any throughput estimate. T3 batches only unresolved fields using a per-field input policy: when work_mode or seniority is unresolved it sends title + opening/location context + requirements/qualifications/experience/location sections + work-mode/seniority cue windows, and tight trigger windows for other fields (falling back to trim(3500) if nothing matches). Both systems use the same extraction definitions, strict JSON schema (with temperature/json_object fallback on json_validate_failed), and disk cache.

| Field | T0 % | T1 % | T2 % | T3 % | Unresolved % |
|---|---:|---:|---:|---:|---:|
| work_mode | 0.0 | 24.4 | 0.0 | 75.6 | 0.0 |
| people_management | 0.0 | 71.1 | 0.0 | 28.9 | 0.0 |
| on_call | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 |
| travel_required | 0.0 | 64.4 | 0.0 | 35.6 | 0.0 |
| relocation_required | 0.0 | 93.3 | 0.0 | 6.7 | 0.0 |
| customer_facing | 0.0 | 26.7 | 4.4 | 68.9 | 0.0 |
| seniority | 0.0 | 24.4 | 0.0 | 75.6 | 0.0 |
| salary_range | 0.0 | 20.0 | 0.0 | 80.0 | 0.0 |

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

Field decisions reaching T3: 46.4%. Listings needing a call: 97.8%; successful calls: 97.8%. Baseline completed on 100.0% of evaluated test listings (planned baseline calls on every listing). Measured gpt-oss-20b tokens used on test cohort: 122,407 (grand total incl. holdout: 126,349).

## Measured tokens and estimated cost

[Groq model pricing](https://console.groq.com/docs/model/openai/gpt-oss-20b), checked 2026-12-01: $0.17/1M input and $0.36/1M output tokens. The requested [groq.com/pricing](https://groq.com/pricing) redirected to the homepage; rates were verified on the official model page. No prompt-cache discount assumed. Token averages are measured on identical completed pairs; costs for 1M listings are estimates, exclude CPU/hosting, and are not measured production spend.

| System | Paired n | Prompt tokens/listing | Completion tokens/listing | Estimated USD/1M listings |
|---|---:|---:|---:|---:|
| baseline | 45 | 1445.0 | 304.2 | 355.17 |
| cascade | 45 | 793.9 | 177.0 | 198.69 |

## Paired differences

Positive agreement deltas favor the cascade. Negative cost deltas favor the cascade. Intervals use a seeded listing-pair bootstrap and describe sampling uncertainty in this enriched test set.

| Field | Paired labelled n | Cascade minus baseline agreement | Bootstrap 95% CI |
|---|---:|---:|---|
| work_mode | 45 | -0.133 | -0.267–0.000 |
| people_management | 45 | 0.489 | 0.311–0.644 |
| on_call | 45 | 0.022 | 0.000–0.067 |
| travel_required | 45 | 0.089 | -0.044–0.223 |
| relocation_required | 45 | -0.022 | -0.067–0.000 |
| customer_facing | 45 | 0.000 | -0.111–0.111 |
| seniority | 33 | 0.061 | -0.091–0.212 |
| salary_range | 12 | 0.083 | -0.167–0.333 |

Estimated USD/1M listing difference: -156.481, bootstrap 95% CI -180.759–-134.206. Per-system token and estimated-cost intervals are in part_b.json.

## Latency and evidence faithfulness

Latencies below are original inference-request durations (cached on rerun), exclude model loading and rate-limit sleeps. Cached GLiNER timings include 2-thread and 4-thread calls, with per-configuration counts and medians below. They are not an end-to-end throughput comparison. Raw faithfulness counts quotes before enforcement; exact substring does not prove semantic support. Invalid quotes are dropped to unknown. Prefix/trim limits are deliberate accuracy tradeoffs.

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

```json
{
  "t1_rules": {
    "n": 101,
    "faithful_n": 101,
    "pct": 100.0
  },
  "t2_gliner2_raw": {
    "n": 228,
    "faithful_n": 59,
    "pct": 25.87719298245614
  },
  "t3_llm_raw": {
    "n": 70,
    "faithful_n": 59,
    "pct": 84.28571428571429
  },
  "baseline_llm_raw": {
    "n": 169,
    "faithful_n": 133,
    "pct": 78.69822485207101
  }
}
```

## Validation thresholds (target precision ≥0.95 for dealbreakers)

| Field | Tier | Target | Calib | Threshold | Accepted val n | Val precision | Target met |
|---|---|---:|---|---:|---:|---:|---|
| work_mode | t1 | 0.95 | raw | 0.82 | 34 | 0.971 | True |
| work_mode | t2_pos | 0.95 | raw | 1.01 | 0 | n/a | False |
| work_mode | t2_unk | 0.95 | raw | 1.01 | 0 | n/a | False |
| people_management | t1 | 0.95 | raw | 0.78 | 108 | 0.972 | True |
| people_management | t2_pos | 0.95 | raw | 1.01 | 0 | n/a | False |
| people_management | t2_unk | 0.95 | raw | 1.01 | 0 | n/a | False |
| on_call | t1 | 0.95 | raw | 0.6 | 145 | 1.000 | True |
| on_call | t2_pos | 0.95 | raw | 1.01 | 0 | n/a | False |
| on_call | t2_unk | 0.95 | raw | 0.5 | 5 | 1.000 | True |
| travel_required | t1 | 0.95 | raw | 0.82 | 109 | 0.982 | True |
| travel_required | t2_pos | 0.95 | raw | 0.999 | 1 | 1.000 | True |
| travel_required | t2_unk | 0.95 | raw | 1.01 | 0 | n/a | False |
| relocation_required | t1 | 0.95 | raw | 0.85 | 140 | 0.993 | True |
| relocation_required | t2_pos | 0.95 | raw | 1.01 | 0 | n/a | False |
| relocation_required | t2_unk | 0.95 | raw | 0.5 | 1 | 1.000 | True |
| customer_facing | t1 | 0.95 | raw | 0.82 | 80 | 0.963 | True |
| customer_facing | t2_pos | 0.95 | raw | 1.01 | 0 | n/a | False |
| customer_facing | t2_unk | 0.95 | raw | 0.65 | 8 | 1.000 | True |
| seniority | t1 | 0.80 | raw | 0.72 | 27 | 0.815 | True |
| seniority | t2_pos | 0.80 | raw | 1.01 | 0 | n/a | False |
| seniority | t2_unk | 0.80 | raw | 1.01 | 0 | n/a | False |
| salary_range | t1 | 0.95 | raw | 0.88 | 27 | 0.963 | True |
| salary_range | t2_pos | 0.95 | raw | 1.01 | 0 | n/a | False |
| salary_range | t2_unk | 0.95 | raw | 1.01 | 0 | n/a | False |

Threshold 1.01 disables the tier. Thresholds maximize accepted decisions that meet the point precision target on val; small n and tuned scores do not certify a 0.95 lower confidence bound. T2 positives and unknowns are tuned separately after accepted T1 decisions are removed. Test non-unknown precision and its Wilson interval above report achieved precision; unknown dealbreakers remain abstentions.

## Where cheap tiers fail

- Job `3902759469`, 'Software Developer', seniority at t2: predicted `senior`, label `junior`; confidence=1.000; accepted by cascade=False. Evidence: 'SR Software Dev'.
- Job `3891280212`, 'Finance & Accounting Professional 3', travel_required at t2: predicted `yes`, label `unknown`; confidence=0.924; accepted by cascade=False. Evidence: 'Due to business needs and client space, US Citizenship is required.'.
- Job `3906256600`, 'Project Manager (Remote)', people_management at t1: predicted `manages_people`, label `unknown`; confidence=0.920; accepted by cascade=True. Evidence: 'Direct Reports'.
- Job `3901390160`, 'Corporate Fleet Trainer', work_mode at t2: predicted `remote`, label `not_marked_remote`; confidence=0.907; accepted by cascade=False. Evidence: 'Develop and write training programs, including outline, text, handouts, and tests, and designs laboratory exercises, including remote/online training sessions.'.
- Job `3887837517`, 'Cultivation Technician', customer_facing at t1: predicted `yes`, label `unknown`; confidence=0.860; accepted by cascade=True. Evidence: 'service to our patients'.

## Platform diagnostics on all 300 labelled listings

These include val and test and are diagnostic only, without an all-LLM comparison.

t1:

| Field | n | Agreement/match (Wilson 95%) | Macro-F1 (bootstrap 95%) | Non-unknown precision (Wilson 95%); n | Unknown rate |
|---|---:|---|---|---|---:|
| work_mode | 300 | 0.217 (0.174–0.267) | 0.300 (0.234–0.351) | 0.890 (0.798–0.943); 73 | 0.757 |
| seniority | 233 | 0.348 (0.289–0.411) | 0.374 (0.301–0.422) | 0.675 (0.587–0.752); 120 | 0.485 |
| salary_range | 92 | 0.533 (0.431–0.631) | 0.507 (0.434–0.590) | 0.942 (0.844–0.980); 52 | 0.435 |

t2:

| Field | n | Agreement/match (Wilson 95%) | Macro-F1 (bootstrap 95%) | Non-unknown precision (Wilson 95%); n | Unknown rate |
|---|---:|---|---|---|---:|
| work_mode | 300 | 0.177 (0.138–0.224) | 0.207 (0.149–0.259) | 0.757 (0.645–0.842); 70 | 0.767 |
| seniority | 233 | 0.206 (0.159–0.263) | 0.211 (0.155–0.269) | 0.381 (0.301–0.468); 126 | 0.459 |
| salary_range | 92 | 0.141 (0.084–0.227) | 0.133 (0.083–0.181) | 0.929 (0.685–0.987); 14 | 0.848 |

## Uniform other-listing holdout (n=1000, seed=20261201)

T3 cap=5 listing attempts; attempts=5; successful calls=5; T3 tokens=3,942; unresolved fields=71.4%. No all-LLM baseline was run on this holdout; these tables support no large-set speedup/quality claim.

Rules:

| Field | n | Agreement/match (Wilson 95%) | Macro-F1 (bootstrap 95%) | Non-unknown precision (Wilson 95%); n | Unknown rate |
|---|---:|---|---|---|---:|
| work_mode | 1000 | 0.231 (0.206–0.258) | 0.275 (0.243–0.306) | 0.885 (0.841–0.918); 261 | 0.739 |
| seniority | 772 | 0.352 (0.319–0.387) | 0.450 (0.397–0.491) | 0.678 (0.631–0.722); 401 | 0.481 |
| salary_range | 301 | 0.518 (0.462–0.574) | 0.464 (0.414–0.509) | 0.796 (0.734–0.846); 196 | 0.349 |

GLiNER2:

| Field | n | Agreement/match (Wilson 95%) | Macro-F1 (bootstrap 95%) | Non-unknown precision (Wilson 95%); n | Unknown rate |
|---|---:|---|---|---|---:|
| work_mode | 1000 | 0.266 (0.240–0.294) | 0.282 (0.253–0.310) | 0.801 (0.755–0.841); 332 | 0.668 |
| seniority | 772 | 0.259 (0.229–0.291) | 0.312 (0.251–0.355) | 0.361 (0.322–0.402); 554 | 0.282 |
| salary_range | 301 | 0.143 (0.108–0.187) | 0.139 (0.107–0.170) | 0.860 (0.738–0.930); 50 | 0.834 |

Capped cascade:

| Field | n | Agreement/match (Wilson 95%) | Macro-F1 (bootstrap 95%) | Non-unknown precision (Wilson 95%); n | Unknown rate |
|---|---:|---|---|---|---:|
| work_mode | 1000 | 0.217 (0.193–0.244) | 0.268 (0.237–0.418) | 0.893 (0.848–0.926); 243 | 0.757 |
| seniority | 772 | 0.255 (0.226–0.287) | 0.390 (0.343–0.500) | 0.831 (0.778–0.874); 237 | 0.693 |
| salary_range | 301 | 0.518 (0.462–0.574) | 0.464 (0.414–0.510) | 0.796 (0.734–0.846); 196 | 0.349 |

## Failures and reproduction

```
.venv/bin/python -m eval.eval_fields --test-n 45 --large 1000 --t3-cap-large 5 --max-new-tokens 50000
```

Measured run wall time=327.2s; process peak RSS=83.0 MiB. Caches under data/cache/llm_b and gliner_b; per-listing evidence, usage and predictions under results/part_b*_predictions.jsonl.

LLM failures: none. Incomplete pairs or votes, noisy platform proxies, sample enrichment, input truncation and model-label correlation limit interpretation. No claim of production savings or ≥0.95 precision is made beyond the displayed measurements.

![Paired agreement and cascade tier mix](part_b_accuracy_tiers.png)

## Run orchestration

A CPU-only worker visited 300 sample and 1000 other listings with no LLM calls. Its measured wall time was 2575.7s and peak RSS was 2101.0 MiB. Earlier completed responses were reused. The final command reused these caches and added the remaining API calls. Its warm-cache wall time is not a cold end-to-end benchmark.
