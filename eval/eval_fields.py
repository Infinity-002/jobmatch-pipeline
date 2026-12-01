"""Reproduce Part B: .venv/bin/python -m eval.eval_fields --large 1000 --t3-cap-large 100.

Only title/description enter extractors. Platform labels are noisy external proxies.
Caches retain original model-call latency and usage; wall time on rerun is different.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import resource
import statistics
import sys
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np

from eval.labels import consensus
from extract import llm_tier, rules
from extract.cascade import cheap_pass, is_correct, route, run_cascade, tune
from extract.schema import (
    DEALBREAKERS,
    FIELDS,
    HIDDEN_FIELDS,
    PLATFORM_FIELDS,
    UNKNOWN,
    Decision,
    listing_text,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"

PRICE_IN, PRICE_OUT = 0.17, 0.36
PRICE_SOURCE = "https://console.groq.com/docs/model/openai/gpt-oss-20b"
LEVEL = {"Internship": "intern", "Entry level": "junior", "Associate": "mid", "Mid-Senior level": "senior",
         "Director": "lead", "Executive": "lead"}
PERIOD = {"HOURLY": "hourly", "WEEKLY": "weekly", "BIWEEKLY": "biweekly", "MONTHLY": "monthly", "YEARLY": "yearly"}
LARGE_FIELDS = list(PLATFORM_FIELDS)
LOW_CONFIDENCE_FIELDS = {"on_call", "relocation_required"}
POSITIVE_CLASS_FIELDS = ("on_call", "travel_required", "relocation_required", "customer_facing")


def log(*args):
    print(*args, file=sys.stderr, flush=True)


def wilson(k: int, n: int, z: float = 1.96):
    if not n:
        return None
    p, d = k / n, 1 + z*z/n
    center = (p + z*z/(2*n)) / d
    half = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / d
    return [max(0, center-half), min(1, center+half)]


def macro_f1(g: list, p: list, classes=None):
    cats = set(g) | set(p) if classes is None else classes
    fs = []
    for c in cats:
        tp = sum(a == c and b == c for a, b in zip(g, p))
        fp = sum(a != c and b == c for a, b in zip(g, p))
        fn = sum(a == c and b != c for a, b in zip(g, p))
        fs.append(2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0)
    return sum(fs)/len(fs) if fs else None


def score(field, decs, golds):
    correct, gclass, pclass, known = [], [], [], []
    for d, g in zip(decs, golds):
        ok = is_correct(field, d.value, g)
        if ok is None:
            continue
        if d.tier == "none":
            ok = False
        correct.append(bool(ok))
        if d.known:
            known.append(bool(ok))
        if d.tier == "none":
            gclass.append(json.dumps(g, sort_keys=True) if field == "salary_range" else g)
            pclass.append("__unresolved__")
        elif field == "work_mode":
            gclass.append(g)
            pclass.append(UNKNOWN if not d.known else "remote" if d.value == "remote" else "not_marked_remote")
        elif field == "salary_range":
            # Structured exact-value classes. Matching predictions canonicalize to the
            # gold tuple after the stated numeric tolerance; wrong tuples stay distinct.
            gc = json.dumps(g, sort_keys=True)
            gclass.append(gc)
            pclass.append(gc if ok else json.dumps(d.value, sort_keys=True))
        else:
            gclass.append(g)
            pclass.append(d.value)
    n = len(correct)
    all_cats = set(gclass) | set(pclass)
    cats = all_cats - {"__unresolved__"}  # failures cause false negatives, not an extra target class
    rng = np.random.default_rng(20261201)
    bootstrap = []
    # Vectorized confusion matrices keep salary's high-cardinality macro-F1 cheap.
    if n:
        indices = {c: i for i, c in enumerate(sorted(all_cats))}
        target = np.array([c in cats for c in sorted(all_cats)])
        gi = np.array([indices[c] for c in gclass])
        pi = np.array([indices[c] for c in pclass])
        for _ in range(500):
            ix = rng.integers(n, size=n)
            tp = np.bincount(gi[ix][gi[ix] == pi[ix]], minlength=len(all_cats))
            denominator = np.bincount(gi[ix], minlength=len(all_cats)) + np.bincount(pi[ix], minlength=len(all_cats))
            active = (denominator > 0) & target
            bootstrap.append(float((2*tp[active]/denominator[active]).mean()))
    pos_metrics = None
    if field in POSITIVE_CLASS_FIELDS:
        valid_pairs = [(d, g) for d, g in zip(decs, golds) if g is not None]
        pos_gold_n = sum(1 for _, g in valid_pairs if g == "yes")
        pos_pred_n = sum(1 for d, _ in valid_pairs if d.tier != "none" and d.value == "yes")
        pos_tp = sum(1 for d, g in valid_pairs if d.tier != "none" and d.value == "yes" and g == "yes")
        pos_metrics = {
            "label": "yes",
            "tp": pos_tp,
            "pred_n": pos_pred_n,
            "gold_n": pos_gold_n,
            "precision": pos_tp / pos_pred_n if pos_pred_n else None,
            "precision_ci95": wilson(pos_tp, pos_pred_n),
            "recall": pos_tp / pos_gold_n if pos_gold_n else None,
            "recall_ci95": wilson(pos_tp, pos_gold_n),
        }
    return {"n": n, "correct": sum(correct), "accuracy": sum(correct)/n if n else None,
            "metric_label": "agreement with 3-model consensus labels" if field in HIDDEN_FIELDS else "platform proxy match rate",
            "acc_ci95": wilson(sum(correct), n), "macro_f1": macro_f1(gclass, pclass, cats),
            "f1_ci95_bootstrap": np.quantile(bootstrap, [.025, .975]).tolist() if bootstrap else None,
            "known_n": len(known), "known_precision": sum(known)/len(known) if known else None,
            "known_precision_ci95": wilson(sum(known), len(known)),
            "unknown_rate": 1-len(known)/n if n else None,
            "unresolved_n": sum(d.tier == "none" and g is not None for d, g in zip(decs, golds)),
            "dealbreaker": field in DEALBREAKERS,
            "low_confidence": field in LOW_CONFIDENCE_FIELDS,
            **({"positive_class": pos_metrics} if pos_metrics is not None else {})}


def load_sample():
    rows = [json.loads(line) for line in (ROOT / "eval/labels/sample.jsonl").read_text().splitlines()]
    for r in rows:
        r["job_id"] = str(r["job_id"])
    gold = {r["job_id"]: r for r in map(json.loads, (ROOT / "eval/labels/gold.jsonl").read_text().splitlines())}
    return rows, gold


def _number(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (ValueError, TypeError):
        return None


def platform_label(r):
    lo, hi = _number(r.get("min_salary")), _number(r.get("max_salary"))
    median = _number(r.get("med_salary"))
    if lo is None and hi is None and median is not None:
        lo = hi = median  # single pay figure, explicitly disclosed in the report
    currency, period = r.get("currency"), PERIOD.get(r.get("pay_period", ""))
    salary = {"min": lo, "max": hi, "currency": currency, "period": period}
    return {"work_mode": "remote" if _number(r.get("remote_allowed")) == 1 else "not_marked_remote",
            "seniority": LEVEL.get(r.get("formatted_experience_level")),
            "salary_range": salary if (lo is not None or hi is not None) and currency and period else None}


def load_platform(sample_ids, n_large):
    """Uniform reservoir over all other listings; stream CSV to stay below 2 GB RSS."""
    rng, reservoir, sg, count = random.Random(20261201), [], {}, 0
    csv.field_size_limit(10_000_000)
    with (ROOT / "data/raw/postings.csv").open(newline="") as handle:
        for raw in csv.DictReader(handle):
            jid = str(raw["job_id"])
            if jid in sample_ids:
                sg[jid] = platform_label(raw)
                continue
            count += 1
            if not n_large:
                continue
            index = len(reservoir) if len(reservoir) < n_large else rng.randrange(count)
            if index < n_large:
                item = {"job_id": jid, "title": raw.get("title") or "", "description": raw.get("description") or "",
                        "gold": platform_label(raw), "formatted_work_type": raw.get("formatted_work_type")}
                if len(reservoir) < n_large:
                    reservoir.append(item)
                else:
                    reservoir[index] = item
    return sg, {r["job_id"]: r.pop("gold") for r in reservoir}, reservoir


def med(xs):
    return statistics.median(xs) if xs else None


def tier_mix(decs, field):
    c = Counter(d[field].tier for d in decs)
    return {t: 100*c[t]/len(decs) if decs else None for t in ("t0", "t1", "t2", "t3", "none")}


def _faith(decs):
    values = [d.faithful for d in decs if d.faithful is not None]
    return {"n": len(values), "faithful_n": sum(values), "pct": 100*sum(values)/len(values) if values else None}


def token_cost(infos):
    if not infos:
        return None
    pi = sum(x["prompt"] for x in infos)/len(infos)
    po = sum(x["completion"] for x in infos)/len(infos)
    samples = np.array([[v["prompt"], v["completion"], v["prompt"]*PRICE_IN + v["completion"]*PRICE_OUT] for v in infos])
    rng = np.random.default_rng(20261201)
    bs = samples[rng.integers(len(infos), size=(500, len(infos)))].mean(axis=1)
    return {"n_listings": len(infos), "prompt_tokens_per_listing": pi, "completion_tokens_per_listing": po,
            "estimated_usd_per_1M_listings": pi*PRICE_IN + po*PRICE_OUT,
            "bootstrap_ci95": {name: np.quantile(bs[:, i], [.025, .975]).tolist() for i, name in enumerate(
                ("prompt_tokens_per_listing", "completion_tokens_per_listing", "estimated_usd_per_1M_listings"))}}


def paired_delta(values):
    if not values:
        return {"n": 0, "mean": None, "bootstrap_ci95": None}
    data = np.array(values, dtype=float)
    rng = np.random.default_rng(20261201)
    means = data[rng.integers(len(data), size=(1000, len(data)))].mean(axis=1)
    return {"n": len(data), "mean": float(data.mean()), "bootstrap_ci95": np.quantile(means, [.025, .975]).tolist()}


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--large", type=int, default=1000)
    parser.add_argument("--t3-cap-large", type=int, default=100)
    parser.add_argument("--test-n", type=int, default=0, help="seeded subset size of test split for paired LLM eval (0 = full test split)")
    parser.add_argument("--seed", type=int, default=20261201, help="RNG seed for test subsetting")
    parser.add_argument("--no-baseline", action="store_true")
    parser.add_argument("--cached-only", action="store_true", help="reuse cached LLM responses; never send an uncached API request")
    parser.add_argument("--max-new-tokens", type=int, default=40000, help="cap on new uncached gpt-oss-20b tokens (0 = unlimited)")
    args = parser.parse_args()
    llm_tier.CACHE_ONLY = args.cached_only
    llm_tier.NEW_TOKEN_BUDGET = args.max_new_tokens or None
    llm_tier._new_tokens_used = 0
    if args.large < 0 or args.t3_cap_large < 0 or args.test_n < 0 or args.max_new_tokens < 0:
        parser.error("counts must be nonnegative")
    started = time.perf_counter()
    OUT.mkdir(exist_ok=True)
    labels = consensus.main(verbose=False)
    rows, hidden = load_sample()
    sg, bg, large = load_platform({r["job_id"] for r in rows}, args.large)
    def gold(j, f):
        return hidden.get(j, {}).get(f, {}).get("value") if f in HIDDEN_FIELDS else sg.get(j, {}).get(f)
    def table(system, listings, fields=FIELDS, gfn=gold):
        return {f: score(f, [system[r["job_id"]][f] for r in listings], [gfn(r["job_id"], f) for r in listings]) for f in fields}
    cheap = {}
    log("Cheap tiers on all 300 labelled listings")
    for i, row in enumerate(rows):
        cheap[row["job_id"]] = cheap_pass(row["title"], row["description"], list(FIELDS))
        if i % 25 == 0:
            log(f"cheap sample {i}/{len(rows)}")
    val, test = ([r for r in rows if r["split"] == split] for split in ("val", "test"))
    subset_used = 0 < args.test_n < len(test)
    test_eval = random.Random(args.seed).sample(test, args.test_n) if subset_used else test
    thresholds, tuning = {}, {}
    for f in FIELDS:
        target = 0.95 if f != "seniority" else 0.80
        thresholds[f], tuning[f] = tune([(cheap[r["job_id"]], gold(r["job_id"], f), "") for r in val], f, target=target)
    val_neg_ev = {}
    for f in FIELDS:
        no_trig = [r for r in val if not rules.has_negative_evidence_trigger(f, r["title"], r["description"])]
        if f == "work_mode":
            misses = sum(1 for r in no_trig if gold(r["job_id"], f) == "remote")
        else:
            misses = sum(1 for r in no_trig if (gv := gold(r["job_id"], f)) is not None and gv != UNKNOWN)
        miss_rate = misses / len(no_trig) if no_trig else 0.0
        enabled = f in rules.NEGATIVE_EVIDENCE_ENABLED
        if enabled and miss_rate > 0.03:
            raise RuntimeError(f"Negative-evidence miss rate for {f} exceeds 3% on val: {miss_rate:.4f}")
        val_neg_ev[f] = {"no_trigger_n": len(no_trig), "val_n": len(val), "miss_n": misses,
                         "miss_rate": miss_rate, "enabled": enabled}
    val_esc_rows = []
    trim_chars, focus_chars, focus_fallbacks = [], [], 0
    val_ev_total, val_ev_trim, val_ev_focus = 0, 0, 0
    for r in val:
        j = r["job_id"]
        t = listing_text(r["title"], r["description"])
        esc = [f for f in FIELDS if route(f, cheap[j], thresholds[f], t) is None]
        if not esc:
            continue
        val_esc_rows.append((r, t, esc))
        tr = llm_tier.trim(t)
        fc, fb = llm_tier.focus_text_with_meta(t, esc)
        trim_chars.append(len(tr))
        focus_chars.append(len(fc))
        focus_fallbacks += int(fb)
        for f in esc:
            if f in HIDDEN_FIELDS:
                ginfo = hidden.get(j, {}).get(f)
                if ginfo and ginfo.get("value") != UNKNOWN and ginfo.get("evidence"):
                    val_ev_total += 1
                    val_ev_trim += int(ginfo["evidence"] in tr)
                    val_ev_focus += int(ginfo["evidence"] in fc)
    val_ablation_subset = random.Random(20261201).sample(val_esc_rows, min(10, len(val_esc_rows)))
    val_trim_toks, val_focus_toks, val_trim_ok, val_focus_ok, val_lab_n = [], [], 0, 0, 0
    val_ablation_errors = []
    for r, t, esc in val_ablation_subset:
        j = r["job_id"]
        try:
            dt, ut = llm_tier.extract(t, esc, tier="t3", do_trim=True, focus=False)
            df, uf = llm_tier.extract(t, esc, tier="t3", do_trim=True, focus=True)
        except llm_tier.LLMUnavailable as exc:
            val_ablation_errors.append(str(exc))
            continue
        val_trim_toks.append(ut["prompt"])
        val_focus_toks.append(uf["prompt"])
        for f in esc:
            ok_t = is_correct(f, dt[f].value, gold(j, f))
            ok_f = is_correct(f, df[f].value, gold(j, f))
            if ok_t is not None and ok_f is not None:
                val_lab_n += 1
                val_trim_ok += int(ok_t)
                val_focus_ok += int(ok_f)
    val_focus_ablation = {
        "n_val_escalated": len(val_esc_rows),
        "avg_trim_chars": sum(trim_chars) / len(trim_chars) if trim_chars else None,
        "avg_focus_chars": sum(focus_chars) / len(focus_chars) if focus_chars else None,
        "char_reduction_pct": 100 * (1 - sum(focus_chars) / sum(trim_chars)) if trim_chars else None,
        "fallback_n": focus_fallbacks,
        "gold_evidence_total": val_ev_total,
        "gold_evidence_in_trim": val_ev_trim,
        "gold_evidence_in_focus": val_ev_focus,
        "llm_paired_n": len(val_trim_toks),
        "llm_labelled_decisions": val_lab_n,
        "trim_prompt_tokens_per_listing": sum(val_trim_toks) / len(val_trim_toks) if val_trim_toks else None,
        "focus_prompt_tokens_per_listing": sum(val_focus_toks) / len(val_focus_toks) if val_focus_toks else None,
        "trim_agreement": val_trim_ok / val_lab_n if val_lab_n else None,
        "focus_agreement": val_focus_ok / val_lab_n if val_lab_n else None,
        "errors": sorted(set(val_ablation_errors)),
    }
    cheap_test_all = {r["job_id"]: run_cascade(r["title"], r["description"], cheap[r["job_id"]], list(FIELDS), thresholds, llm=False)[0] for r in test}
    casc, cinfo, base, binfo, errors = {}, {}, {}, {}, []
    log(f"Paired cascade and all-fields baseline on test_eval (n={len(test_eval)}/{len(test)})")
    for i, row in enumerate(test_eval):
        j = row["job_id"]
        casc[j], cinfo[j] = run_cascade(row["title"], row["description"], cheap[j], list(FIELDS), thresholds)
        if cinfo[j]["error"]:
            errors.append(cinfo[j]["error"])
        if not args.no_baseline:
            try:
                base[j], binfo[j] = llm_tier.extract(listing_text(row["title"], row["description"]), list(FIELDS), tier="base", do_trim=False)
            except llm_tier.LLMUnavailable as exc:
                errors.append(str(exc))
        if i % 10 == 0:
            log(f"test {i}/{len(test_eval)} baseline_completed={len(base)}")
    both = [r for r in test_eval if r["job_id"] in base and cinfo[r["job_id"]]["error"] is None]
    available_base = [r for r in test_eval if r["job_id"] in base]
    paired_ids = [r["job_id"] for r in both]
    # A no-escalation listing still contributes zero measured LLM tokens to the cost.
    cost_c = token_cost([cinfo[j]["usage"] or {"prompt": 0, "completion": 0} for j in paired_ids])
    test_t3_prompt = sum((v["usage"] or {}).get("prompt", 0) for v in cinfo.values())
    test_t3_comp = sum((v["usage"] or {}).get("completion", 0) for v in cinfo.values())
    test_base_prompt = sum(v.get("prompt", 0) for v in binfo.values())
    test_base_comp = sum(v.get("completion", 0) for v in binfo.values())
    test_new_tokens = llm_tier._new_tokens_used
    result = {"date": "2026-12-01", "labels": labels, "n_val": len(val), "n_test": len(test),
        "n_test_eval": len(test_eval), "test_subset_seed": args.seed if subset_used else None,
        "cached_only": args.cached_only, "n_test_with_baseline": len(base), "n_paired_complete": len(both),
        "llm_errors": sorted(set(errors)), "thresholds": thresholds, "threshold_report": tuning,
        "val_negative_evidence": val_neg_ev, "val_focus_ablation": val_focus_ablation,
        "cascade_test": table(casc, test_eval), "cascade_test_common": table(casc, both), "baseline_test": table(base, both),
        "baseline_available_test": table(base, available_base),
        "cheap_only_full_test": table(cheap_test_all, test),
        "cascade_by_stratum": {s: table(casc, [r for r in both if r["stratum"] == s]) for s in ("random", "keyword")},
        "cascade_full_test_by_stratum": {s: table(casc, [r for r in test_eval if r["stratum"] == s]) for s in ("random", "keyword")},
        "baseline_by_stratum": {s: table(base, [r for r in both if r["stratum"] == s]) for s in ("random", "keyword")},
        "tier_mix_pct": {f: tier_mix(list(casc.values()), f) for f in FIELDS},
        "cost": {"price_usd_per_1M_tokens": {"input": PRICE_IN, "output": PRICE_OUT, "source": PRICE_SOURCE,
                 "checked": "2026-12-01", "requested_pricing_url": "https://groq.com/pricing", "pricing_url_redirected": True},
                 "cascade": cost_c, "baseline": token_cost([binfo[j] for j in paired_ids])},
        "llm": {"overall_field_call_rate_pct": 100*sum(len(v["escalated"]) for v in cinfo.values())/(len(test_eval)*len(FIELDS)),
                "field_call_rate_pct": {f: 100*sum(f in v["escalated"] for v in cinfo.values())/len(test_eval) for f in FIELDS},
                "listings_needing_any_call_pct": 100*sum(bool(v["escalated"]) for v in cinfo.values())/len(test_eval),
                "listings_successful_call_pct": 100*sum(v["usage"] is not None for v in cinfo.values())/len(test_eval),
                "baseline_completed_pct": 100*len(base)/len(test_eval),
                "tokens_used": {"test_baseline_prompt": test_base_prompt, "test_baseline_completion": test_base_comp,
                                "test_t3_prompt": test_t3_prompt, "test_t3_completion": test_t3_comp,
                                "test_total": test_base_prompt + test_base_comp + test_t3_prompt + test_t3_comp,
                                "test_new_uncached": test_new_tokens}},
        "latency_median_s_per_listing": {
            "t1_rules": med([cheap[r["job_id"]].lat_t1 for r in test]),
            "t2_gliner2_cpu": med([cheap[r["job_id"]].lat_t2 for r in test]),
            "t3_llm_when_called": med([v["usage"]["latency"] for v in cinfo.values() if v["usage"]]),
            "baseline_llm": med([v["latency"] for v in binfo.values()])},
        "evidence_faithfulness": {
            "t1_rules": _faith([d for r in test_eval for d in cheap[r["job_id"]].t1.values()]),
            "t2_gliner2_raw": _faith([d for r in test_eval for d in cheap[r["job_id"]].t2.values()]),
            "t3_llm_raw": _faith([d for ds in casc.values() for d in ds.values() if d.tier == "t3"]),
            "baseline_llm_raw": _faith([d for ds in base.values() for d in ds.values()])},
        "t0": "No usable structured fields/JSON-LD; bypassed. Platform columns are evaluation labels only."}
    result["paired_difference_cascade_minus_baseline"] = {
        f: paired_delta([int(is_correct(f, casc[j][f].value, gold(j, f))) - int(is_correct(f, base[j][f].value, gold(j, f)))
            for j in paired_ids if gold(j, f) is not None]) for f in FIELDS}
    result["paired_estimated_cost_difference_usd_per_1M_listings"] = paired_delta([
        ((cinfo[j]["usage"] or {}).get("prompt", 0)-binfo[j]["prompt"])*PRICE_IN
        + ((cinfo[j]["usage"] or {}).get("completion", 0)-binfo[j]["completion"])*PRICE_OUT for j in paired_ids])
    thread_groups = {}
    for r in test:
        c = cheap[r["job_id"]]
        threads = str(next(iter(c.t2.values())).extra.get("torch_threads", 2))
        thread_groups.setdefault(threads, []).append(c.lat_t2)
    result["latency_median_s_per_listing"]["t2_by_recorded_cpu_threads"] = {
        n: {"n": len(values), "median_s": med(values)} for n, values in thread_groups.items()}
    probe = OUT / "part_b_cpu_probe.json"
    if probe.exists():
        result["cpu_thread_probe"] = json.loads(probe.read_text())
    precompute = OUT / "part_b_precompute_summary.json"
    if precompute.exists():
        result["precompute_run"] = json.loads(precompute.read_text())
    examples = []
    for r in test_eval:
        j = r["job_id"]
        for f in FIELDS:
            for ds in (cheap[j].t1, cheap[j].t2):
                d = ds.get(f)
                if d and d.known and is_correct(f, d.value, gold(j, f)) is False:
                    examples.append({"job_id": j, "title": r["title"], "field": f, "tier": d.tier,
                        "pred": d.value, "evidence": d.evidence, "gold": gold(j, f), "confidence": d.conf,
                        "accepted_by_cascade": casc[j][f].tier == d.tier})
    picked, seen = [], set()
    for e in sorted(examples, key=lambda x: -x["confidence"]):
        if e["field"] not in seen:
            picked.append(e)
            seen.add(e["field"])
        if len(picked) == 5:
            break
    result["failure_examples"] = picked
    result["sample_platform_diagnostics"] = {}
    for tier in ("t1", "t2"):
        ds = {j: {f: getattr(c, tier).get(f, Decision(f)) for f in LARGE_FIELDS} for j, c in cheap.items()}
        result["sample_platform_diagnostics"][tier] = table(ds, rows, LARGE_FIELDS)
    # Write predictions as well as aggregate results, including validation and raw faithfulness.
    with (OUT / "part_b_predictions.jsonl").open("w") as handle:
        for r in rows:
            j = r["job_id"]
            record = {"job_id": j, "split": r["split"], "stratum": r["stratum"],
                      "t1": {f: asdict(d) for f, d in cheap[j].t1.items()},
                      "t2": {f: asdict(d) for f, d in cheap[j].t2.items()}, "gold": {f: gold(j, f) for f in FIELDS}}
            if j in casc:
                record.update(cascade={f: asdict(d) for f, d in casc[j].items()}, cascade_info=cinfo[j],
                              baseline={f: asdict(d) for f, d in base.get(j, {}).items()}, baseline_info=binfo.get(j))
            handle.write(json.dumps(record)+"\n")
    if large:
        log("Cheap tiers and capped LLM on uniform 1000-listing holdout")
        lres, cheap1, cheap2, calls, attempts, large_errors = {}, {}, {}, 0, 0, []
        large_t3_prompt, large_t3_comp = 0, 0
        with (OUT / "part_b_large_predictions.jsonl").open("w") as handle:
            for i, r in enumerate(large):
                j = r["job_id"]
                c = cheap_pass(r["title"], r["description"], LARGE_FIELDS)
                cheap1[j] = {f: c.t1.get(f, Decision(f)) for f in LARGE_FIELDS}
                cheap2[j] = c.t2
                d, info = run_cascade(r["title"], r["description"], c, LARGE_FIELDS, thresholds, llm=attempts < args.t3_cap_large)
                if info["escalated"] and attempts < args.t3_cap_large:
                    attempts += 1
                if info["usage"]:
                    calls += 1
                    large_t3_prompt += info["usage"].get("prompt", 0)
                    large_t3_comp += info["usage"].get("completion", 0)
                if info["error"]:
                    large_errors.append(info["error"])
                lres[j] = d
                handle.write(json.dumps({"job_id": j, "gold": bg[j], "t1": {f: asdict(d) for f, d in cheap1[j].items()},
                    "t2": {f: asdict(d) for f, d in c.t2.items()}, "cascade": {f: asdict(d) for f, d in d.items()}, "info": info})+"\n")
                handle.flush()
                if i % 50 == 0:
                    log(f"large {i}/{len(large)} t3_attempts={attempts}")
        result["large"] = {"n": len(large), "seed": 20261201, "t3_call_cap": args.t3_cap_large, "t3_calls": calls, "t3_attempts": attempts,
            "t3_tokens": {"prompt": large_t3_prompt, "completion": large_t3_comp, "total": large_t3_prompt + large_t3_comp},
            "llm_errors": sorted(set(large_errors)), "scores": table(lres, large, LARGE_FIELDS, lambda j, f: bg[j][f]),
            "rules": table(cheap1, large, LARGE_FIELDS, lambda j, f: bg[j][f]),
            "gliner": table(cheap2, large, LARGE_FIELDS, lambda j, f: bg[j][f]),
            "tier_mix_pct": {f: tier_mix(list(lres.values()), f) for f in LARGE_FIELDS},
            "unresolved_fields_pct": 100*sum(d.tier == "none" for ds in lres.values() for d in ds.values())/(len(large)*len(LARGE_FIELDS))}
        result["llm"]["tokens_used"]["large_t3_total"] = large_t3_prompt + large_t3_comp
    result["llm"]["tokens_used"]["grand_total"] = (
        result["llm"]["tokens_used"]["test_total"] + result["llm"]["tokens_used"].get("large_t3_total", 0)
    )
    result["llm"]["tokens_used"]["new_uncached_total"] = llm_tier._new_tokens_used
    result["llm"]["tokens_used"]["new_token_budget"] = llm_tier.NEW_TOKEN_BUDGET
    before_path = OUT / "part_b_before.json"
    if before_path.exists():
        b = json.loads(before_path.read_text())
        result["before_vs_after"] = {
            "before_n_paired": b.get("n_paired_complete"),
            "after_n_paired": result["n_paired_complete"],
            "before_overall_t3_pct": b["llm"]["overall_field_call_rate_pct"],
            "after_overall_t3_pct": result["llm"]["overall_field_call_rate_pct"],
            "before_listings_needing_call_pct": b["llm"]["listings_needing_any_call_pct"],
            "after_listings_needing_call_pct": result["llm"]["listings_needing_any_call_pct"],
            "before_baseline_usd_per_1m": (b["cost"].get("baseline") or {}).get("estimated_usd_per_1M_listings"),
            "after_baseline_usd_per_1m": (result["cost"].get("baseline") or {}).get("estimated_usd_per_1M_listings"),
            "before_cascade_usd_per_1m": (b["cost"].get("cascade") or {}).get("estimated_usd_per_1M_listings"),
            "after_cascade_usd_per_1m": (result["cost"].get("cascade") or {}).get("estimated_usd_per_1M_listings"),
            "fields": {
                f: {
                    "before_t3_pct": b["llm"]["field_call_rate_pct"][f],
                    "after_t3_pct": result["llm"]["field_call_rate_pct"][f],
                    "before_agreement": b["cascade_test_common"][f]["accuracy"],
                    "after_agreement": result["cascade_test_common"][f]["accuracy"],
                    "before_known_precision": b["cascade_test_common"][f]["known_precision"],
                    "after_known_precision": result["cascade_test_common"][f]["known_precision"],
                    "before_known_n": b["cascade_test_common"][f]["known_n"],
                    "after_known_n": result["cascade_test_common"][f]["known_n"],
                    "before_cheap_acc": (b.get("cheap_only_full_test") or {}).get(f, {}).get("accuracy"),
                    "after_cheap_acc": result["cheap_only_full_test"][f]["accuracy"],
                    "before_cheap_prec": (b.get("cheap_only_full_test") or {}).get(f, {}).get("known_precision"),
                    "after_cheap_prec": result["cheap_only_full_test"][f]["known_precision"],
                    "before_cheap_known_n": (b.get("cheap_only_full_test") or {}).get(f, {}).get("known_n"),
                    "after_cheap_known_n": result["cheap_only_full_test"][f]["known_n"],
                }
                for f in FIELDS
            },
        }
    round1_path = OUT / "part_b_round1.json"
    round2_path = OUT / "part_b_round2.json"
    if round1_path.exists():
        r1 = json.loads(round1_path.read_text())
        r1_casc_cost = r1["cost"].get("cascade") or {}
        r3_casc_cost = result["cost"].get("cascade") or {}
        r1_base_cost = r1["cost"].get("baseline") or {}
        r3_base_cost = result["cost"].get("baseline") or {}
        result["round2_before_vs_after"] = {
            "before_n_paired": r1.get("n_paired_complete"),
            "after_n_paired": result["n_paired_complete"],
            "before_overall_t3_pct": r1["llm"]["overall_field_call_rate_pct"],
            "after_overall_t3_pct": result["llm"]["overall_field_call_rate_pct"],
            "before_listings_needing_call_pct": r1["llm"]["listings_needing_any_call_pct"],
            "after_listings_needing_call_pct": result["llm"]["listings_needing_any_call_pct"],
            "before_cascade_prompt_tokens": r1_casc_cost.get("prompt_tokens_per_listing"),
            "after_cascade_prompt_tokens": r3_casc_cost.get("prompt_tokens_per_listing"),
            "before_cascade_completion_tokens": r1_casc_cost.get("completion_tokens_per_listing"),
            "after_cascade_completion_tokens": r3_casc_cost.get("completion_tokens_per_listing"),
            "before_baseline_prompt_tokens": r1_base_cost.get("prompt_tokens_per_listing"),
            "after_baseline_prompt_tokens": r3_base_cost.get("prompt_tokens_per_listing"),
            "before_baseline_usd_per_1m": r1_base_cost.get("estimated_usd_per_1M_listings"),
            "after_baseline_usd_per_1m": r3_base_cost.get("estimated_usd_per_1M_listings"),
            "before_cascade_usd_per_1m": r1_casc_cost.get("estimated_usd_per_1M_listings"),
            "after_cascade_usd_per_1m": r3_casc_cost.get("estimated_usd_per_1M_listings"),
            "fields": {
                f: {
                    "before_t3_pct": r1["llm"]["field_call_rate_pct"][f],
                    "after_t3_pct": result["llm"]["field_call_rate_pct"][f],
                    "before_agreement": r1["cascade_test_common"][f]["accuracy"],
                    "before_acc_ci95": r1["cascade_test_common"][f]["acc_ci95"],
                    "after_agreement": result["cascade_test_common"][f]["accuracy"],
                    "after_acc_ci95": result["cascade_test_common"][f]["acc_ci95"],
                    "before_known_precision": r1["cascade_test_common"][f]["known_precision"],
                    "before_known_precision_ci95": r1["cascade_test_common"][f]["known_precision_ci95"],
                    "before_known_n": r1["cascade_test_common"][f]["known_n"],
                    "after_known_precision": result["cascade_test_common"][f]["known_precision"],
                    "after_known_precision_ci95": result["cascade_test_common"][f]["known_precision_ci95"],
                    "after_known_n": result["cascade_test_common"][f]["known_n"],
                    "before_cheap_acc": (r1.get("cheap_only_full_test") or {}).get(f, {}).get("accuracy"),
                    "after_cheap_acc": result["cheap_only_full_test"][f]["accuracy"],
                    "before_cheap_prec": (r1.get("cheap_only_full_test") or {}).get(f, {}).get("known_precision"),
                    "after_cheap_prec": result["cheap_only_full_test"][f]["known_precision"],
                    "before_cheap_known_n": (r1.get("cheap_only_full_test") or {}).get(f, {}).get("known_n"),
                    "after_cheap_known_n": result["cheap_only_full_test"][f]["known_n"],
                }
                for f in FIELDS
            },
        }
        if round2_path.exists():
            r2 = json.loads(round2_path.read_text())
            rounds = [("round1", r1), ("round2", r2), ("round3", result)]
            summary = {}
            for name, rr in rounds:
                cc = rr["cost"].get("cascade") or {}
                bc = rr["cost"].get("baseline") or {}
                summary[name] = {
                    "n_paired": rr.get("n_paired_complete"),
                    "n_eval": rr.get("n_test_eval"),
                    "cascade_usd_per_1m": cc.get("estimated_usd_per_1M_listings"),
                    "cascade_prompt_tokens": cc.get("prompt_tokens_per_listing"),
                    "cascade_completion_tokens": cc.get("completion_tokens_per_listing"),
                    "baseline_usd_per_1m": bc.get("estimated_usd_per_1M_listings"),
                    "overall_t3_pct": rr["llm"]["overall_field_call_rate_pct"],
                    "listings_needing_call_pct": rr["llm"]["listings_needing_any_call_pct"],
                }
            per_field = {
                f: {
                    name: {
                        "t3_pct": rr["llm"]["field_call_rate_pct"][f],
                        "agreement": rr["cascade_test_common"][f]["accuracy"],
                        "acc_ci95": rr["cascade_test_common"][f]["acc_ci95"],
                        "known_precision": rr["cascade_test_common"][f]["known_precision"],
                        "known_precision_ci95": rr["cascade_test_common"][f]["known_precision_ci95"],
                        "known_n": rr["cascade_test_common"][f]["known_n"],
                    }
                    for name, rr in rounds
                }
                for f in FIELDS
            }
            result["round_comparison"] = {"summary": summary, "fields": per_field}
    result["run"] = {"wall_s": time.perf_counter()-started, "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "command": ".venv/bin/python -m eval.eval_fields " + " ".join(sys.argv[1:])}
    # Release the CPU model before importing matplotlib, keeping the report stage small.
    import gc

    from extract import gliner_tier
    gliner_tier._model = None
    gc.collect()
    (OUT / "part_b.json").write_text(json.dumps(result, indent=2)+"\n")
    write_report(result, OUT)
    log("Wrote results/part_b.md and .json")


def _fmt(value):
    return "n/a" if value is None else f"{value:.3f}"


def _ci(value):
    return "n/a" if value is None else f"{value[0]:.3f}–{value[1]:.3f}"


def _table(tab):
    lines = ["| Field | n | Agreement/match (Wilson 95%) | Macro-F1 (bootstrap 95%) | Non-unknown precision (Wilson 95%); n | Unknown rate |",
             "|---|---:|---|---|---|---:|"]
    for f, m in tab.items():
        fname = f"{f} (low-conf)" if m.get("low_confidence") else f
        lines.append(f"| {fname} | {m['n']} | {_fmt(m['accuracy'])} ({_ci(m['acc_ci95'])}) | {_fmt(m['macro_f1'])} ({_ci(m['f1_ci95_bootstrap'])}) | "
                     f"{_fmt(m['known_precision'])} ({_ci(m['known_precision_ci95'])}); {m['known_n']} | {_fmt(m['unknown_rate'])} |")
    return "\n".join(lines)


def _pos_table(systems):
    lines = ["| System | Field (low-confidence) | TP / Pred yes | Gold yes n | Pos precision (Wilson 95%) | Pos recall (Wilson 95%) |",
             "|---|---|---:|---:|---|---|"]
    for sys_name, tab in systems:
        for f in ("on_call", "relocation_required"):
            pm = (tab.get(f) or {}).get("positive_class")
            if not pm:
                continue
            lines.append(
                f"| {sys_name} | {f} (low-conf) | {pm['tp']} / {pm['pred_n']} | {pm['gold_n']} | "
                f"{_fmt(pm['precision'])} ({_ci(pm['precision_ci95'])}) | {_fmt(pm['recall'])} ({_ci(pm['recall_ci95'])}) |"
            )
    return "\n".join(lines)


def _before_after_lines(r):
    ba = r.get("before_vs_after")
    if not ba:
        return []
    lines = [
        "",
        "## Round 0 vs Current (cumulative improvement pass)",
        "",
        (f"Paired n: before={ba['before_n_paired']}, after={ba['after_n_paired']}. "
         f"Overall T3 field escalation rate (incl. unresolved): {ba['before_overall_t3_pct']:.1f}% -> {ba['after_overall_t3_pct']:.1f}% "
         f"(T1+T2 resolved: {100-ba['before_overall_t3_pct']:.1f}% -> {100-ba['after_overall_t3_pct']:.1f}%). "
         f"Listings needing any T3 call: {ba['before_listings_needing_call_pct']:.1f}% -> {ba['after_listings_needing_call_pct']:.1f}%. "
         f"Estimated cascade USD/1M listings on completed pairs: {_fmt(ba['before_cascade_usd_per_1m'])} -> {_fmt(ba['after_cascade_usd_per_1m'])} "
         f"(baseline: {_fmt(ba['before_baseline_usd_per_1m'])} -> {_fmt(ba['after_baseline_usd_per_1m'])})."),
        "",
        "| Field | Escalated to T3 % (Before -> After) | Paired agreement (Before -> After) | Paired non-unknown precision; n (Before -> After) | Full test (n=150) cheap T1+T2 agreement | Full test cheap precision; n |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for f, fm in ba["fields"].items():
        lines.append(
            f"| {f} | {fm['before_t3_pct']:.1f}% -> {fm['after_t3_pct']:.1f}% | "
            f"{_fmt(fm['before_agreement'])} -> {_fmt(fm['after_agreement'])} | "
            f"{_fmt(fm['before_known_precision'])} ({fm['before_known_n']}) -> {_fmt(fm['after_known_precision'])} ({fm['after_known_n']}) | "
            f"{_fmt(fm.get('before_cheap_acc'))} -> {_fmt(fm.get('after_cheap_acc'))} | "
            f"{_fmt(fm.get('before_cheap_prec'))} ({fm.get('before_cheap_known_n')}) -> {_fmt(fm.get('after_cheap_prec'))} ({fm.get('after_cheap_known_n')}) |"
        )
    return lines


def _val_ablation_lines(r):
    lines = []
    neg = r.get("val_negative_evidence")
    if neg:
        lines += [
            "",
            "## Validation: negative-evidence rules (<=3% miss-rate gate on val n=150)",
            "",
            "| Field | No-trigger val n | Gold non-unknown misses | Miss rate | Enabled in T1 |",
            "|---|---:|---:|---:|---|",
        ]
        for f, m in neg.items():
            lines.append(f"| {f} | {m['no_trigger_n']} / {m['val_n']} | {m['miss_n']} | {100*m['miss_rate']:.2f}% | {m['enabled']} |")
    fa = r.get("val_focus_ablation")
    if fa:
        lines += [
            "",
            "## Validation: field-focused T3 input vs trim(text, 3500)",
            "",
            (f"Full val escalated listings (n={fa['n_val_escalated']}): avg chars `{fa['avg_trim_chars']:.1f}` (trim) -> "
             f"`{fa['avg_focus_chars']:.1f}` (focus, -{fa['char_reduction_pct']:.1f}%); fallbacks={fa['fallback_n']}. "
             f"Hidden-field gold evidence recall on escalated fields: "
             f"`{fa['gold_evidence_in_trim']}/{fa['gold_evidence_total']}` (trim) vs "
             f"`{fa['gold_evidence_in_focus']}/{fa['gold_evidence_total']}` (focus)."),
        ]
        if fa.get("llm_paired_n"):
            lines.append(
                f"Paired val LLM check (n={fa['llm_paired_n']} listings, {fa['llm_labelled_decisions']} labelled escalated decisions): "
                f"prompt tokens/listing `{fa['trim_prompt_tokens_per_listing']:.1f}` (trim) -> "
                f"`{fa['focus_prompt_tokens_per_listing']:.1f}` (focus); "
                f"val agreement `{_fmt(fa['trim_agreement'])}` (trim) vs `{_fmt(fa['focus_agreement'])}` (focus)."
            )
    return lines


def _round_comparison_lines(r):
    rc = r.get("round_comparison")
    if not rc:
        return []
    s = rc["summary"]
    lines = [
        "",
        "## Round 1 / Round 2 / Round 3 comparison",
        "",
        "| Metric | Round 1 (trim) | Round 2 (narrow focus) | Round 3 (per-field focus + 400 fix) |",
        "|---|---:|---:|---:|",
        f"| Paired n | {s['round1']['n_paired']}/{s['round1']['n_eval']} | {s['round2']['n_paired']}/{s['round2']['n_eval']} | {s['round3']['n_paired']}/{s['round3']['n_eval']} |",
        f"| Cascade cost/1M (USD) | {_fmt(s['round1']['cascade_usd_per_1m'])} | {_fmt(s['round2']['cascade_usd_per_1m'])} | {_fmt(s['round3']['cascade_usd_per_1m'])} |",
        f"| Baseline cost/1M (USD) | {_fmt(s['round1']['baseline_usd_per_1m'])} | {_fmt(s['round2']['baseline_usd_per_1m'])} | {_fmt(s['round3']['baseline_usd_per_1m'])} |",
        f"| Cascade prompt tokens/listing | {s['round1']['cascade_prompt_tokens']:.1f} | {s['round2']['cascade_prompt_tokens']:.1f} | {s['round3']['cascade_prompt_tokens']:.1f} |",
        f"| Overall T3 field rate | {s['round1']['overall_t3_pct']:.1f}% | {s['round2']['overall_t3_pct']:.1f}% | {s['round3']['overall_t3_pct']:.1f}% |",
        f"| Listings with any LLM call | {s['round1']['listings_needing_call_pct']:.1f}% | {s['round2']['listings_needing_call_pct']:.1f}% | {s['round3']['listings_needing_call_pct']:.1f}% |",
        "",
        "| Field | T3 rate (R1 / R2 / R3) | Agreement with Wilson 95% CI (R1 / R2 / R3) | Non-unknown precision with Wilson 95% CI; n (R1 / R2 / R3) |",
        "|---|---:|---|---|",
    ]
    for f, fm in rc["fields"].items():
        t3s = " / ".join(f"{fm[k]['t3_pct']:.1f}%" for k in ("round1", "round2", "round3"))
        ags = " / ".join(f"{_fmt(fm[k]['agreement'])} ({_ci(fm[k]['acc_ci95'])})" for k in ("round1", "round2", "round3"))
        prs = " / ".join(
            f"{_fmt(fm[k]['known_precision'])} ({_ci(fm[k]['known_precision_ci95'])}); {fm[k]['known_n']}"
            for k in ("round1", "round2", "round3")
        )
        lines.append(f"| {f} | {t3s} | {ags} | {prs} |")
    return lines


def _round2_before_after_lines(r):
    r2 = r.get("round2_before_vs_after")
    if not r2:
        return []
    lines = [
        "",
        "## Round 2 before/after (Round 1 vs Round 2)",
        "",
        (f"Paired n: round1={r2['before_n_paired']}, round2={r2['after_n_paired']}. "
         f"Overall T3 field escalation rate: {r2['before_overall_t3_pct']:.1f}% -> {r2['after_overall_t3_pct']:.1f}%. "
         f"Listings needing any LLM call: {r2['before_listings_needing_call_pct']:.1f}% -> {r2['after_listings_needing_call_pct']:.1f}%. "
         f"Cascade prompt tokens/listing: {r2['before_cascade_prompt_tokens']:.1f} -> {r2['after_cascade_prompt_tokens']:.1f} "
         f"(completion: {r2['before_cascade_completion_tokens']:.1f} -> {r2['after_cascade_completion_tokens']:.1f}; "
         f"baseline prompt: {r2['before_baseline_prompt_tokens']:.1f} -> {r2['after_baseline_prompt_tokens']:.1f}). "
         f"Estimated USD/1M listings — baseline: {_fmt(r2['before_baseline_usd_per_1m'])} -> {_fmt(r2['after_baseline_usd_per_1m'])}; "
         f"cascade: {_fmt(r2['before_cascade_usd_per_1m'])} -> {_fmt(r2['after_cascade_usd_per_1m'])}."),
        "",
        "| Field | T3 rate (R1 -> R2) | Paired agreement with Wilson 95% CI (R1 -> R2) | Paired non-unknown precision with Wilson 95% CI; n (R1 -> R2) |",
        "|---|---:|---|---|",
    ]
    for f, fm in r2["fields"].items():
        lines.append(
            f"| {f} | {fm['before_t3_pct']:.1f}% -> {fm['after_t3_pct']:.1f}% | "
            f"{_fmt(fm['before_agreement'])} ({_ci(fm['before_acc_ci95'])}) -> {_fmt(fm['after_agreement'])} ({_ci(fm['after_acc_ci95'])}) | "
            f"{_fmt(fm['before_known_precision'])} ({_ci(fm['before_known_precision_ci95'])}); {fm['before_known_n']} -> "
            f"{_fmt(fm['after_known_precision'])} ({_ci(fm['after_known_precision_ci95'])}); {fm['after_known_n']} |"
        )
    return lines


def write_report(r, out):
    n_eval = r.get("n_test_eval", r["n_test"])
    subset_note = (f" Seeded LLM test subset: n={n_eval}/{r['n_test']} (seed={r['test_subset_seed']})."
                   if n_eval < r["n_test"] else "")
    lines = ["# Part B — hidden-field extraction cascade", "",
        f"Run date: {r['date']}. Val n={r['n_val']}; full test n={r['n_test']};{subset_note} complete paired baseline/cascade n={r['n_paired_complete']}/{n_eval}. Cached-only LLM mode: {r.get('cached_only', False)}.", "",
        "All inputs are public job listings. This is a general portfolio system; no claim concerns a company's internal systems.", "",
        "## Labels and evaluation limits", "",
        ('**Hidden fields are reported as "agreement with 3-model consensus labels", not accuracy.** The intended voters are agent1, agent2 and agent3. '
        f"Available voters: {', '.join(r['labels']['labellers'])}; listings read per voter: {r['labels']['listings_labelled']}; every field valid for all voters: {r['labels']['complete']}. "
        "Two-of-three agrees; when fewer valid votes are available for a listing/field, all available votes must agree. "
        "Single-voter labels are retained with explicit counts; this run must not be described as an independent three-model ground truth. "
        "Malformed lines and invalid fields abstain; disagreements and missing votes are saved for human review. The guide permits empty evidence for IC labels; extractors require a nonempty quote."), "",
        ("Platform proxies: remote_allowed=1 maps to remote, all other values to not_marked_remote (absence is NOT evidence of onsite). "
        "Hybrid/onsite predictions map to not_marked_remote; unknown never counts as a work-mode match. Full four-way work-mode accuracy cannot be measured from these columns. "
        "formatted_work_type is employment type (Full-time/Part-time/etc.), so it supplies no work-location truth. "
        "Seniority maps Internship/Entry level/Associate/Mid-Senior level/Director+Executive to intern/junior/mid/senior/lead; missing values are excluded. "
        "Salary requires each available min/max bound to match within 1%, plus currency and pay_period. A lone med_salary is a point range; missing salary labels are excluded independent of prediction. "
        "Salary macro-F1 uses canonical structured-value classes, so this sparse metric is sensitive to unique ranges. "
        "Wilson intervals describe Bernoulli match rates and non-unknown precision. Macro-F1 uses a seeded 500-resample percentile bootstrap over the classes present in each resample; Wilson intervals do not apply to F1. "
        "Bootstrap intervals cover only the observed cohort/classes and can collapse to [1,1] for perfect predictions; they do not establish population certainty."), "",
        ("Sample is 150 random + 150 keyword-enriched, split 150/150. Aggregate rates are not population estimates. Stratum-specific metrics are in JSON. "
        "The other 1000 are a uniform seeded reservoir excluding the 300, with full source text retained. Labelled sample descriptions were already capped at 6000 chars."), "",
        "## Paired comparison on the same completed test listings", "", "All-fields gpt-oss-20b baseline (full available listing text):", "", _table(r["baseline_test"]), "",
        "Cascade:", "", _table(r["cascade_test_common"]), "",
        f"## Cascade across the evaluated test cohort (n={n_eval})", "", _table(r["cascade_test"]), "",
        ("Failed/capped calls yield unresolved unknown, counted as failures even when the label is unknown. Model-predicted unknown can agree with an unknown label. "
        "The passes_dealbreaker helper rejects unknown and unverified decisions regardless of the allowed-value set. "
        "Known precision excludes unknowns; agreement includes them where a valid label exists. No test labels tune thresholds."), "",
        "## Rare positive-class metrics (`on_call` and `relocation_required` — low confidence)", "",
        ("In the 300-listing gold labels, `on_call` has only 12 `yes` positives and `relocation_required` has only 9 `yes` positives (~95–97% are `unknown`). "
        "Because majority-class agreement can exceed 95% even with weak positive recall, both fields are marked **low-confidence** and reported below on the positive (`yes`) class."), "",
        _pos_table([
            ("Baseline (paired)", r["baseline_test"]),
            ("Cascade (paired)", r["cascade_test_common"]),
            *( [("Cheap T1+T2 only (full test n=150)", r["cheap_only_full_test"])] if "cheap_only_full_test" in r else [] ),
        ]), "",
        "## Tier mix and LLM routing", "", r["t0"], "",
        ("T1 regex/lexicons cover explicit phrases plus conservative IC and full-text absence-unknown rules (for on_call, travel_required, relocation_required; salary_range stays disabled due to >3% val miss rate). "
        "T2 uses fastino/gliner2-base-v1 on CPU (2 Torch threads for all eight fields, 4 for the three platform fields), classification plus evidence spans, "
        "a 3000-character prefix and max_len=512, with 5-fold OOF-checked Platt/isotonic calibration on val where it improves coverage at target precision. "
        "Facts later in a listing can be missed; missing evidence is rejected. "
        "T2 is run on every listing for calibration/diagnostics; its CPU latency must be included in any throughput estimate. "
        "T3 batches only unresolved fields using a per-field input policy: when work_mode or seniority is unresolved it sends title + opening/location context + requirements/qualifications/experience/location sections + work-mode/seniority cue windows, and tight trigger windows for other fields (falling back to trim(3500) if nothing matches). Both systems use the same extraction definitions, strict JSON schema (with temperature/json_object fallback on json_validate_failed), and disk cache."), "",
        "| Field | T0 % | T1 % | T2 % | T3 % | Unresolved % |", "|---|---:|---:|---:|---:|---:|"]
    for f, mix in r["tier_mix_pct"].items():
        lines.append("| "+f+" | "+" | ".join(f"{mix[t]:.1f}" for t in ("t0", "t1", "t2", "t3", "none"))+" |")
    lines += _val_ablation_lines(r)
    lines += _round_comparison_lines(r) or _round2_before_after_lines(r)
    lines += _before_after_lines(r)
    if n_eval < r["n_test"]:
        lines[4:4] = [(f"**Budgeted test subset.** To stay within the shared ~180k gpt-oss-20b token budget, baseline and Tier 3 were evaluated on a seeded subset of "
                       f"n={n_eval} listings (seed={r['test_subset_seed']}) out of the {r['n_test']}-listing test split. "
                       "Threshold tuning still used all n=150 val listings, and cheap-tier diagnostics cover all 300/150 listings."), ""]
    if r["n_paired_complete"] < n_eval:
        lines[4:4] = [(f"**Incomplete LLM coverage.** Only {r['n_paired_complete']}/{n_eval} configured test listings finished with both baseline and cascade. "
                      "Paired estimates use only completed pairs. Whole-cohort cascade scores include unavailable-call failures and do not measure a fully available cascade."), ""]
    if r.get("baseline_available_test") and r["n_test_with_baseline"] > r["n_paired_complete"]:
        lines += ["", "## Additional available baseline outputs", "", (f"These {r['n_test_with_baseline']} completed baseline listings are descriptive only; "
                  "they are not compared against an incomplete cascade as an optimization result."), "", _table(r["baseline_available_test"])]
    lm = r["llm"]
    tok = lm.get("tokens_used", {})
    lines += ["", (f"Field decisions reaching T3: {lm['overall_field_call_rate_pct']:.1f}%. Listings needing a call: {lm['listings_needing_any_call_pct']:.1f}%; successful calls: {lm['listings_successful_call_pct']:.1f}%. "
              f"Baseline completed on {lm['baseline_completed_pct']:.1f}% of evaluated test listings (planned baseline calls on every listing). "
              f"Measured gpt-oss-20b tokens used on test cohort: {tok.get('test_total', 0):,} (grand total incl. holdout: {tok.get('grand_total', tok.get('test_total', 0)):,})."), "",
              "## Measured tokens and estimated cost", "", (f"[Groq model pricing]({PRICE_SOURCE}), checked 2026-12-01: ${PRICE_IN}/1M input and ${PRICE_OUT}/1M output tokens. "
              "The requested [groq.com/pricing](https://groq.com/pricing) redirected to the homepage; rates were verified on the official model page. "
              "No prompt-cache discount assumed. Token averages are measured on identical completed pairs; costs for 1M listings are estimates, exclude CPU/hosting, and are not measured production spend."), "",
              "| System | Paired n | Prompt tokens/listing | Completion tokens/listing | Estimated USD/1M listings |", "|---|---:|---:|---:|---:|"]
    for name in ("baseline", "cascade"):
        m = r["cost"][name]
        if m:
            lines.append(f"| {name} | {m['n_listings']} | {m['prompt_tokens_per_listing']:.1f} | {m['completion_tokens_per_listing']:.1f} | {m['estimated_usd_per_1M_listings']:.2f} |")
    if not r["n_paired_complete"]:
        lines += ["", "No completed pairs: no measured cost comparison is available."]
    if "paired_difference_cascade_minus_baseline" in r:
        lines += ["", "## Paired differences", "", ("Positive agreement deltas favor the cascade. Negative cost deltas favor the cascade. "
                  "Intervals use a seeded listing-pair bootstrap and describe sampling uncertainty in this enriched test set."), "",
                  "| Field | Paired labelled n | Cascade minus baseline agreement | Bootstrap 95% CI |", "|---|---:|---:|---|"]
        for f, delta in r["paired_difference_cascade_minus_baseline"].items():
            lines.append(f"| {f} | {delta['n']} | {_fmt(delta['mean'])} | {_ci(delta['bootstrap_ci95'])} |")
        delta = r["paired_estimated_cost_difference_usd_per_1M_listings"]
        lines += ["", (f"Estimated USD/1M listing difference: {_fmt(delta['mean'])}, bootstrap 95% CI {_ci(delta['bootstrap_ci95'])}. "
                  "Per-system token and estimated-cost intervals are in part_b.json.")]
    lines += ["", "## Latency and evidence faithfulness", "", ("Latencies below are original inference-request durations (cached on rerun), exclude model loading and rate-limit sleeps. "
              "Cached GLiNER timings include 2-thread and 4-thread calls, with per-configuration counts and medians below. "
              "They are not an end-to-end throughput comparison. Raw faithfulness counts quotes before enforcement; exact substring does not prove semantic support. "
              "Invalid quotes are dropped to unknown. Prefix/trim limits are deliberate accuracy tradeoffs."), "", "```json", json.dumps(r["latency_median_s_per_listing"], indent=2), "```", "",
              "```json", json.dumps(r["evidence_faithfulness"], indent=2), "```", "",
              "## Validation thresholds (target precision ≥0.95 for dealbreakers)", "", "| Field | Tier | Target | Calib | Threshold | Accepted val n | Val precision | Target met |", "|---|---|---:|---|---:|---:|---:|---|"]
    for f, reports in r["threshold_report"].items():
        tgt = reports.get("target", 0.95)
        for tier in ("t1", "t2_pos", "t2_unk"):
            x = reports[tier]
            cal = x.get("calibration", "raw")
            lines.append(f"| {f} | {tier} | {tgt:.2f} | {cal} | {x['threshold']} | {x['n']} | {_fmt(x['precision'])} | {x['met']} |")
    lines += ["", ("Threshold 1.01 disables the tier. Thresholds maximize accepted decisions that meet the point precision target on val; "
              "small n and tuned scores do not certify a 0.95 lower confidence bound. T2 positives and unknowns are tuned separately after accepted T1 decisions are removed. "
              "Test non-unknown precision and its Wilson interval above report achieved precision; unknown dealbreakers remain abstentions."), "", "## Where cheap tiers fail", ""]
    for e in r["failure_examples"]:
        lines.append(f"- Job `{e['job_id']}`, {e['title']!r}, {e['field']} at {e['tier']}: predicted `{e['pred']}`, label `{e['gold']}`; "
                     f"confidence={e['confidence']:.3f}; accepted by cascade={e['accepted_by_cascade']}. Evidence: {e['evidence']!r}.")
    lines += ["", "## Platform diagnostics on all 300 labelled listings", "", "These include val and test and are diagnostic only, without an all-LLM comparison."]
    for tier, tab in r["sample_platform_diagnostics"].items():
        lines += ["", tier+":", "", _table(tab)]
    if "large" in r:
        lg = r["large"]
        lines += ["", f"## Uniform other-listing holdout (n={lg['n']}, seed={lg['seed']})", "", (f"T3 cap={lg['t3_call_cap']} listing attempts; attempts={lg['t3_attempts']}; successful calls={lg['t3_calls']}; "
                  f"T3 tokens={lg.get('t3_tokens', {}).get('total', 0):,}; unresolved fields={lg['unresolved_fields_pct']:.1f}%. No all-LLM baseline was run on this holdout; these tables support no large-set speedup/quality claim.")]
        for name, tab in (("Rules", lg["rules"]), ("GLiNER2", lg["gliner"]), ("Capped cascade", lg["scores"])):
            lines += ["", name+":", "", _table(tab)]
    lines += ["", "## Failures and reproduction", "", "```", r["run"]["command"], "```", "", (f"Measured run wall time={r['run']['wall_s']:.1f}s; process peak RSS={r['run']['peak_rss_kib']/1024:.1f} MiB. "
              "Caches under data/cache/llm_b and gliner_b; per-listing evidence, usage and predictions under results/part_b*_predictions.jsonl."), "",
              "LLM failures: "+(json.dumps(r["llm_errors"]) if r["llm_errors"] else "none")+". "
              "Incomplete pairs or votes, noisy platform proxies, sample enrichment, input truncation and model-label correlation limit interpretation. "
              "No claim of production savings or ≥0.95 precision is made beyond the displayed measurements.", "", "![Paired agreement and cascade tier mix](part_b_accuracy_tiers.png)"]
    if "precompute_run" in r:
        p = r["precompute_run"]
        lines += ["", "## Run orchestration", "", (f"A CPU-only worker visited {p['n_sample']} sample and {p['n_large']} other listings with no LLM calls. "
                  f"Its measured wall time was {p['wall_s']:.1f}s and peak RSS was {p['peak_rss_kib']/1024:.1f} MiB. "
                  "Earlier completed responses were reused. "
                  "The final command reused these caches and added the remaining API calls. Its warm-cache wall time is not a cold end-to-end benchmark.")]
    (out / "part_b.md").write_text("\n".join(lines)+"\n")
    import os

    os.environ.setdefault("MPLCONFIGDIR", "/tmp/job-pipeline-part-b-matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fs, x = list(FIELDS), np.arange(len(FIELDS))
    for k, (name, tab, color) in enumerate((("All-LLM baseline", r["baseline_test"], "#cf702b"), ("Cascade", r["cascade_test_common"], "#23688d"))):
        values = [np.nan if tab[f]["accuracy"] is None else tab[f]["accuracy"] for f in fs]
        error = [[max(0, values[i]-(tab[f]["acc_ci95"] or [0, 0])[0]) for i, f in enumerate(fs)],
                 [max(0, (tab[f]["acc_ci95"] or [0, 0])[1]-values[i]) for i, f in enumerate(fs)]]
        axes[0].bar(x+(k-.5)*.38, values, .38, yerr=error, capsize=2, label=name, color=color)
    axes[0].set(title=f"Paired agreement / platform match (n={r['n_paired_complete']})", ylim=(0, 1.08), ylabel="Match rate; Wilson 95% CI")
    bottom = np.zeros(len(fs))
    for tier, color in (("t1", "#23688d"), ("t2", "#74abc2"), ("t3", "#cf702b"), ("none", "#aaa")):
        values = np.array([r["tier_mix_pct"][f][tier] for f in fs])
        axes[1].bar(x, values, bottom=bottom, label=tier, color=color)
        bottom += values
    axes[1].set(title=f"Cascade test tier mix (n={n_eval})", ylabel="Field decisions (%)")
    for ax in axes:
        ax.set_xticks(x, [f.replace("_", "\n") for f in fs], fontsize=7)
        ax.legend(frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "part_b_accuracy_tiers.png", dpi=150)
    plt.close(fig)
    write_handoff_report(r, out)


def write_handoff_report(r, out):
    n_eval = r.get("n_test_eval", r["n_test"])
    subset_note = (f" Seeded LLM test subset: {n_eval}/{r['n_test']} (seed={r['test_subset_seed']})."
                   if n_eval < r["n_test"] else "")
    lines = ["# Part B report", "",
        f"Evaluation date: {r['date']}.{subset_note} Complete paired test listings: {r['n_paired_complete']}/{n_eval}. Cached-only LLM mode: {r.get('cached_only', False)}.", "",
        "## Files", "",
        "- extract/schema.py: field enums, decisions, salary validation, evidence enforcement, and dealbreaker filter.",
        "- extract/rules.py: text-only regex and lexicon extraction.",
        "- extract/gliner_tier.py: float32 GLiNER2 CPU classifications and spans, cached per model and input.",
        "- extract/llm_tier.py: field-focused and trimmed selective extraction, full-text all-fields baseline, strict JSON, disk cache, and rate-limit handling.",
        "- extract/cascade.py: val-only per-field threshold calibration and batched escalation.",
        "- eval/labels/consensus.py: partial/malformed vote validation, consensus, evidence, pairwise Cohen and Fleiss kappa.",
        "- eval/labels/{gold.jsonl,disagreements.jsonl,consensus_report.json}: regenerated label outputs and input hashes.",
        "- eval/eval_fields.py and tests/test_extract.py: evaluation command and focused verification.",
        "- results/part_b.md, part_b.json, part_b_accuracy_tiers.png: full tables, machine-readable results, and chart.",
        "- results/part_b_predictions.jsonl" + (" and part_b_large_predictions.jsonl" if "large" in r else "") + ": auditable per-listing predictions and usage.",
        "- results/part_b_run.log, part_b_cpu_probe.json, part_b_review.md, part_b_environment.json: run evidence, CPU probe, review, and installed versions.", "",
        "## Exact reproduction commands", "", "```sh", "cd /home/abhay/Coding/Personal/job-pipeline",
        ".venv/bin/python -m pytest tests/test_extract.py -q",
        ".venv/bin/ruff check extract/ eval/eval_fields.py eval/labels/consensus.py tests/test_extract.py",
        "wc -l eval/labels/raw/agent2_00.jsonl", ".venv/bin/python -m eval.labels.consensus",
        "OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 " + r["run"]["command"], "```", "",
        ("Model assets must be present or downloadable. GROQ_API_KEY is loaded from .env without printing it. "
        "Successful cached calls reuse their original token counts and inference durations. Reruns do not remeasure those model calls."), "",
        "## Paired test results", "", ("Hidden-field metrics mean agreement with 3-model consensus labels. Platform fields use noisy column proxies. "
        "Wilson intervals describe agreement and non-unknown precision. Macro-F1 intervals use a seeded percentile bootstrap. "
        "on_call and relocation_required are marked low-confidence due to rare positives (~12 and ~9 in 300-listing gold)."), "",
        "All-fields gpt-oss-20b baseline:", "", _table(r["baseline_test"]), "", "Cascade:", "", _table(r["cascade_test_common"]), "",
        "## Rare positive-class metrics (`on_call`, `relocation_required` — low confidence)", "",
        _pos_table([
            ("Baseline (paired)", r["baseline_test"]),
            ("Cascade (paired)", r["cascade_test_common"]),
            *( [("Cheap T1+T2 only (full test n=150)", r["cheap_only_full_test"])] if "cheap_only_full_test" in r else [] ),
        ]), "",
        "## Tokens and estimated list-price cost", "", "| System | Paired n | Prompt tokens/listing | Completion tokens/listing | Estimated USD/1M listings |",
        "|---|---:|---:|---:|---:|"]
    for name in ("baseline", "cascade"):
        cost = r["cost"][name]
        if cost:
            lines.append(f"| {name} | {cost['n_listings']} | {cost['prompt_tokens_per_listing']:.1f} | "
                         f"{cost['completion_tokens_per_listing']:.1f} | {cost['estimated_usd_per_1M_listings']:.2f} |")
    if n_eval < r["n_test"]:
        lines[4:4] = [(f"**Budgeted seeded test subset.** Baseline + Tier 3 were run on a seeded subset of n={n_eval}/{r['n_test']} test listings (seed={r['test_subset_seed']}) "
                       "to stay under the ~180k gpt-oss-20b token budget shared with Part C. Val threshold tuning still used all n=150 listings."), ""]
    if r["n_paired_complete"] < n_eval:
        lines[4:4] = [(f"**The configured LLM comparison is incomplete ({r['n_paired_complete']}/{n_eval}).** Quota/cache coverage limits the displayed paired cohort. "
                      "Unavailable calls are failures, not measured cost savings. The report makes no complete-cohort quality or production-savings claim."), ""]
    if r.get("cached_only"):
        lines += ["", "Resume missing online calls when quota is available:", "", "```sh",
                  "OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 " + r["run"]["command"].replace(" --cached-only", ""), "```"]
    tok = r["llm"].get("tokens_used", {})
    lines += ["", (f"Measured gpt-oss-20b tokens used: test baseline={tok.get('test_baseline_prompt', 0)+tok.get('test_baseline_completion', 0):,}, "
                   f"test T3={tok.get('test_t3_prompt', 0)+tok.get('test_t3_completion', 0):,}, "
                   f"large T3={tok.get('large_t3_total', 0):,}, grand total={tok.get('grand_total', 0):,}. "
                   f"Rates checked 2026-12-01: [Groq official model pricing]({PRICE_SOURCE}), ${PRICE_IN}/1M input and ${PRICE_OUT}/1M output tokens. "
                   "groq.com/pricing redirected to the homepage. Costs are estimates from measured tokens, exclude CPU and hosting, and assume no prompt-cache discount."), "",
              "## Labels, routing, and resource use", "",
              "| Hidden field | Gold n | Available voter counts | Fleiss kappa |", "|---|---:|---|---:|"]
    for f, label in r["labels"]["fields"].items():
        lines.append(f"| {f} | {label['gold_n']} | {label['gold_by_available_voters']} | {_fmt(label['fleiss_kappa'])} |")
    lm = r["llm"]
    lines += ["", (f"Field decisions reaching T3: {lm['overall_field_call_rate_pct']:.1f}%; listings needing any call: "
              f"{lm['listings_needing_any_call_pct']:.1f}%; successful cascade calls: {lm['listings_successful_call_pct']:.1f}%. "
              f"New uncached tokens used in this run: {tok.get('new_uncached_total', 0):,}."), "",
              *_val_ablation_lines(r),
              *(_round_comparison_lines(r) or _round2_before_after_lines(r)),
              *_before_after_lines(r), "",
              "Original inference median seconds:", "", "```json", json.dumps(r["latency_median_s_per_listing"], indent=2), "```", "",
              (f"Evaluation wall time: {r['run']['wall_s']:.1f} seconds. Peak process RSS: {r['run']['peak_rss_kib']/1024:.1f} MiB. "
              "The shared machine and cached inference durations prevent a controlled end-to-end speedup claim.")]
    if "large" in r:
        lg = r["large"]
        lines += ["", f"## Uniform other-listing holdout (n={lg['n']})", "", (f"T3 logical listing-attempt cap: {lg['t3_call_cap']}; "
                  f"attempts: {lg['t3_attempts']}; successful calls: {lg['t3_calls']}; T3 tokens: {lg.get('t3_tokens', {}).get('total', 0):,}; "
                  f"unresolved fields: {lg['unresolved_fields_pct']:.1f}%."), "",
                  _table(lg["scores"]), "", "Rules-only and GLiNER-only tables are in part_b.md. No all-LLM baseline was run on this holdout; these are diagnostic scores."]
    if "precompute_run" in r:
        p = r["precompute_run"]
        lines += ["", "## Orchestration and cache state", "", (f"The CPU-only worker visited {p['n_sample']} sample and {p['n_large']} other listings, "
                  f"with zero LLM calls. Measured worker wall time={p['wall_s']:.1f}s; peak RSS={p['peak_rss_kib']/1024:.1f} MiB. "
                  "It reused earlier completed sample responses. "
                  "The final command reused the resulting caches and added the remaining API calls. "
                  "Final command wall time and RSS describe this warm-cache process, not a cold full-system run. Per-tier latencies remain original recorded inference durations.")]
    lines += ["", "## Caveats and failures", "",
        "- Every retained non-unknown extraction has an exact evidence substring of at most 200 characters. Literal faithfulness does not establish semantic support.",
        "- Unknown dealbreakers never pass passes_dealbreaker(). Model-predicted unknown can agree with an unknown label; unavailable/capped calls are scored as failures.",
        "- `on_call` and `relocation_required` have only 12 and 9 positives in 300-listing gold (and even fewer in the test subset); both are marked low-confidence with positive-class precision/recall reported separately.",
        "- Work mode is remote-flag agreement, not four-way ground truth. Missing remote flags do not prove onsite. formatted_work_type describes employment type.",
        "- Salary scoring checks available bounds within 1%, currency, and period. Missing platform salary and seniority labels are excluded independently of predictions.",
        "- The 300 contain keyword enrichment. Consensus is model agreement, not human-verified truth. Small accepted validation counts do not certify a 0.95 precision lower bound.",
        "- GLiNER sees a 3000-character prefix with max_len=512; T3 uses per-field focused context (requirements/qualifications/experience/location sections + cues when work_mode or seniority is unresolved; tight trigger windows otherwise; falling back to trim(3500)). Late facts without triggers or matching sections can be missed.",
        "- Dynamic int8 GLiNER inference was attempted before a tool-runtime failure and never verified. The final implementation uses the verified float32 CPU path.",
        "- A four-thread eight-field pass reached 2,169,300 KiB peak RSS; a two-thread pass still reached 2,164,772 KiB. These are about 2.06–2.07 GiB, slightly above 2 GiB. A strict 2 GiB cap was not achieved. Eight-field misses use two threads; the smaller platform pass uses four. Historical cache timings retain their original settings.",
        "- The initial independent review completed. A follow-up resume failed and a fresh follow-up timed out without a final report. Accepted findings have focused regression checks; no clean follow-up review is claimed.",
        "- No dependencies, README, lockfiles, labeller inputs, or other parts were changed. No commit was created.",
        "", "LLM failures on test: "+json.dumps(r["llm_errors"])+"."]
    if "large" in r:
        lines.append("LLM failures on the holdout: "+json.dumps(r["large"]["llm_errors"])+".")
    lines += ["", "Verification:", "", "```json", json.dumps(r.get("verification", {"status": "See final verification log."}), indent=2), "```", "",
              "[Full results and failure examples](part_b.md). [Raw result JSON](part_b.json).", ""]
    (out / "part_b_REPORT.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
