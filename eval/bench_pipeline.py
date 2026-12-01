"""Measured Part A ladder. Run with .venv/bin/python -m eval.bench_pipeline."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import resource
import statistics
import subprocess
import sys
import time
from functools import partial
from pathlib import Path

# Bound native pools before importing numpy/Polars; this host is shared.
os.environ.setdefault("POLARS_MAX_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import polars as pl

from pipeline import dedup, embed, hashing, parse
from pipeline import ingest as ingest_mod

ROOT = Path(__file__).resolve().parent.parent
DATA, RES = ROOT / "data", ROOT / "results"
JSON = RES / "part_a.json"
STAGES = ["ingest", "parse", "hash", "dedup", "embed", "stream", "scaling"]
DEFAULT_STAGES = [stage for stage in STAGES if stage != "stream"]


def med(fn, repeats=3):
    times, result = [], None
    for _ in range(repeats):
        start = time.perf_counter()
        result = fn()
        times.append(time.perf_counter() - start)
    med.samples = times
    return statistics.median(times), result


def hardware():
    cpu = next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")), platform.processor())
    ram = int(next(line for line in Path("/proc/meminfo").read_text().splitlines()
                   if line.startswith("MemTotal")).split()[1]) / 1e6
    return f"{cpu}; {os.cpu_count()} logical cores; {ram:.1f} GB RAM; {platform.system()} {platform.release()}; shared host"


def stage_ingest(a, result):
    # Always regenerate deterministic truth, avoiding incomplete predecessor artifacts.
    result["ingest"] = ingest_mod.ingest()


def stage_parse(a, result):
    fetch = parse.fetch_cc(a.parse_n, budget_s=a.cc_budget, workers=2) if a.cc_budget > 0 else {"note": "using cached pages; no fetch requested"}
    pages = parse.load_cc(a.parse_n)
    source = "real cached Common Crawl ATS HTML"
    if len(pages) < 200:
        rows = pl.read_parquet(DATA / "listings.parquet").head(a.parse_n).to_dicts()
        pages, source = parse.render_pages(rows), "SYNTHETIC ATS HTML; seeded 60% JSON-LD fallback"
    reference = [parse.parse_bs4(page) for page in pages]
    out = {"source": source, "pages": len(pages), "fetch": fetch,
           "jsonld_fraction": sum(row["source"] == "jsonld" for row in reference) / len(pages), "rungs": []}
    fields = {"bs4": reference, "sel_ld": [parse.parse_sel_ld(page) for page in pages]}
    for name in ("bs4", "sel_ld"):
        for procs in (1, a.procs):
            elapsed, _ = med(partial(parse.run_rung, name, pages, procs))
            got = fields[name]
            out["rungs"].append({"rung": name, "processes": procs, "seconds": elapsed,
                                 "pages_per_s": len(pages) / elapsed, "repeats": 3, "samples_s": med.samples,
                                 "field_agreement_vs_bs4": sum(row == ref for row, ref in zip(got, reference)) / len(pages)})
    result["parse"] = out


def stage_hash(a, result):
    sample = pl.scan_parquet(DATA / "listings.parquet").select("job_id", "description").head(a.hash_n).collect(engine="streaming")
    texts = sample["description"].to_list()
    rungs = []
    for name, fn, arg in (("loop + sha256", hashing.fp_py_sha256, texts),
                          ("loop + xxh64", hashing.fp_py_xxh, texts),
                          ("Polars normalization + Python xxh64", hashing.fp_polars_xxh, sample),
                          ("Polars normalization + native hash", hashing.fp_polars_native, sample)):
        elapsed, _ = med(partial(fn, arg))
        rungs.append({"rung": name, "seconds": elapsed, "docs_per_s": len(texts) / elapsed, "repeats": 3, "samples_s": med.samples})
    normalized = sample.select(hashing.normalize_expr())["description"].to_list()
    agreement = sum(x == hashing.normalize(y) for x, y in zip(normalized, texts)) / len(texts)
    assert agreement == 1.0, "Hash ladder normalization differs"
    assert hashing.fp_polars_xxh(sample).to_list() == hashing.fp_py_xxh(texts)
    prev = pl.scan_parquet(DATA / "listings.parquet").select("job_id", hashing.normalize_expr().hash(seed=0).alias("fp")).collect(engine="streaming")
    prev.write_parquet(DATA / "hashes_night1.parquet")
    (DATA / "cache" / "part_a_hash_metadata.json").write_text(json.dumps({
        "algorithm": "Polars native hash, seed 0", "polars_version": pl.__version__,
        "normalization": "standalone date/id boilerplate only; lowercase; whitespace", "content_field": "description"}, indent=2))
    elapsed, current = med(lambda: pl.scan_parquet(DATA / "listings_night2.parquet").select("job_id", hashing.normalize_expr().hash(seed=0).alias("fp")).collect(engine="streaming"))
    diff_s, statuses = med(partial(hashing.diff_nights, prev, current))
    statuses.write_parquet(DATA / "night2_status.parquet")
    counts = dict(statuses.group_by("status").len().iter_rows())
    edited = pl.read_parquet(DATA / "edited_ids.parquet")
    caught = statuses.join(edited, on="job_id").filter(pl.col("status") == "changed").height
    result["hash"] = {"sample": len(texts), "rungs": rungs, "normalization_agreement": agreement,
                      "polars_version": pl.__version__, "polars_threads": pl.thread_pool_size(), "night2": {"rows": current.height, "hash_s": elapsed,
                      "diff_s": diff_s, "counts": counts, "pct_skipped": 100 * counts.get("unchanged", 0) / current.height,
                      "edited_recall": caught / edited.height}}


def sample_reposts(night, truth, size):
    positions = {job: i for i, job in enumerate(night["job_id"].to_list())}
    selected_truth = truth.sample(n=min(truth.height, size // 20), seed=0)
    chosen = {positions[job] for pair in selected_truth.iter_rows() for job in pair}
    for i in np.random.default_rng(0).permutation(night.height):
        if len(chosen) >= size:
            break
        chosen.add(int(i))
    return night[sorted(chosen)], selected_truth


def _repost_recall(truth, mapping):
    joined = truth.join(mapping.rename({"job_id": "new_id", "root": "new_root"}), on="new_id").join(
        mapping.rename({"job_id": "original_id", "root": "old_root"}), on="original_id")
    return float((joined["new_root"] == joined["old_root"]).mean())


def checkpoint(result, stage, label):
    result.setdefault("checkpoints", {}).setdefault(stage, {})[label] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    result["projection"] = projection(result)
    temporary = JSON.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2))
    temporary.replace(JSON)
    write_reports(result)
    print(f"  saved {stage}: {label}", flush=True)


def stage_dedup(a, result):
    source = DATA / "listings_night2.parquet"
    with source.open("rb") as handle:
        source_hash = hashlib.file_digest(handle, "sha256").hexdigest()
    spec = {"source_sha256": source_hash, "sample": a.sample, "procs": a.procs,
            "normalization": hashing.LINE_PAT, "num_perm": dedup.NUM_PERM, "k": dedup.K, "scheme": dedup.SCHEME}
    key = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:16]
    cache = DATA / "cache" / "part_a_dedup" / key
    cache.mkdir(parents=True, exist_ok=True)
    if result.get("dedup", {}).get("spec") != spec:
        result["dedup"] = {"spec": spec, "complete": False, "cache": str(cache), "full_rows": []}
    d = result["dedup"]
    ids = pl.read_parquet(source, columns=["job_id"])
    truth = pl.read_parquet(DATA / "repost_truth.parquet")
    checkpoint(result, "dedup", "started")

    if a.dedup_step in ("all", "sample") and not (a.resume and d.get("sample_done")):
        chosen, sample_truth = sample_reposts(ids, truth, min(a.sample, ids.height))
        sample = pl.scan_parquet(source).filter(pl.col("job_id").is_in(chosen["job_id"].to_list())).select("job_id", "description").collect(engine="streaming").sort("job_id")
        sample.write_parquet(cache / "sample.parquet")
        texts = sample["description"].to_list()
        sets = [dedup.shingle_set(text) for text in texts]
        naive_n = min(1000, len(sets))
        naive_s, (exact, comparisons) = dedup.timeit(dedup.exact_pairs_naive, sets[:naive_n], 0.7)
        d.update(sample=len(texts), sample_known_pairs=sample_truth.height, naive_sample=naive_n,
                 exact_pairwise_s=naive_s, pair_comparisons=comparisons,
                 pairwise_16m_hours_ESTIMATE=naive_s * (16_000_000 * 15_999_999) / (naive_n * (naive_n - 1)) / 3600)
        checkpoint(result, "dedup", "Python exact prefix")
        sparse_s, ground = dedup.timeit(dedup.exact_pairs_sparse, sets, dedup.THRESHOLDS)
        assert exact == {(i, j) for i, j in ground[0.7] if j < naive_n}
        for threshold, pairs in ground.items():
            np.save(cache / f"truth_{threshold}.npy", np.asarray(sorted(pairs), dtype=np.int32).reshape(-1, 2))
        del sets
        d["sparse_exact_s"] = sparse_s
        checkpoint(result, "dedup", "blocked sparse exact 5k")
        m = min(2000, len(texts))
        single_s, _ = med(partial(dedup.signatures, texts[:m], 1))
        d["minhash_docs_per_s_1proc"], d["single_signature_samples_s"] = m / single_s, med.samples
        checkpoint(result, "dedup", "single-process calibration")
        parallel_s, _ = med(partial(dedup.signatures, texts[:m], a.procs))
        d["minhash_docs_per_s_mp"], d["parallel_signature_samples_s"] = m / parallel_s, med.samples
        d["signature_repeats"] = 3
        sample_sig_s, sigs = dedup.timeit(dedup.signatures, texts, a.procs)
        d["sample_signature_s"] = sample_sig_s
        positions = {job: i for i, job in enumerate(sample["job_id"].to_list())}
        known = {tuple(sorted((positions[x], positions[y]))) for x, y in sample_truth.iter_rows()}
        d["sample_sensitivity"] = []
        for threshold in dedup.THRESHOLDS:
            for verified in (False, True):
                elapsed, pairs = dedup.timeit(dedup.lsh_pairs, sigs, threshold, verified)
                hits = len(pairs & ground[threshold])
                d["sample_sensitivity"].append({"threshold": threshold, "verified": verified,
                    "true_pairs": len(ground[threshold]), "candidate_pairs": len(pairs),
                    "precision": hits / max(1, len(pairs)), "recall": hits / max(1, len(ground[threshold])),
                    "known_repost_recall": len(pairs & known) / len(known), "seconds": elapsed,
                    "signature_plus_lsh_s": sample_sig_s + elapsed})
                checkpoint(result, "dedup", f"sample LSH {threshold} verified={verified}")
        d["sample_done"] = True
        checkpoint(result, "dedup", "sample complete")

    if a.dedup_step in ("all", "signatures") and not (a.resume and d.get("signatures_done")):
        stats = dedup.signature_file(source, cache / "full.npy", a.procs, resume=a.resume)
        ids.write_parquet(cache / "full_ids.parquet")
        d.update(full_n=ids.height, full_signature_s=stats["seconds"], full_signature_progress=stats, signatures_done=True)
        checkpoint(result, "dedup", "full signatures complete")

    if a.dedup_step in ("all", "incremental") and not (a.resume and d.get("incremental_done")):
        assert d.get("signatures_done"), "Run the signatures step first"
        sig = np.load(cache / "full.npy", mmap_mode="r")
        old_ids = pl.read_parquet(DATA / "listings.parquet", columns=["job_id"])
        positions = {job: i for i, job in enumerate(ids["job_id"].to_list())}
        old_sig = np.lib.format.open_memmap(cache / "old.npy", mode="w+", dtype=np.uint64, shape=(old_ids.height, dedup.NUM_PERM))
        for begin in range(0, old_ids.height, 2048):
            selected = [positions[job] for job in old_ids["job_id"][begin:begin + 2048].to_list()]
            old_sig[begin:begin + len(selected)] = sig[selected]
        edited = pl.read_parquet(DATA / "edited_ids.parquet")["job_id"].to_list()
        old_pos = {job: i for i, job in enumerate(old_ids["job_id"].to_list())}
        edits = pl.scan_parquet(DATA / "listings.parquet").filter(pl.col("job_id").is_in(edited)).select("job_id", "description").collect(engine="streaming")
        old_sig[[old_pos[job] for job in edits["job_id"].to_list()]] = dedup.signatures(edits["description"].to_list(), a.procs)
        old_sig.flush()
        audit_ids = old_ids.filter(~pl.col("job_id").is_in(edited)).sample(n=256, seed=123)["job_id"].to_list()
        audit = pl.scan_parquet(DATA / "listings.parquet").filter(pl.col("job_id").is_in(audit_ids)).select("job_id", "description").collect(engine="streaming")
        audit_sig = dedup.signatures(audit["description"].to_list(), a.procs)
        assert np.array_equal(audit_sig, old_sig[[old_pos[job] for job in audit["job_id"].to_list()]])
        status = pl.read_parquet(DATA / "night2_status.parquet")
        changed_ids = status.filter(pl.col("status") != "unchanged")["job_id"].to_list()
        selection_start = time.perf_counter()
        pl.scan_parquet(source).filter(pl.col("job_id").is_in(changed_ids)).select("job_id", "description").sink_parquet(cache / "changed.parquet")
        selection_s = time.perf_counter() - selection_start
        changed_stats = dedup.signature_file(cache / "changed.parquet", cache / "changed.npy", a.procs, resume=a.resume)
        changed_id_order = pl.read_parquet(cache / "changed.parquet", columns=["job_id"])["job_id"].to_list()
        changed_pos = {job: i for i, job in enumerate(changed_id_order)}
        changed_sig = np.load(cache / "changed.npy", mmap_mode="r")
        assembly_start = time.perf_counter()
        all_ids = ids["job_id"].to_list()
        for begin in range(0, len(all_ids), 2048):
            chunk_ids = all_ids[begin:begin + 2048]
            assembled = np.stack([changed_sig[changed_pos[job]] if job in changed_pos else old_sig[old_pos[job]] for job in chunk_ids])
            assert np.array_equal(assembled, sig[begin:begin + len(chunk_ids)])
        d.update(incremental_rows=len(changed_ids), incremental_s=changed_stats["seconds"] + selection_s + time.perf_counter() - assembly_start,
                 independent_old_text_audit=audit.height, incremental_identical_to_full=True, incremental_done=True)
        checkpoint(result, "dedup", "incremental reuse verified")

    if a.dedup_step in ("all", "canonical"):
        assert d.get("signatures_done"), "Run the signatures step first"
        status = pl.read_parquet(DATA / "night2_status.parquet")
        aligned = ids.join(status.select("job_id", "fp"), on="job_id", maintain_order="left")
        elapsed, exact = med(partial(dedup.exact_hash_dedup, aligned["fp"], aligned["job_id"]))
        mapping = exact.with_columns(pl.col("job_id").min().over("fp").alias("root"))
        d.update(exact_hash_s=elapsed, exact_hash_canonical=int(exact["is_canonical"].sum()),
                 exact_hash_repost_recall=_repost_recall(truth, mapping.select("job_id", "root")), default_threshold=dedup.DEFAULT_THRESHOLD)
        sig = np.load(cache / "full.npy", mmap_mode="r")
        for threshold in (0.7, 0.5, 0.9):
            if a.resume and any(row["threshold"] == threshold for row in d["full_rows"]):
                continue
            elapsed, roots = dedup.timeit(dedup.cluster_signatures, sig, threshold)
            mapping = ids.with_columns(pl.Series("root", roots))
            canonical = mapping.with_columns((pl.col("job_id") == pl.col("job_id").min().over("root")).alias("is_canonical"))
            d["full_rows"] = [row for row in d["full_rows"] if row["threshold"] != threshold]
            d["full_rows"].append({"threshold": threshold, "canonical": int(canonical["is_canonical"].sum()),
                 "seconds": elapsed, "largest_cluster": int(canonical.group_by("root").len()["len"].max()),
                 "known_repost_recall": _repost_recall(truth, mapping)})
            d["full_rows"].sort(key=lambda row: row["threshold"])
            if threshold == dedup.DEFAULT_THRESHOLD:
                canonical.write_parquet(DATA / "canonical_night2.parquet")
            checkpoint(result, "dedup", f"full clustering {threshold}")
        d["canonical_done"] = True
    d["complete"] = all(d.get(step + "_done") for step in ("sample", "signatures", "incremental", "canonical"))
    if d["complete"]:
        cluster_s = next(row["seconds"] for row in d["full_rows"] if row["threshold"] == dedup.DEFAULT_THRESHOLD)
        d["full_signature_cluster_s"] = d["full_signature_s"] + cluster_s
        d["incremental_hash_signature_cluster_s"] = d["incremental_s"] + cluster_s + result["hash"]["night2"]["hash_s"] + result["hash"]["night2"]["diff_s"]
    checkpoint(result, "dedup", "complete" if d["complete"] else a.dedup_step + " step saved")


def stage_embed(a, result):
    cache = DATA / "cache" / "part_a_embed"
    cache.mkdir(parents=True, exist_ok=True)
    night = pl.read_parquet(DATA / "listings_night2.parquet", columns=["job_id", "description"])
    canonical = pl.read_parquet(DATA / "canonical_night2.parquet")
    night = night.join(canonical.select("job_id", "is_canonical"), on="job_id", maintain_order="left")
    rows = night.sample(n=min(a.embed_n, night.height), seed=0)
    rows.write_parquet(cache / "input.parquet")
    index_rows = night.filter(pl.col("is_canonical")).sample(n=min(a.index_n, canonical.filter(pl.col("is_canonical")).height), seed=1)
    index_rows.write_parquet(cache / "index_input.parquet")
    out = {"n": rows.height, "threads": a.threads, "max_tokens": embed.MAX_LEN, "model": embed.MODEL,
           "when": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "input_sha256": hashlib.sha256("\\n".join(rows["description"].to_list()).encode()).hexdigest(),
           "rungs": [], "workers": {}, "reused_workers": {}}
    selected = getattr(a, "embed_engine", "all")
    previous = result.get("embed", {})
    if selected != "all" and (
        not a.resume or not previous.get("complete") or any(
            previous.get(key) != out[key] for key in ("input_sha256", "n", "threads", "max_tokens", "model")
        )
    ):
        raise ValueError("Partial embed runs require --resume and a completed run with identical inputs and settings")
    for engine in ("st", "fp32", "int8"):
        config = {"engine": engine, "threads": a.threads, "repeats": 1,
                  "input": str(cache / "input.parquet"), "index_input": str(cache / "index_input.parquet"),
                  "output": str(cache), "result": str(cache / f"{engine}.json")}
        config_path = cache / "worker.json"
        if selected in ("all", engine):
            config_path.write_text(json.dumps(config))
            print(f"  embedding {engine}: {rows.height} texts, warm-up + one measured run per batch", flush=True)
            subprocess.run([sys.executable, "-m", "pipeline.embed", str(config_path)], check=True, cwd=ROOT)
        worker = json.loads(Path(config["result"]).read_text())
        if selected not in ("all", engine):
            assert all(worker[key] == value for key, value in previous["workers"][engine].items()), "Cached worker differs from completed run"
            out["reused_workers"][engine] = previous.get("reused_workers", {}).get(engine, previous["when"])
            print(f"  reusing verified {engine} measurements from {previous['when']}", flush=True)
        if engine == "int8":
            assert worker["artifact"]["sha256"] == embed.INT8_SHA256, "Cached int8 artifact is stale; rerun int8"
        out["workers"][engine] = {key: worker[key] for key in ("load_s", "peak_rss_mb", "token_ids_sha256", "max_input_tokens", "artifact", "tokenization_audit_s")}
        out["rungs"].extend(worker["rungs"])
        if engine == "int8":
            out["canonical_only"] = worker["canonical_only"]
            out["index_embed_s"] = worker["index_embed_s"]
    assert len({item["token_ids_sha256"] for item in out["workers"].values()}) == 1, "Runtime tokenizations differ"
    out["identical_token_ids_all_backends"] = True
    reference = np.load(cache / "st_64.npy")
    for row in out["rungs"]:
        vectors = np.load(row.pop("vectors"))
        row["mean_cosine_vs_fp32"] = float(np.mean(np.sum(reference * vectors, axis=1)))
        row["recall10_vs_fp32"] = embed.recall_at_k(reference, vectors, a.queries)
    keep = rows["is_canonical"].to_numpy()
    retained = np.load(out["canonical_only"].pop("vectors"))
    out["canonical_only"]["recall10_retained_corpus"] = embed.recall_at_k(reference[keep], retained, a.queries)
    out["canonical_only"]["mean_cosine_vs_fp32"] = float(np.mean(np.sum(reference[keep] * retained, axis=1)))
    out["canonical_only"]["fraction"] = float(np.mean(keep))
    out["quality_queries"] = min(a.queries, rows.height)
    vectors = np.load(cache / "index.npy")
    import hnswlib

    start = time.perf_counter()
    idx = hnswlib.Index(space="cosine", dim=vectors.shape[1])
    idx.init_index(max_elements=len(vectors), ef_construction=200, M=16, random_seed=0)
    idx.set_num_threads(a.threads)
    idx.add_items(vectors, index_rows["job_id"].to_numpy())
    idx.set_ef(100)
    build_s = time.perf_counter() - start
    idx.save_index(str(DATA / "canonical_hnsw.bin"))
    query = vectors[:min(a.queries, len(vectors))]
    latency = []
    for vector in query:
        start = time.perf_counter()
        idx.knn_query(vector[None], k=10)
        latency.append(1000 * (time.perf_counter() - start))
    exact = index_rows["job_id"].to_numpy()[np.argsort(-(query @ vectors.T), axis=1)[:, :10]]
    found = idx.knn_query(query, k=10)[0]
    out["index"] = {"docs": len(vectors), "canonical_total": canonical.filter(pl.col("is_canonical")).height,
                    "build_s": build_s, "query_ms_p50": float(np.median(latency)),
                    "query_ms_p99": float(np.percentile(latency, 99)),
                    "recall10_vs_exact": float(np.mean([len(set(x) & set(y)) / 10 for x, y in zip(exact, found)])),
                    "ids": "real job_id labels; index_input.parquet maps labels to text"}
    out["fp32_hnsw_repeat_recall"] = embed.recall_at_k(reference, reference, a.queries)
    # Publish only after every inference, tokenizer and quality check succeeds.
    out["complete"] = True
    result["embed"] = out


def stage_stream(a, result):
    if not a.resume:
        result.get("round2", {})["stream"] = []
    a.resume = True
    a.scaling_step = "stream"
    stage_scaling(a, result)


def projection(result):
    if not all(stage in result for stage in ("hash", "dedup", "embed")) or not result["dedup"].get("complete") or not result["embed"].get("complete"):
        return None
    h, d, e = (result[stage] for stage in ("hash", "dedup", "embed"))
    changed = 1 - h["night2"]["pct_skipped"] / 100
    keep = e["canonical_only"]["fraction"]
    n = 16_000_000
    parts = {
        "batch1 reference": [n / h["rungs"][0]["docs_per_s"], n / d["minhash_docs_per_s_1proc"], n / e["rungs"][0]["texts_per_s"]],
        "batched baseline": [n / h["rungs"][0]["docs_per_s"], n / d["minhash_docs_per_s_1proc"], n / e["rungs"][1]["texts_per_s"]],
        "incremental optimized": [n / h["rungs"][-1]["docs_per_s"], n * changed / d["minhash_docs_per_s_mp"], n * changed / e["canonical_only"]["effective_listings_per_s"]],
    }
    return {"label": "ESTIMATE of selected compute only, not end-to-end capacity", "listings": n,
            "changed_fraction": changed, "canonical_fraction": keep,
            "assumptions": "Linear compute scaling from measured subsets at 128 tokens, same hardware and process/thread limits. Canonical fraction of all sampled rows assumed for changed/new rows. Excludes HTML fetch/parse, storage, cache read/write, LSH index rebuild/query, cluster invalidation, HNSW updates, model loads and contention changes; LSH memory at 16M has not been demonstrated. No feasibility claim.",
            "hours": {key: {"hash": val[0] / 3600, "signatures": val[1] / 3600, "embed": val[2] / 3600,
                             "selected_compute_total": sum(val) / 3600} for key, val in parts.items()}}


def report(result):
    lines = ["# Part A — measured nightly listing pipeline", "", f"Hardware: {result['hardware']}", "",
             f"UTC run: {result['when']}. Process limit {result['config']['procs']}; model threads {result['config']['threads']}. Shared machine; timings are noisy.", "",
             "Cheap operations: median of 3 runs. Full all-pairs, full-night signatures/clustering and model rungs: one measured run; model warm-up excluded. Model loading and disk reads excluded from rung rates but included in command wall time.", ""]
    def table(headers, rows):
        lines.append("| " + " | ".join(headers) + " |")
        lines.append("|" + "|".join("---" for _ in headers) + "|")
        lines.extend("| " + " | ".join(str(value) for value in row) + " |" for row in rows)
        lines.append("")
    if x := result.get("ingest"):
        lines.extend([f"Night 1: {x['night1']:,}; night 2: {x['night2']:,}; real edits: {x['edited']:,}; held-out new: {x['new']:,}; cosmetic reposts: {x['reposts']:,}. Seed 42. New listings are held out from the public CSV; edits and reposts are simulated, not observed historical events.", ""])
    if x := result.get("parse"):
        lines.extend([f"## HTML ({x['pages']:,} pages)", "", f"Source: **{x['source']}**; {100*x['jsonld_fraction']:.1f}% have JobPosting JSON-LD. All parser rungs use the same bytes. Cache predates this run; its inherited urls.json lists source URLs but does not map each filename to a WARC coordinate. New fetches have manifest.jsonl. Fetch result: `{json.dumps(x['fetch'])}`.", ""])
        baseline = x["rungs"][0]["pages_per_s"]
        table(["rung", "processes", "pages/s", "vs bs4 1 process", "all-field agreement vs bs4"],
              [(r["rung"], r["processes"], f"{r['pages_per_s']:,.1f}", f"{r['pages_per_s']/baseline:.2f}x", f"{r['field_agreement_vs_bs4']:.3f}") for r in x["rungs"]])
        lines.extend(["BeautifulSoup uses lxml with JSON-LD first and text fallback; selectolax locates JSON-LD then json.loads, with its own text fallback. Agreement is a consistency check, not human-labelled extraction accuracy. Multiprocess includes pool startup and result IPC, excludes file reading.", ""])
    if x := result.get("hash"):
        lines.extend([f"## Normalize and hash ({x['sample']:,} descriptions)", ""])
        baseline = x["rungs"][0]["docs_per_s"]
        table(["rung", "docs/s", "speedup"], [(r["rung"], f"{r['docs_per_s']:,.1f}", f"{r['docs_per_s']/baseline:.2f}x") for r in x["rungs"]])
        night = x["night2"]
        lines.extend([f"Python/Polars normalization agreement {x['normalization_agreement']:.3f}; xxh64 values also checked identical. Native Polars hashes use a different algorithm, version {x['polars_version']}; persist version metadata and invalidate on upgrades. Polars uses {x['polars_threads']} native thread(s); Python rungs use one. Volatile posting/reference lines stripped; content dates preserved.", "",
                      f"Night 2: {night['counts']}; **{night['pct_skipped']:.2f}% skipped downstream**. Hash {night['hash_s']:.3f}s + ID/hash join {night['diff_s']:.3f}s. Real-edit detection {night['edited_recall']:.6f}. Hashing is still required for every row; the nightly hash timer includes streaming Parquet reads.", ""])
    if (x := result.get("dedup")) and x.get("complete"):
        lines.extend(["## Dedup", "", f"{x['sample']:,}-row seeded sample, enriched with {x['sample_known_pairs']} known repost pairs. 128-permutation datasketch affine32 MinHash; 3-word shingles; normalized description only (no company/location blocking).", ""])
        table(["exact baseline / signature work", "seconds", "note"], [(f"Python exact all-pairs Jaccard ({x['naive_sample']:,} prefix rows)", f"{x['exact_pairwise_s']:.3f}", f"{x['pair_comparisons']:,} comparisons; prefix only"), ("sparse exact Jaccard", f"{x['sparse_exact_s']:.3f}", f"all {x['sample']:,} rows, all pairs; stronger exact baseline"), ("parallel MinHash signatures", f"{x['sample_signature_s']:.3f}", "add LSH time below")])
        lines.extend([f"Exact Python all-pairs at 16M: **{x['pairwise_16m_hours_ESTIMATE']:,.0f} hours ESTIMATE** from the {x['naive_sample']:,}-row prefix pair-count ratio; no such full run was attempted. Signature rates on identical up-to-2,000-text prefix: 1 process {x['minhash_docs_per_s_1proc']:.1f}/s vs {result['config']['procs']} processes {x['minhash_docs_per_s_mp']:.1f}/s.", ""])
        table(["threshold", "signature filter", "true pairs", "LSH pairs", "precision", "recall", "known repost recall", "signature+LSH s"],
              [(r["threshold"], r["verified"], r["true_pairs"], r["candidate_pairs"], f"{r['precision']:.3f}", f"{r['recall']:.3f}", f"{r['known_repost_recall']:.3f}", f"{r['signature_plus_lsh_s']:.3f}") for r in x["sample_sensitivity"]])
        lines.extend([f"Full night {x['full_n']:,}: exact hash canonical {x['exact_hash_canonical']:,}, known-repost cluster recall {x['exact_hash_repost_recall']:.3f}, group time {x['exact_hash_s']:.3f}s (fingerprinting excluded). Full MinHash signatures {x['full_signature_s']:.3f}s.", ""])
        table(["threshold", "canonical jobs", "known repost cluster recall", "largest cluster", "LSH+cluster seconds"], [(r["threshold"], r["canonical"], f"{r['known_repost_recall']:.3f}", r["largest_cluster"], f"{r['seconds']:.3f}") for r in x["full_rows"]])
        lines.extend([f"Default threshold {x['default_threshold']}. Full LSH verified connectivity is evaluated one band at a time to bound memory; no bucket-star shortcut. Connected components can bridge below-threshold pairs. Canonical = smallest job_id; mappings saved. Sample pair recall and full cluster recall are different metrics.", "",
                      f"Incremental signatures: {x['incremental_rows']:,} changed/new rows, {x['incremental_s']:.3f}s including cache assembly vs full {x['full_signature_s']:.3f}s. Cache assembly checked byte-identical against full night 2; unchanged cache initialized from equivalent night-2 text, then independently verified on {x['independent_old_text_audit']} old-text rows. This is a timed cache-reuse simulation, not a separately timed full night-1 signature run. Full signatures+cluster {x['full_signature_cluster_s']:.3f}s vs incremental hash+diff+signatures+full cluster {x['incremental_hash_signature_cluster_s']:.3f}s. This comparison excludes disk I/O, embedding, parsing and persisted LSH maintenance; it is not full end-to-end latency.", "",
                      "Known repost truth covers only synthetic reposts. Existing duplicates include multi-location advertisements; content-only dedup may merge distinct vacancies. Precision vs exact Jaccard measures lexical agreement, not business identity accuracy.", ""])
    if (x := result.get("embed")) and x.get("complete"):
        lines.extend([f"## Embeddings — {x['model']}", "", f"Embed UTC run: {x['when']}. Same {x['n']:,} seeded texts for every runtime/batch rung; truncation {x['max_tokens']} tokens everywhere; {x['threads']} CPU threads. Input hash `{x['input_sha256']}`. Single measured pass per costly model rung, after 32-text and measured-batch-shape warm-up. No instruction prefix. Additional ONNX fp32 batch-64 rung isolates runtime from batch size. Int8 uses pinned Xenova onnx/model_quantized.onnx; its parent fp32 graph is byte-identical to BAAI's export (SHA256 828e1496d7fabb79cfa4dcd84fa38625c0d3d21da474a00f08db0f559940cf35). FastEmbed's default Qdrant graph was fp16, not int8. ONNX CPU memory arenas disabled in both precisions, batch capped at 64 to bound memory. Models loaded once per runtime, loading excluded; rung timers include tokenization, inference, pooling and normalization; saving vectors is excluded. Actual inference input shapes are audited in JSON; tokenizer IDs match across all backends.", ""])
        base = x["rungs"][0]["texts_per_s"]
        if x.get("reused_workers"):
            lines.extend([f"Verified measurements reused from UTC runs: `{json.dumps(x['reused_workers'])}`. Their inputs and settings match this invocation.", ""])
        table(["rung", "texts", "seconds", "texts/s", "vs batch 1", "cosine vs ST fp32", "recall@10 vs ST fp32", "16M embed h ESTIMATE"],
              [(r["rung"], r["texts"], f"{r['seconds']:.3f}", f"{r['texts_per_s']:.2f}", f"{r['texts_per_s']/base:.2f}x", f"{r['mean_cosine_vs_fp32']:.5f}", f"{r['recall10_vs_fp32']:.3f}", f"{16_000_000/r['texts_per_s']/3600:.2f}") for r in x["rungs"]])
        c = x["canonical_only"]
        table(["rung", "retained / original texts", "seconds", "original listings/s", "vs batch 1", "retained recall@10", "16M embed h ESTIMATE"],
              [(f"int8 batch {c['batch']}, canonical only", f"{c['texts']} / {c['input_listings']}", f"{c['seconds']:.3f}", f"{c['effective_listings_per_s']:.2f}", f"{c['effective_listings_per_s']/base:.2f}x", f"{c['recall10_retained_corpus']:.3f}", f"{16_000_000/c['effective_listings_per_s']/3600:.2f}")])
        lines.extend([f"**Measured canonical-only rung:** retained fraction {c['fraction']:.4f}. Retained-corpus recall@10 compares the same retained IDs in ST fp32 and int8; removed jobs are not in that quality corpus. Canonical embedding rates exclude hashing, signature and clustering cost. Full-rung recall uses {x['quality_queries']:,} self-document queries, excludes self IDs explicitly, hnswlib cosine k=10, ef=200, seed 0, single-threaded insertion. Repeated fp32 index control recall {x['fp32_hnsw_repeat_recall']:.3f}. It measures neighbour stability, not matching relevance; ties/ANN approximation affect scores. Per-rung 16M hours are linear ESTIMATES of embedding compute only on this hardware, with the same length distribution and no I/O, model loading or contention changes; the canonical estimate assumes the measured retained fraction. They are not measured nightly capacity.", ""])
        i = x["index"]
        lines.extend([f"HNSW saved at data/canonical_hnsw.bin over a documented random subset of {i['docs']:,}/{i['canonical_total']:,} canonical jobs; real job IDs as labels. Quantized embedding {x['index_embed_s']:.3f}s; build {i['build_s']:.3f}s; query p50/p99 {i['query_ms_p50']:.3f}/{i['query_ms_p99']:.3f} ms; recall@10 vs brute force {i['recall10_vs_exact']:.3f} (includes self, ef=100). Worker peak RSS MB and cold setup times: `{json.dumps(x['workers'])}`.", ""])
    if x := result.get("stream"):
        lines.extend(["## Queue stages (stretch)", "", f"`{json.dumps(x)}`", "", "Same hash, MinHash and quantized embedding work in both modes. Bounded queues overlap stage work; all intermediate outputs and final embeddings checked equal. Reused models/pool, 3 repeats, warm-up excluded. This is an in-memory micro-pipeline without global dedup or incremental indexing, not production nightly end-to-end time.", ""])
    if x := (result.get("earlier_projection") or projection(result)):
        lines.extend(["## 16M/night — ESTIMATE", "", x["label"] + ". " + x["assumptions"], "", f"Changed/new fraction {x['changed_fraction']:.4f}; canonical fraction {x['canonical_fraction']:.4f}.", ""])
        table(["pipeline", "hash h", "signatures h", "embed h", "selected compute h"], [(name, *(f"{row[key]:.2f}" for key in ("hash", "signatures", "embed", "selected_compute_total"))) for name, row in x["hours"].items()])
        lines.extend(["Batch 1 is the requested reference rung. The batch-64 baseline is a practical comparator; batching, quantization and incremental processing have separate measured effects above. Estimates do not establish that one machine can process 16M listings within a night.", ""])
    lines.extend([f"Whole-command wall time {result.get('wall_s', 0):.1f}s. Parent peak RSS {result.get('peak_rss_mb', 0):.1f} MB. Stage timings: `{json.dumps(result.get('stage_wall_s', {}))}`.", ""])
    if result.get("round2"):
        lines = [lines[0], "", *round2_report(result), "## Earlier throttled measurements (retained)", "", *lines[2:]]
    (RES / "part_a.md").write_text("\n".join(lines))


def charts(result):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, stage, rate, label in zip(axes, ("parse", "hash", "embed"), ("pages_per_s", "docs_per_s", "texts_per_s"), ("pages/s", "descriptions/s", "texts/s")):
        rows = result.get(stage, {}).get("rungs", [])
        if rows:
            names = [row["rung"] + (f" ({row['processes']}p)" if "processes" in row else "") for row in rows]
            names = [name.replace("Polars normalization", "Polars").replace("Python", "Py") for name in names]
            ax.barh(names, [row[rate] for row in rows], color="#337d91")
            ax.invert_yaxis()
            ax.set_xlabel(label)
            ax.set_title(stage.capitalize() + " — measured")
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(RES / "part_a_throughput.png", dpi=150)
    plt.close(fig)
    if (d := result.get("dedup")) and d.get("sample_sensitivity"):
        fig, ax = plt.subplots(figsize=(6, 4))
        for verified in (False, True):
            rows = [row for row in d["sample_sensitivity"] if row["verified"] == verified]
            ax.plot([r["recall"] for r in rows], [r["precision"] for r in rows], "o-", label="signature filter" if verified else "raw LSH")
            for row in rows:
                ax.annotate(str(row["threshold"]), (row["recall"], row["precision"]), xytext=(4, 4), textcoords="offset points")
        ax.set(xlabel="Pair recall vs exact Jaccard", ylabel="Pair precision vs exact Jaccard", title=f"LSH — measured on {d['sample']:,} rows", xlim=(0, 1.05), ylim=(0, 1.05))
        ax.legend()
        fig.tight_layout()
        fig.savefig(RES / "part_a_dedup.png", dpi=150)
        plt.close(fig)


    round2_charts(result)


def round2_charts(result):
    r = result.get("round2")
    if not r:
        return
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    plots = [(axes[0, 0], "hash", "Normalize/hash, 5k rows"),
             (axes[0, 1], "signature", "MinHash, 2k rows"),
             (axes[0, 2], "parse", "Parse, 1,763 real pages")]
    for ax, kind, title in plots:
        families = [(kind, "")]
        if kind == "signature":
            families = [("signature", ""), ("signature64", "")]
        if kind == "parse":
            families = [("parse", "bs4"), ("parse", "sel_ld")]
        for family, parser in families:
            rows = sorted((x for x in r["scaling"] if x["kind"] == family and x["parser"] == parser), key=lambda x: x["workers"])
            if not rows:
                continue
            rates = [x["rate"] for x in rows]
            low = [x["rate"] - x["samples"][0]["n"] / x["max_s"] for x in rows]
            high = [x["samples"][0]["n"] / x["min_s"] - x["rate"] for x in rows]
            ax.errorbar([x["workers"] for x in rows], rates, yerr=[low, high], marker="o", capsize=3,
                        label=parser or ("chunk64" if family == "signature64" else "chunk256" if kind == "signature" else "Polars"))
        ax.set(title=title, xlabel="Threads / processes", ylabel="Rows or pages / s", xticks=[1, 2, 4, 6, 8, 12])
        ax.legend()
    ax = axes[1, 0]
    for engine in ("fp32", "int8"):
        rows = sorted((x for x in r["embed"] if x["engine"] == engine), key=lambda x: x["threads"])
        if rows:
            ax.errorbar([x["threads"] for x in rows], [x["rate"] for x in rows],
                        yerr=[[x["rate"] - 200/x["max_s"] for x in rows],
                              [200/x["min_s"] - x["rate"] for x in rows]], marker="o", capsize=3, label=engine)
    ax.set(title="Embed thread probe, 200 texts", xlabel="Intra-op threads", ylabel="Texts / s")
    if r["embed"]:
        ax.legend()
    ax = axes[1, 1]
    rows = r["stream"]
    if rows:
        ax.bar([x["key"] for x in rows], [x["seconds"] for x in rows], color=["#607d8b", "#337d91"])
        ax.errorbar([x["key"] for x in rows], [x["seconds"] for x in rows],
                    yerr=[[x["seconds"]-x["min_s"] for x in rows], [x["max_s"]-x["seconds"] for x in rows]], fmt="none", color="black", capsize=5)
    ax.set(title="Four-stage night2 subset", ylabel="Seconds, median and range")
    ax.tick_params(axis="x", labelrotation=15)
    ax = axes[1, 2]
    for row in r.get("full_embed", []):
        ax.scatter(row["recall10_vs_onnx_fp32"], row["rate"], s=70)
        right_label = row["engine"] == "int8" and row["threads"] == r["physical_cores"]
        offset = (8, 10) if right_label else (-8, -16 if row["engine"] == "int8" else 10)
        ax.annotate(f"{row['engine']}, {row['threads']} threads", (row["recall10_vs_onnx_fp32"], row["rate"]),
                    xytext=offset, textcoords="offset points", ha="left" if right_label else "right")
    ax.set(title="Full 2k corpus: throughput and recall", xlabel="Recall@10 vs ONNX fp32", ylabel="Texts / s", xlim=(0.7, 1.03))
    if r.get("full_embed"):
        ax.set_ylim(0, max(row["rate"] for row in r["full_embed"]) * 1.2)
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Part A round 2 — measured; error bars show observed ranges")
    fig.tight_layout()
    fig.savefig(RES / "part_a_scaling.png", dpi=150)
    plt.close(fig)


def write_reports(result):
    report(result)
    completed = [stage for stage in ("ingest", "parse", "hash") if stage in result]
    completed += [stage for stage in ("dedup", "embed") if result.get(stage, {}).get("complete")]
    if "stream" in result:
        completed.append("stream")
    if result.get("round2", {}).get("complete"):
        completed.extend(["stream", "scaling"])
    pending = [stage for stage in STAGES if stage not in completed]
    prefix = ["# Part A verification and reproduce record", "", "Verified stages: " + ", ".join(completed) + ".",
              "Pending/unverified: " + (", ".join(pending) if pending else "none") + ".", "",
              "Files: pipeline/{ingest,parse,hashing,dedup,embed,stream}.py, eval/bench_pipeline.py, tests/test_pipeline.py; results/part_a.md, part_a.json and part_a_*.png. Generated data/caches are gitignored. README and dependency files were not edited; no commit made.", "",
              "Reproduce a fresh complete benchmark: `.venv/bin/python -m eval.bench_pipeline`. Resume remaining stages: `.venv/bin/python -m eval.bench_pipeline --stages dedup embed stream --resume`. Each stage runs in its own process and each dedup/model substep checkpoints results; signature chunks also persist on disk.", "",
              "Focused checks: `.venv/bin/python -m pytest tests/test_pipeline.py -q`; `.venv/bin/ruff check pipeline eval/bench_pipeline.py tests/test_pipeline.py`.", "",
              "Checkpoints: `" + json.dumps(result.get("checkpoints", {})) + "`", "",
              "Verification: `" + json.dumps(result.get("verification", {})) + "`", ""]
    if result.get("round2"):
        prefix = ["# Part A round 2 — verification and reproduction", "",
                  "Changed in round 2: pipeline/stream.py, eval/bench_pipeline.py, tests/test_pipeline.py; results/part_a.md, part_a.json, part_a_REPORT.md, part_a_throughput.png, part_a_dedup.png and new part_a_scaling.png. Models, vectors, HTML and worker configs are under gitignored data/. No README, dependency manifest or lockfile edits; no commit.", "",
                  "Run from /home/abhay/Coding/Personal/job-pipeline. The existing night1/night2, canonical/status data and model caches are required. Fresh round-2 measurements retain the earlier results and reset only round2; --resume validates source hashes and settings before reusing samples.", "",
                  "```bash",
                  "while kill -0 73046 2>/dev/null || pgrep -f '^([^ ]*/)?python(3(\\.12)?)? (-u -m eval\\.eval_attacks|-m eval\\.eval_fields)( |$)' >/dev/null; do sleep 30; done",
                  "MPLCONFIGDIR=/tmp/part_a_matplotlib .venv/bin/python -u -m eval.bench_pipeline --stages scaling --stream-n 4096",
                  "# Resume interrupted work without retiming completed samples:",
                  "MPLCONFIGDIR=/tmp/part_a_matplotlib .venv/bin/python -u -m eval.bench_pipeline --stages scaling --stream-n 4096 --resume",
                  "# Exact phased commands used in this session:",
                  ".venv/bin/python -u -m eval.bench_pipeline --stages scaling --scaling-step cheap --resume",
                  "MPLCONFIGDIR=/tmp/part_a_matplotlib .venv/bin/python -u -m eval.bench_pipeline --stages scaling --scaling-step tune --resume",
                  "MPLCONFIGDIR=/tmp/part_a_matplotlib .venv/bin/python -u -m eval.bench_pipeline --stages scaling --scaling-step embed --resume",
                  "MPLCONFIGDIR=/tmp/part_a_matplotlib .venv/bin/python -u -m eval.bench_pipeline --stages scaling --scaling-step stream --resume",
                  "MPLCONFIGDIR=/tmp/part_a_matplotlib .venv/bin/python -u -m eval.bench_pipeline --stages scaling --scaling-step validate --resume",
                  "MPLCONFIGDIR=/tmp/part_a_matplotlib .venv/bin/python -u -m eval.bench_pipeline --stages scaling --scaling-step diagnose --resume",
                  ".venv/bin/python -m pytest tests/test_pipeline.py -q",
                  ".venv/bin/ruff check pipeline eval/bench_pipeline.py tests/test_pipeline.py", "```", "",
                  "Cheap operations: every worker's full config and output are in data/cache/part_a_round2/<label>/{config,result}.json. To reproduce an individual worker exactly: .venv/bin/python -m eval.bench_pipeline --scaling-worker <config.json>, with POLARS_MAX_THREADS set to that hash config's workers (otherwise1), OPENBLAS_NUM_THREADS=1, OMP_NUM_THREADS=1, TOKENIZERS_PARALLELISM=false, HF_HUB_OFFLINE=1. Outer interpreter startup is excluded; parse/MinHash pool startup is included in their rung timers. Stream setup_s includes full-subset warm-up and model/pool startup.", "",
                  "The previous precision-diagnosis report is archived at data/cache/part_a_round2/previous_REPORT.md. Earlier stage rungs remain unchanged in JSON. Independent read-only review used routed agent1. Confirmed issues fixed before stream timing: complete warm-up, source/settings validation, non-resume reset, meaningful memory accounting, core-budget comparison and queue interrupt propagation. Source-only parse-label checks and resident input/sink memory limits are explicit in the results. No full-night embedding-equivalence claim is made for int8 batches with different compositions.", "",
                  "Verification: " + json.dumps(result.get("round2", {}).get("verification", {})), "",
                  "Failures/caveats:\n\n" + "\n".join("- " + item for item in result.get("round2", {}).get("failures_and_caveats", [])), "",
                  "Round 2 complete: " + str(result["round2"].get("complete", False)) + ". All measured tables, load ranges, quality scores and estimates follow.", ""]
    (RES / "part_a_REPORT.md").write_text("\n".join(prefix) + "\n" + (RES / "part_a.md").read_text())


def round2_projection(result):
    r = result.get("round2", {})
    if len(r.get("full_embed", [])) < 2 or not r.get("incremental_counts"):
        return None
    n = 16_000_000
    counts = r["incremental_counts"]
    changed = counts["changed_new"] / counts["listings"]
    retained = counts["changed_new_canonical"] / counts["listings"]
    hash_best = max((x for x in r["scaling"] if x["kind"] == "hash"), key=lambda x: x["rate"])
    sig_best = max((x for x in r["scaling"] if x["kind"].startswith("signature")), key=lambda x: x["rate"])
    hash_one = next(x for x in r["scaling"] if x["kind"] == "hash" and x["workers"] == 1)
    sig_one = next(x for x in r["scaling"] if x["kind"] == "signature" and x["workers"] == 1)
    fp32 = max((x for x in r["full_embed"] if x["engine"] == "fp32"), key=lambda x: x["rate"])
    int8 = max((x for x in r["full_embed"] if x["engine"] == "int8"), key=lambda x: x["rate"])
    old = result["embed"]["rungs"][1]["texts_per_s"]
    variants = [
        ("earlier throttled ST batch64, all rows", result["hash"]["rungs"][0]["docs_per_s"], result["dedup"]["minhash_docs_per_s_1proc"], old, 1, 1),
        ("current rerun fp32, all rows", hash_one["rate"], sig_one["rate"], fp32["rate"], 1, 1),
        ("best measured int8, all rows", hash_best["rate"], sig_best["rate"], int8["rate"], 1, 1),
        ("incremental int8, changed/new canonical", hash_best["rate"], sig_best["rate"], int8["rate"], changed, retained),
        ("incremental fp32, changed/new canonical", hash_best["rate"], sig_best["rate"], fp32["rate"], changed, retained),
    ]
    rows = []
    for label, h, s, e, sig_fraction, embed_fraction in variants:
        hash_h, sig_h, embed_h = n / h / 3600, n * sig_fraction / s / 3600, n * embed_fraction / e / 3600
        rows.append({"variant": label, "embedded_listings": n * embed_fraction,
                     "hash_h": hash_h, "signature_h": sig_h, "embed_h": embed_h,
                     "selected_compute_h": hash_h + sig_h + embed_h})
    return {"label": "ESTIMATE, selected compute only", "listings": n,
            "changed_new_fraction": changed, "changed_new_canonical_fraction_of_all": retained,
            "conditional_canonical_fraction": retained / changed,
            "best_hash_threads": hash_best["workers"], "best_signature_processes": sig_best["workers"],
            "best_signature_chunk": 64 if sig_best["kind"] == "signature64" else 256,
            "embed_threads": {"fp32": fp32["threads"], "int8": int8["threads"]}, "rows": rows}


def round2_report(result):
    r = result.get("round2", {})
    if not r:
        return []
    lines = ["## Round 2: measured scaling and queued stages", "",
             (f"Run started {r['when']['utc']}; {r['physical_cores']} exposed physical cores, {r['logical_cores']} logical CPUs (WSL topology). "
             "Earlier throttled rungs are retained below. Scaling curves and queue comparisons use the same inputs within each table and five measured passes per configuration, "
             "alternating forward/reverse configuration order; median and full range are reported. Full-corpus model validations are single passes, shown separately. Model sessions are isolated and warmed; batch64, 128-token cap, CPU arenas off in both precisions."), "",
             ("The requested PID/process wait loop returned before timing. Process visibility is restricted to each command sandbox, so this does not establish host-wide quiescence. "
             "Host load is recorded next to every sample in JSON and summarized below; clock speed, thermals and other namespaces are uncontrolled. Earlier-vs-new timings mix load conditions and are not an isolated thread-count speedup."), ""]

    def table(headers, values):
        lines.extend(["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"])
        lines.extend("| " + " | ".join(map(str, row)) + " |" for row in values)
        lines.append("")

    def load_range(samples):
        loads = [s[key]["loadavg"][0] for s in samples for key in ("load_before", "load_after")]
        return f"{min(loads):.2f}–{max(loads):.2f}"

    completed_rows = [row for row in r["scaling"] if row["repeats"] == 5]
    bs4_one = next((row for row in completed_rows if row["kind"] == "parse" and row["parser"] == "bs4" and row["workers"] == 1), None)
    fast_rows = [row for row in completed_rows if row["kind"] == "parse" and row["parser"] == "sel_ld"]
    if bs4_one and fast_rows:
        fastest = max(fast_rows, key=lambda row: row["rate"])
        lines.extend([(f"Current measured parser comparison: bs4/one process {bs4_one['seconds']:.3f}s → selectolax JSON-LD/{fastest['workers']} processes {fastest['seconds']:.3f}s, "
                      f"{bs4_one['seconds']/fastest['seconds']:.2f}x on identical cached pages. This combines the parser change and worker scaling; their individual rungs follow."), ""])
    hash_rows = [row for row in completed_rows if row["kind"] == "hash"]
    if len(hash_rows) > 1:
        one = next(row for row in hash_rows if row["workers"] == 1)
        best = max(hash_rows, key=lambda row: row["rate"])
        overlap = max(one["min_s"], best["min_s"]) <= min(one["max_s"], best["max_s"])
        lines.extend([f"Polars thread-count-only best median ratio {one['seconds']/best['seconds']:.2f}x. "
                      + ("Ranges overlap: no stable threading benefit established on this 5k-row input." if overlap else "Ranges are separated in this run."), ""])
    for kind, label, unit in (("hash", "Polars normalize + native hash, 5,000 original descriptions", "docs/s"),
                               ("signature", "MinHash signatures, same 2,000 embedding-input descriptions, chunk256", "docs/s"),
                               ("signature64", "MinHash signatures, identical descriptions, chunk64 tuning", "docs/s"),
                               ("parse", "Parsing, same 1,763 cached real Common Crawl pages", "pages/s")):
        rows = [x for x in r["scaling"] if x["kind"] == kind]
        if not rows:
            continue
        lines.extend([f"### {label}", ""])
        values = []
        for row in rows:
            base = next(x for x in rows if x["workers"] == 1 and x["parser"] == row["parser"])
            values.append((row["parser"] or kind, row["workers"], f"{row['seconds']:.4f}",
                           f"{row['min_s']:.4f}–{row['max_s']:.4f}", f"{row['rate']:.1f}",
                           f"{base['seconds']/row['seconds']:.2f}x", load_range(row["samples"])))
        table(["method", "threads / processes", "median s", "range s", unit, "vs same method 1", "host load1 range"], values)
    lines.extend([("Each scaling rung changes only the worker count within its method/chunk family. Polars hashes and MinHash signatures are byte-identical across worker counts. "
                  "Parse pool startup/IPC are included; file reads are excluded, as in the original parser rungs. All fields are computed by each parser; the timed worker returns source labels, "
                  "which are checked for every page. The earlier all-field parser agreement audit remains below. Hash/signature timers exclude Parquet reads. "
                  "At chunk256 the 2,000-row signature probe creates only eight work items, so twelve processes cannot all receive a task. The chunk64 curve tests this scheduling limit separately. "
                  "These small-input measurements include multiprocessing startup; full-night steady-state rates can differ. A speedup whose timing ranges overlap is treated as inconclusive."), ""])
    if r["embed"]:
        lines.extend(["### Embedding thread scaling, same 200-text prefix", ""])
        values = []
        for row in r["embed"]:
            base = next(x for x in r["embed"] if x["engine"] == row["engine"] and x["threads"] == 1)
            quality = [x["recall10_vs_onnx_fp32"] for x in row["samples"]]
            values.append((row["engine"], row["threads"], f"{row['seconds']:.3f}",
                           f"{statistics.median(s['cpu_seconds'][0] for s in row['samples']):.3f}", f"{row['min_s']:.3f}–{row['max_s']:.3f}",
                           f"{row['rate']:.2f}", f"{base['seconds']/row['seconds']:.2f}x", f"{min(quality):.4f}–{max(quality):.4f}",
                           f"{max(x['peak_rss_mib'] for x in row['samples']):.1f}", load_range(row["samples"])))
        table(["precision", "intra-op threads", "median wall s", "median CPU s", "range s", "texts/s", "vs same precision 1", "recall@10 vs ONNX fp32", "peak MiB", "host load1"], values)
        lines.extend([("Five independent warmed sessions per setting; first 200 rows of the original seeded 2,000-row corpus, not a separately selected corpus. "
                      "Quality uses the same corpus-document queries, removes self IDs, k10, HNSW ef200/seed0/single-thread insertion. Reference is cached ONNX fp32 with identical token IDs. "
                      "Neighbor stability is not job-match relevance. Different corpus sizes have different recall values. The two-thread control reruns the previous setting under current load; "
                      "the six-thread setting tests exposed physical cores. fp32 with more threads is the measured quality-preserving variant; integer precision may change neighbors. "
                      "CPU seconds include native inference threads. Scaling is sublinear: added threads can consume substantially more CPU time for modest wall-time savings. "
                      "The exact microarchitectural reason was not isolated; no memory-bandwidth or cache-bottleneck claim is made."), ""])
    if r.get("full_embed"):
        lines.extend(["### Matched precision/thread checks, full original 2,000-text corpus", "",
                      ("Two threads and exposed physical cores are validated on the full corpus in each precision. One warmed pass per setting; the best observed full rates drive the estimates. "
                      "This validation is a single observation and cannot establish a stable difference by itself."), ""])
        fp_rates = {x["threads"]: x["rate"] for x in r["full_embed"] if x["engine"] == "fp32"}
        table(["precision", "threads", "seconds", "texts/s", "vs fp32, same threads", "recall@10 vs ONNX fp32", "recall@10 vs ST fp32", "peak MiB", "host load1"],
              [(x["engine"], x["threads"], f"{x['rungs'][0]['seconds']:.3f}", f"{x['rate']:.2f}", (f"{x['rate']/fp_rates[x['threads']]:.2f}x" if x["threads"] in fp_rates else "unmatched"),
                f"{x['recall10_vs_onnx_fp32']:.4f}", f"{x['recall10_vs_st_fp32']:.4f}", f"{x['peak_rss_mb']:.1f}", load_range([x])) for x in sorted(r["full_embed"], key=lambda row: (row["threads"], row["engine"]))])
    if r["stream"]:
        lines.extend(["### Queue-connected parse → normalize/hash/skip → signatures → embed canonical", "",
                      ("Seed42 sample of night2; ATS-style JSON-LD HTML rendered from public descriptions (SYNTHETIC HTML, not fetched historical pages). "
                      "Prior hashes are prepared from equivalently rendered/parsed night1 pages, avoiding false changes caused by HTML text cleanup. "
                      "The persisted full-night canonical map is shared by both modes; only changed/new canonical IDs reach embedding. Parsing and hashing still process every input. "
                      "The timer spans all four stages and consumes every output; file reads, synthetic rendering, model/pool initialization and warm-up are excluded. "
                      "This is end-to-end stage execution with warm resources, not fetch-to-persist latency. Startup is recorded separately."), ""])
        table(["mode", "pool / model threads", "median s", "range s", "peak process-tree MiB", "max live-process HWM MiB", "parsed / signed / embedded", "host load1"],
              [(x["key"], f"{x['procs']} / {x['threads']}", f"{x['seconds']:.3f}", f"{x['min_s']:.3f}–{x['max_s']:.3f}",
                f"{max(s['tree_peak_rss_mib'] for s in x['samples']):.1f}", f"{max(s['max_process_peak_rss_mib'] for s in x['samples']):.1f}",
                " / ".join(str(v) for v in x["samples"][0]["counts"].values()), load_range(x["samples"])) for x in r["stream"]])
        for setting in dict.fromkeys(row["setting"] for row in r["stream"]):
            pair = [row for row in r["stream"] if row["setting"] == setting]
            if len(pair) != 2:
                continue
            completion = next(x for x in pair if x["key"].startswith("completion"))
            queued = next(x for x in pair if x["key"].startswith("queued"))
            overlap = max(completion["min_s"], queued["min_s"]) <= min(completion["max_s"], queued["max_s"])
            lines.extend([f"{setting}: median completion/queue ratio {completion['seconds']/queued['seconds']:.3f}x. "
                          + ("Timing ranges overlap: no stable streaming benefit established." if overlap else "The timing ranges are separated in this five-pass run.") + " "
                          f"Configuration: {queued['procs']} spawned pool processes, {queued['threads']} embedding threads, {queued['engine']}, chunk{queued['chunk']}, queue capacity2.", ""])
        lines.extend([("The isolated setting uses five-pass probe-selected stage optima; the budget setting caps the sum of pool processes and embedding threads at exposed physical cores. "
                      "Within each setting both modes have byte-identical ordered IDs, hashes, signatures and vectors across all runs. "
                      "Full-subset warm-up primes every actual embedding batch shape and pool task path before timing. "
                      "Process-tree RSS is sampled every20ms and sums RSS (shared pages can be counted twice). The individual-process column uses kernel /proc VmHWM for live processes, including setup. "
                      "Raw ru_maxrss remains in JSON but can inherit pre-exec high-water marks and is not used for streaming memory comparisons. "
                      "Inputs and sink outputs stay resident in both modes, so this does not demonstrate out-of-core source or sink memory savings. "
                      "The LSH lookup/rebuild, canonical-map maintenance and downstream index persistence are outside this experiment."), ""])
    if r.get("diagnostic_findings"):
        lines.extend(["### Limiter evidence, outside headline timers", "",
                      " ".join(r["diagnostic_findings"]), ""])
    if p := round2_projection(result):
        lines.extend(["### 16M/night incremental compute — ESTIMATE", "",
                      (f"Empirical night2 changed/new fraction {p['changed_new_fraction']:.6f}; canonical among changed/new {p['conditional_canonical_fraction']:.6f}. "
                      f"Together {p['changed_new_canonical_fraction_of_all']:.6f} of all listings are embedded per night. "
                      "This uses the measured joint status/canonical count, rather than assuming duplicates are distributed independently of changes. "
                      f"Selected settings: hash {p['best_hash_threads']} threads; signatures {p['best_signature_processes']} processes/chunk{p['best_signature_chunk']}; embedding threads {p['embed_threads']}."), ""])
        table(["variant", "embedded/night ESTIMATE", "hash h", "signature h", "embed h", "selected compute h"],
              [(x["variant"], f"{x['embedded_listings']:,.0f}", f"{x['hash_h']:.2f}", f"{x['signature_h']:.2f}", f"{x['embed_h']:.2f}",
                f"{x['selected_compute_h']:.2f}") for x in p["rows"]])
        lines.extend([("All values are linear ESTIMATES on this 6-physical/12-logical-CPU WSL machine, with the measured length distribution, batch64 and 128-token cap. "
                      "Rungs execute serially in the arithmetic; no additional streaming multiplier is assumed. Full rates include tokenization, inference, pooling and normalization. "
                      "Hash rates come from 5,000 rows, signature rates from 2,000, and embedding rates from the full 2,000-row validation. "
                      "These estimates exclude HTML fetching/parsing, storage and network I/O, cache assembly, model loading, persisted LSH updates/reclustering, representative invalidations, "
                      "HNSW updates and drift in load or text length. Canonical changes can require reembedding additional representatives; no full incremental index-maintenance implementation is measured. "
                      "No dollar cost is measured: this is CPU elapsed-time cost only, with no feasibility claim for 16M nightly capacity. "
                      "The earlier ST baseline is historical and confounded by load; the current fp32/all-row and incremental fp32 rows provide stronger practical comparators."), ""])
    return lines


def load_snapshot():
    return {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "loadavg": list(os.getloadavg()),
            "uptime": subprocess.check_output(["uptime"], text=True).strip()}


def physical_cores():
    # WSL topology, not the host CPU's marketing core count.
    pairs = set()
    for cpu in os.sched_getaffinity(0):
        root = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        pairs.add(((root / "physical_package_id").read_text().strip(),
                   (root / "core_id").read_text().strip()))
    return len(pairs)


def output_digest(items):
    digest = hashlib.sha256()
    for item in items:
        for key in ("ids", "hashes", "changed_ids", "signatures", "embed_ids", "embeddings"):
            value = np.asarray(item[key])
            digest.update(key.encode())
            digest.update(str(value.shape).encode())
            digest.update(value.tobytes())
    return digest.hexdigest()


def tree_rss_mib(pid):
    """Sum resident pages of live descendants; shared pages may be double counted."""
    try:
        pages = int(Path(f"/proc/{pid}/statm").read_text().split()[1])
        children = Path(f"/proc/{pid}/task/{pid}/children").read_text().split()
        return pages * os.sysconf("SC_PAGE_SIZE") / 2**20 + sum(tree_rss_mib(int(child)) for child in children)
    except (FileNotFoundError, ProcessLookupError, StopIteration):
        return 0.0


def max_process_hwm_mib(pid):
    try:
        status = Path(f"/proc/{pid}/status").read_text().splitlines()
        own = int(next(line for line in status if line.startswith("VmHWM:")).split()[1]) / 1024
        children = Path(f"/proc/{pid}/task/{pid}/children").read_text().split()
        return max([own, *(max_process_hwm_mib(int(child)) for child in children)])
    except (FileNotFoundError, ProcessLookupError, StopIteration):
        return 0.0


def scaling_worker(config):
    kind = config["kind"]
    before = load_snapshot()
    if kind == "embed":
        worker = embed.benchmark_worker(config)
        return worker | {"load_before": before, "load_after": load_snapshot()}
    if kind == "stream":
        import multiprocessing as mp
        import threading

        from pipeline import stream

        rows = pl.read_parquet(config["input"])
        previous_rows = pl.read_parquet(config["previous"])
        previous = dict(previous_rows.iter_rows())
        canonical_ids = set(rows.filter(pl.col("is_canonical"))["job_id"].to_list())
        chunks = [{"ids": rows["job_id"][i:i+config["chunk"]].to_list(),
                   "pages": rows["page"][i:i+config["chunk"]].to_list()}
                  for i in range(0, rows.height, config["chunk"])]
        start_setup = time.perf_counter()
        with mp.get_context("spawn").Pool(config["procs"]) as pool:
            model = embed.fe_fp32(config["threads"]) if config["engine"] == "fp32" else embed.fe_shipped_q(config["threads"])
            functions = stream.stages(previous, canonical_ids, model, pool)
            # Inspect stage costs outside the reported timing, while warming every shape.
            warm_stage_times = {name: [] for name in ("parse", "hash_skip", "signature", "embed")}
            warm_functions = []
            for name, function in zip(warm_stage_times, functions):
                def observed(item, fn=function, stage=name):
                    begin = time.perf_counter()
                    value = fn(item)
                    warm_stage_times[stage].append(time.perf_counter() - begin)
                    return value
                warm_functions.append(observed)
            stream.execute(chunks, warm_functions, config["queued"])
            setup_s = time.perf_counter() - start_setup
            stop = threading.Event()
            rss_samples, process_peaks = [], []

            def monitor():
                while not stop.is_set():
                    rss_samples.append(tree_rss_mib(os.getpid()))
                    process_peaks.append(max_process_hwm_mib(os.getpid()))
                    stop.wait(0.02)

            monitor_thread = threading.Thread(target=monitor)
            before = load_snapshot()
            monitor_thread.start()
            start = time.perf_counter()
            try:
                output = stream.execute(chunks, functions, config["queued"])
            finally:
                elapsed = time.perf_counter() - start
                stop.set()
                monitor_thread.join()
            after = load_snapshot()
            self_peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
            counts = {"parsed": sum(len(x["ids"]) for x in output),
                      "signatures": sum(len(x["changed_ids"]) for x in output),
                      "embedded": sum(len(x["embed_ids"]) for x in output)}
            assert counts["parsed"] == rows.height
            # Independent skip oracle from the prepared, equivalently parsed prior night.
            parsed = [parse.parse_sel_ld(page)["description"] for page in rows["page"]]
            fps = hashing.fp_polars_native(pl.DataFrame({"description": parsed})).to_list()
            changed_ids = [job for job, fp in zip(rows["job_id"], fps) if previous.get(job) != fp]
            assert [job for chunk in output for job in chunk["changed_ids"]] == changed_ids
            assert [job for chunk in output for job in chunk["embed_ids"]] == [job for job in changed_ids if job in canonical_ids]
            return {"seconds": elapsed, "setup_s": setup_s, "load_before": before,
                    "load_after": after, "digest": output_digest(output), "counts": counts,
                    "tree_peak_rss_mib": max(rss_samples),
                    "self_peak_rss_mib": self_peak, "max_process_peak_rss_mib": max(process_peaks),
                    "untimed_warmup_stage_wall_s": {name: sum(values) for name, values in warm_stage_times.items()}}
    if kind == "parse":
        pages = parse.load_cc(config["n"])
        expected = json.loads(Path(config["expected"]).read_text())
        before = load_snapshot()
        start = time.perf_counter()
        _, output = parse.run_rung(config["parser"], pages, config["workers"])
        elapsed = time.perf_counter() - start
        assert output == expected
        digest = hashlib.sha256(str(output).encode()).hexdigest()
        n = len(pages)
    else:
        rows = pl.read_parquet(config["input"]).head(config["n"])
        if kind == "hash":
            assert pl.thread_pool_size() == config["workers"]
            before = load_snapshot()
            start = time.perf_counter()
            output = hashing.fp_polars_native(rows).to_numpy()
        else:
            before = load_snapshot()
            start = time.perf_counter()
            output = dedup.signatures(rows["description"].to_list(), config["workers"], chunk=config.get("signature_chunk", 256))
        elapsed = time.perf_counter() - start
        digest = hashlib.sha256(output.tobytes()).hexdigest()
        n = rows.height
    return {"seconds": elapsed, "n": n, "digest": digest, "load_before": before,
            "load_after": load_snapshot(), "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024}


def summarize_samples(samples):
    times = [row["seconds"] for row in samples]
    return {"seconds": statistics.median(times), "min_s": min(times), "max_s": max(times),
            "repeats": len(times), "samples": samples}


def stage_scaling(a, result):
    cache = DATA / "cache" / "part_a_round2"
    cache.mkdir(parents=True, exist_ok=True)
    cores = physical_cores()
    counts = sorted({1, 2, 4, 8, min(12, os.cpu_count()), cores})
    # Keep every earlier rung unchanged; checkpoint new measurements separately.
    if not a.resume:
        result.pop("round2", None)
    out = result.setdefault("round2", {"when": load_snapshot(), "physical_cores": cores,
                                      "logical_cores": os.cpu_count(), "scaling": [], "embed": [], "stream": []})
    if a.resume and (out["physical_cores"] != cores or out["logical_cores"] != os.cpu_count()):
        raise ValueError("Round-2 resume requires identical CPU topology")
    sources = [DATA / "cache" / "part_a_embed" / "input.parquet", DATA / "canonical_night2.parquet",
               DATA / "night2_status.parquet"]
    source_spec = {}
    for source in sources:
        with source.open("rb") as handle:
            source_spec[str(source)] = hashlib.file_digest(handle, "sha256").hexdigest()
    spec = {"sources": source_spec, "stream_n": a.stream_n, "repeats": 5, "model_probe_n": 200,
            "token_cap": embed.MAX_LEN, "batch": 64, "model": embed.MODEL, "int8_sha256": embed.INT8_SHA256}
    if out.setdefault("spec", spec) != spec:
        raise ValueError("Round-2 resume requires identical source hashes and benchmark settings")
    embed_source = DATA / "cache" / "part_a_embed" / "input.parquet"
    input_rows = pl.read_parquet(embed_source)
    input_path = cache / "input.parquet"
    input_rows.write_parquet(input_path)
    probe_path = cache / "probe.parquet"
    input_rows.head(200).write_parquet(probe_path)

    def invoke(config, label):
        directory = cache / label
        directory.mkdir(exist_ok=True)
        config = config | {"output": str(directory), "result": str(directory / "result.json")}
        config_path = directory / "config.json"
        config_path.write_text(json.dumps(config, indent=2))
        env = os.environ | {"POLARS_MAX_THREADS": str(config.get("workers", 1)) if config["kind"] == "hash" else "1",
                            "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "TOKENIZERS_PARALLELISM": "false",
                            "HF_HUB_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1"}
        subprocess.run([sys.executable, "-m", "eval.bench_pipeline", "--scaling-worker", str(config_path)],
                       cwd=ROOT, env=env, check=True, timeout=900)
        record = json.loads(Path(config["result"]).read_text())
        print(f"  {label}: {record.get('seconds', record.get('rungs', [{}])[0].get('seconds'))}", flush=True)
        return record

    def save():
        JSON.write_text(json.dumps(result, indent=2))

    out["complete"] = False
    save()
    if a.scaling_step in ("all", "cheap", "tune"):
        for parser in ("bs4", "sel_ld"):
            expected_path = cache / f"parse_expected_{parser}.json"
            if not expected_path.exists():
                expected_path.write_text(json.dumps([parse.RUNGS[parser](page)["source"] for page in parse.load_cc(1763)]))
        configurations = [(kind, parser, count) for kind, parser in (("hash", ""), ("signature", ""),
                           ("parse", "sel_ld"), ("parse", "bs4")) for count in counts]
        if a.scaling_step == "all":
            configurations.extend(("signature64", "", count) for count in counts)
        if a.scaling_step == "tune":
            configurations = [("signature64", "", count) for count in counts]
        for repeat in range(5):
            for kind, parser, count in configurations[::1 if repeat % 2 == 0 else -1]:
                key = f"{kind}_{parser}_{count}"
                existing = next((row for row in out["scaling"] if row["key"] == key), None)
                if existing is None:
                    existing = {"key": key, "kind": kind, "parser": parser, "workers": count, "samples": []}
                    out["scaling"].append(existing)
                if a.resume and len(existing["samples"]) > repeat:
                    continue
                config = {"kind": kind, "parser": parser, "workers": count,
                          "input": str(input_path), "n": 1763 if kind == "parse" else 2000,
                          "expected": str(cache / f"parse_expected_{parser}.json"),
                          "signature_chunk": 64 if kind == "signature64" else 256}
                if kind == "hash":
                    # Same original 5k hash sample, not the 2k embedding subset.
                    hash_path = cache / "hash_input.parquet"
                    if not hash_path.exists() or (not a.resume and repeat == 0 and count == counts[0]):
                        pl.scan_parquet(DATA / "listings.parquet").select("job_id", "description").head(5000).collect().write_parquet(hash_path)
                    config.update(input=str(hash_path), n=5000)
                existing["samples"].append(invoke(config, key + f"_r{repeat}"))
                existing.update(summarize_samples(existing["samples"]))
                existing["rate"] = existing["samples"][0]["n"] / existing["seconds"]
                peers = [r for r in out["scaling"] if r["kind"] == kind and r["parser"] == parser]
                assert len({s["digest"] for row in peers for s in row["samples"]}) == 1
                save()
    if a.scaling_step in ("all", "embed", "validate"):
        # Physical-core setting is mandatory; probe 1/2 as honest controls.
        configurations = [(engine, threads) for threads in sorted({1, 2, cores}) for engine in ("fp32", "int8")]
        for repeat in range(0 if a.scaling_step == "validate" else 5):
            for engine, threads in configurations[::1 if repeat % 2 == 0 else -1]:
                key = f"{engine}_{threads}"
                existing = next((r for r in out["embed"] if r["key"] == key), None)
                if existing is None:
                    existing = {"key": key, "engine": engine, "threads": threads, "samples": []}
                    out["embed"].append(existing)
                if a.resume and len(existing["samples"]) > repeat:
                    continue
                worker = invoke({"kind": "embed", "engine": engine, "threads": threads, "input": str(probe_path),
                                 "batches": [64], "repeats": 1}, key + f"_r{repeat}")
                vectors = np.load(worker["rungs"][0]["vectors"])
                reference = np.load(DATA / "cache" / "part_a_embed" / "fp32_64.npy")[:len(vectors)]
                existing["samples"].append(worker["rungs"][0] | {"load_before": worker["load_before"], "load_after": worker["load_after"],
                    "peak_rss_mib": worker["peak_rss_mb"], "load_s": worker["load_s"], "artifact": worker["artifact"],
                    "token_ids_sha256": worker["token_ids_sha256"],
                    "recall10_vs_onnx_fp32": embed.recall_at_k(reference, vectors, len(vectors))})
                existing.update(summarize_samples(existing["samples"]))
                existing["rate"] = len(vectors) / existing["seconds"]
                save()
        out["full_embed"] = out.get("full_embed", [])
        full_cases = [(engine, threads) for threads in sorted({2, cores}) for engine in ("fp32", "int8")]
        for engine, threads in full_cases:
            if a.resume and any(r["engine"] == engine and r["threads"] == threads for r in out["full_embed"]):
                continue
            worker = invoke({"kind": "embed", "engine": engine, "threads": threads, "input": str(input_path),
                             "batches": [64], "repeats": 1}, f"full_{engine}_{threads}")
            vectors = np.load(worker["rungs"][0]["vectors"])
            reference = np.load(DATA / "cache" / "part_a_embed" / "fp32_64.npy")
            out["full_embed"].append(worker | {"engine": engine, "rate": worker["rungs"][0]["texts_per_s"],
                "recall10_vs_onnx_fp32": embed.recall_at_k(reference, vectors),
                "recall10_vs_st_fp32": embed.recall_at_k(np.load(DATA / "cache" / "part_a_embed" / "st_64.npy"), vectors)})
            save()
    if a.scaling_step in ("all", "stream"):
        rows = pl.scan_parquet(DATA / "listings_night2.parquet").select("job_id", "description", "title", "company_name", "location").collect().sample(n=a.stream_n, seed=42)
        canonical = pl.read_parquet(DATA / "canonical_night2.parquet", columns=["job_id", "is_canonical"])
        rows = rows.join(canonical, on="job_id", maintain_order="left")
        rows = rows.with_columns(pl.Series("page", parse.render_pages(rows.to_dicts(), jsonld_frac=1.0)))
        stream_path = cache / "stream_input.parquet"
        rows.select("job_id", "page", "is_canonical").write_parquet(stream_path)
        previous_rows = pl.scan_parquet(DATA / "listings.parquet").filter(pl.col("job_id").is_in(rows["job_id"].to_list())).collect()
        old_texts = [parse.parse_sel_ld(page)["description"] for page in parse.render_pages(previous_rows.to_dicts(), jsonld_frac=1.0)]
        previous_path = cache / "stream_previous.parquet"
        previous_rows.select("job_id").with_columns(hashing.fp_polars_native(pl.DataFrame({"description": old_texts})).alias("fp")).write_parquet(previous_path)
        if not out.get("full_embed") or not any(r["kind"].startswith("signature") for r in out["scaling"]):
            raise ValueError("Run cheap and embed scaling before the stream comparison")
        best_engine = max(out["full_embed"], key=lambda r: r["rate"])["engine"]
        best = max((r for r in out["embed"] if r["engine"] == best_engine), key=lambda r: r["rate"])
        best_procs = max((r for r in out["scaling"] if r["kind"].startswith("signature")), key=lambda r: r["rate"])["workers"]
        configurations = [("isolated", best["threads"], best_procs)]
        budget_embed = max((r for r in out["embed"] if r["engine"] == best["engine"] and r["threads"] <= max(1, cores // 2)), key=lambda r: r["rate"])
        budget_procs = max((r for r in out["scaling"] if r["kind"].startswith("signature") and r["workers"] <= cores - budget_embed["threads"]), key=lambda r: r["rate"])["workers"]
        if (budget_embed["threads"], budget_procs) != (best["threads"], best_procs):
            configurations.append(("budget", budget_embed["threads"], budget_procs))
        for repeat in range(5):
            cases = [(setting, threads, procs, queued) for setting, threads, procs in configurations
                     for queued in ((False, True) if repeat % 2 == 0 else (True, False))]
            for setting, threads, procs, queued in cases:
                key = ("queued" if queued else "completion") + ("_budget" if setting == "budget" else "")
                existing = next((r for r in out["stream"] if r["key"] == key), None)
                if existing is None:
                    existing = {"key": key, "setting": setting, "samples": [], "threads": threads, "engine": best["engine"], "procs": procs, "chunk": 128}
                    out["stream"].append(existing)
                if a.resume and len(existing["samples"]) > repeat:
                    continue
                sample = invoke({"kind": "stream", "queued": queued, "procs": procs, "threads": threads,
                                 "engine": best["engine"], "chunk": 128, "input": str(stream_path), "previous": str(previous_path)}, key + f"_r{repeat}")
                existing["samples"].append(sample)
                existing.update(summarize_samples(existing["samples"]))
                assert len({s["digest"] for r in out["stream"] if r["setting"] == setting for s in r["samples"]}) == 1, "Streaming changed outputs"
                save()
    if a.scaling_step == "diagnose":
        import cProfile
        import io
        import pstats

        pages = parse.load_cc(100)
        hash_rows = pl.read_parquet(cache / "hash_input.parquet")
        signature_texts = input_rows["description"].head(200).to_list()
        cases = {"bs4_100": lambda: [parse.parse_bs4(page) for page in pages],
                 "sel_ld_100": lambda: [parse.parse_sel_ld(page) for page in pages],
                 "native_hash_5000": lambda: hashing.fp_polars_native(hash_rows),
                 "signature_200": lambda: dedup.signatures(signature_texts, 1)}
        for name, function in cases.items():
            profiler = cProfile.Profile()
            profiler.runcall(function)
            summary = io.StringIO()
            pstats.Stats(profiler, stream=summary).sort_stats("cumulative").print_stats(20)
            path = cache / f"diagnostic_{name}.txt"
            path.write_text(summary.getvalue())
            out.setdefault("diagnostics", {})[name] = str(path)
        print("  unreported profiles saved; no diagnostic timings enter headline results", flush=True)
    for row in out["scaling"]:
        for sample in row["samples"]:
            sample.pop("largest_child_peak_rss_mib", None)
    out["runtime_limits"] = {"cpu_max": Path("/sys/fs/cgroup/cpu.max").read_text().strip(),
                             "cpuset": Path("/sys/fs/cgroup/cpuset.cpus.effective").read_text().strip()}
    if out["embed"]:
        assert len({sample["token_ids_sha256"] for row in out["embed"] for sample in row["samples"]}) == 1
    signature_rows = [row for row in out["scaling"] if row["kind"].startswith("signature")]
    assert len({sample["digest"] for row in signature_rows for sample in row["samples"]}) <= 1
    statuses = pl.read_parquet(DATA / "night2_status.parquet")
    flags = pl.read_parquet(DATA / "canonical_night2.parquet", columns=["job_id", "is_canonical"])
    counted = statuses.join(flags, on="job_id")
    out["incremental_counts"] = {"listings": counted.height,
        "changed_new": counted.filter(pl.col("status") != "unchanged").height,
        "changed_new_canonical": counted.filter((pl.col("status") != "unchanged") & pl.col("is_canonical")).height}
    out["projection"] = round2_projection(result)
    out["complete"] = (len(out["scaling"]) == 5 * len(counts) and len(out["embed"]) == 2 * len({1, 2, cores})
                       and all(len(out[key]) > 0 and all(r["repeats"] == 5 for r in out[key])
                               for key in ("scaling", "embed", "stream"))
                       and len(out.get("full_embed", [])) == 2 * len({2, cores}))
    save()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stages", nargs="+", choices=STAGES, default=DEFAULT_STAGES)
    parser.add_argument("--procs", type=int, default=3)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--parse-n", type=int, default=1763)
    parser.add_argument("--hash-n", type=int, default=5000)
    parser.add_argument("--sample", type=int, default=5000)
    parser.add_argument("--embed-n", type=int, default=2000)
    parser.add_argument("--queries", type=int, default=1000)
    parser.add_argument("--index-n", type=int, default=2000)
    parser.add_argument("--stream-n", type=int, default=4096)
    parser.add_argument("--scaling-step", choices=["all", "cheap", "tune", "embed", "validate", "stream", "diagnose"], default="all")
    parser.add_argument("--scaling-worker", help=argparse.SUPPRESS)
    parser.add_argument("--cc-budget", type=float, default=0)
    parser.add_argument("--resume", action="store_true", help="reuse completed substeps and signature chunks")
    parser.add_argument("--dedup-step", choices=["all", "sample", "signatures", "incremental", "canonical"], default="all")
    parser.add_argument("--embed-engine", choices=["all", "st", "fp32", "int8", "finalize"], default="all")
    parser.add_argument("--worker-stage", choices=STAGES, help=argparse.SUPPRESS)
    parser.add_argument("--worker-state", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.scaling_worker:
        config = json.loads(Path(args.scaling_worker).read_text())
        Path(config["result"]).write_text(json.dumps(scaling_worker(config), indent=2))
        return
    if args.worker_stage:
        state_path = Path(args.worker_state)
        state = json.loads(state_path.read_text())
        globals()[f"stage_{args.worker_stage}"](args, state)
        state.setdefault("stage_peak_rss_mb", {})[args.worker_stage] = {
            "self": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
            "largest_child": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024}
        state_path.write_text(json.dumps(state, indent=2))
        return
    RES.mkdir(exist_ok=True)
    output = JSON
    result = json.loads(output.read_text()) if output.exists() and args.stages != DEFAULT_STAGES else {}
    result.setdefault("hardware", hardware())
    result.setdefault("when", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    result.setdefault("config", vars(args))
    result.setdefault("invocations", []).append({"when": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "args": vars(args)})
    result["versions"] = {name: importlib.metadata.version(name) for name in ("polars", "numpy", "datasketch", "fastembed", "sentence-transformers", "onnxruntime", "torch", "hnswlib")}
    result["load_before"] = os.getloadavg()
    run_cache = DATA / "cache" / "part_a_run"
    run_cache.mkdir(parents=True, exist_ok=True)
    begin = time.perf_counter()
    for stage in args.stages:
        start = time.perf_counter()
        print(f"[{stage}] starting", flush=True)
        state_path = run_cache / "worker_state.json"
        state_path.write_text(json.dumps(result, indent=2))
        subprocess.run([sys.executable, "-m", "eval.bench_pipeline", *sys.argv[1:],
                        "--worker-stage", stage, "--worker-state", str(state_path)], check=True, cwd=ROOT)
        result = json.loads(state_path.read_text())
        elapsed = time.perf_counter() - start
        result.setdefault("stage_wall_s", {})[stage] = result.get("stage_wall_s", {}).get(stage, 0) + elapsed
        print(f"[{stage}] {elapsed:.1f}s", flush=True)
        result["wall_s"] = time.perf_counter() - begin
        result["peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        output.write_text(json.dumps(result, indent=2))
        report(result)
        write_reports(result)
    result["wall_s"] = time.perf_counter() - begin
    result["peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    result["projection"] = projection(result)
    if result.get("round2", {}).get("complete"):
        result.setdefault("earlier_projection", result["projection"])
        result["projection"] = round2_projection(result)
    result["load_after"] = os.getloadavg()
    output.write_text(json.dumps(result, indent=2))
    report(result)
    charts(result)
    write_reports(result)
    print(f"Wrote {output} and results/part_a.md", flush=True)


if __name__ == "__main__":
    main()
