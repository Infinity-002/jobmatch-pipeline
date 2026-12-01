import json

import polars as pl

from pipeline.dedup import clusters, lsh_pairs, signatures
from pipeline.hashing import diff_nights, fp_polars_native, fp_py_sha256, fp_py_xxh, normalize
from pipeline.parse import RUNGS, render_pages

BASE = ("We are hiring a senior data engineer to build pipelines in Python and SQL. You will own ingestion, "
        "quality checks and orchestration across several teams. Requirements include five years of experience "
        "with distributed systems, strong communication skills and a passion for reliable infrastructure.")


def test_normalize_strips_volatile_boilerplate():
    a = BASE + "\nPosted on 2024-03-05"
    b = "  " + BASE.upper().replace(" ", "  ") + "\nReposted: March 9, 2025 "
    assert normalize(a) == normalize(b) == normalize(BASE)


def test_hash_stable_and_consistent_across_implementations():
    texts = [BASE, BASE + "\nLast updated 1/2/2024", BASE + " One more sentence."]
    assert fp_py_xxh(texts) == fp_py_xxh(texts)
    h = fp_py_sha256(texts)
    assert h[0] == h[1] != h[2]
    p = fp_polars_native(pl.DataFrame({"description": texts})).to_list()
    assert p[0] == p[1] != p[2]


def test_skip_unchanged():
    prev = pl.DataFrame({"job_id": [1, 2, 3], "fp": [10, 20, 30]})
    cur = pl.DataFrame({"job_id": [1, 2, 3, 4], "fp": [10, 21, 30, 40]})
    st = dict(diff_nights(prev, cur).select("job_id", "status").iter_rows())
    assert st == {1: "unchanged", 2: "changed", 3: "unchanged", 4: "new"}


def test_dedup_catches_known_repost():
    repost = "\n\n".join(reversed(BASE.split(". "))) + "\nReq ID: 4455667"
    other = "Barista needed for a busy downtown cafe. Mornings and weekends, friendly team, tips shared."
    sigs = signatures([BASE, repost, other])
    cl = clusters(3, lsh_pairs(sigs, 0.5, star=True))
    assert cl[0] == cl[1] and cl[2] != cl[0]


def test_jsonld_extraction_all_rungs_agree():
    rows = [{"title": "Data Engineer", "company_name": "Acme", "location": "Remote", "description": BASE}]
    page = render_pages(rows, jsonld_frac=1.0)[0]
    res = {k: f(page) for k, f in RUNGS.items()}
    assert all(r["source"] == "jsonld" and r["title"] == "Data Engineer" and r["company"] == "Acme" for r in res.values())
    assert len({json.dumps(r, sort_keys=True) for r in res.values()}) == 1
    plain = render_pages(rows, jsonld_frac=0.0)[0]
    assert RUNGS["fast"](plain)["source"] == "text" and "pipelines" in RUNGS["fast"](plain)["description"]


def test_dates_in_requirements_remain_meaningful():
    assert normalize('Certification expires 2025-01-01') != normalize('Certification expires 2026-01-01')


def test_canonical_keeps_signature_row_alignment():
    from pipeline.dedup import canonical

    sig = signatures([BASE, 'Serve coffee and bake bread each morning.', BASE])
    df = pl.DataFrame({'job_id': [90, 10, 30]})
    output = dict(canonical(df, sig, 0.7).select('job_id', 'is_canonical').iter_rows())
    assert output == {90: False, 10: True, 30: True}


def test_memory_bounded_clusters_match_complete_candidate_graph():
    import numpy as np

    from pipeline.dedup import cluster_signatures

    texts = [BASE, BASE + ' New tasks.', BASE.upper(), 'Make coffee for customers.']
    sig = signatures(texts)
    for threshold in (0.5, 0.7, 0.9):
        expected = clusters(len(texts), lsh_pairs(sig, threshold))
        assert np.array_equal(cluster_signatures(sig, threshold), expected)


def test_jsonld_graph_and_malformed_script():
    page = '<script type="application/ld+json">broken</script><script type="application/ld+json">' + json.dumps({
        '@graph': [{'@type': ['Thing', 'JobPosting'], 'title': 'Engineer', 'description': 'Build things'}]
    }) + '</script>'
    for name in ('bs4', 'sel_ld'):
        assert RUNGS[name](page)['title'] == 'Engineer'


def test_queued_pipeline_large_input_and_failure_propagation():
    import pytest

    from pipeline.stream import execute

    chunks = list(range(20))
    funcs = [lambda x: x + 1, lambda x: x * 2]
    assert execute(chunks, funcs, True) == execute(chunks, funcs, False)

    def fail(x):
        raise ValueError('intentional failure')

    with pytest.raises(ValueError, match='intentional failure'):
        execute(chunks, [fail], True)


def test_metadata_prefix_does_not_erase_job_requirements():
    texts = ['Job ID: 12345 Work with Python and SQL.', 'Updated requirements now include SQL.',
             'Reference architectures must support distributed ingestion.']
    for text in texts:
        assert normalize(text) == text.lower()
    from pipeline.hashing import normalize_expr
    assert pl.DataFrame({'description': texts}).select(normalize_expr())['description'].to_list() == [normalize(t) for t in texts]


def test_seeded_ingest_reproduces_both_nights_and_truth(tmp_path, monkeypatch):
    from pipeline import ingest

    monkeypatch.setattr(ingest, 'DATA', tmp_path)
    rows = []
    for i in range(40):
        row = {key: '' for key in ingest.COLS}
        row.update(job_id=str(1000 + i), title=f'Engineer {i}', company_name='Acme', location='Remote', description=BASE)
        rows.append(row)
    source = tmp_path / 'source.csv'
    pl.DataFrame(rows).write_csv(source)
    first = ingest.ingest(source, p_edit=0.1, p_new=0.1, p_repost=0.1)
    files = ['listings', 'listings_night2', 'repost_truth', 'edited_ids', 'new_ids']
    expected = {name: pl.read_parquet(tmp_path / f'{name}.parquet') for name in files}
    second = ingest.ingest(source, p_edit=0.1, p_new=0.1, p_repost=0.1)
    assert {key: val for key, val in first.items() if key != 'seconds'} == {key: val for key, val in second.items() if key != 'seconds'}
    assert all(frame.equals(pl.read_parquet(tmp_path / f'{name}.parquet')) for name, frame in expected.items())
    n1, n2, truth = (expected[name] for name in files[:3])
    assert n1.height == 36 and n2.height == 44 and truth.height == 4
    assert set(truth['new_id']).isdisjoint(set(n1['job_id']))


def test_banded_clustering_matches_all_edges_on_bridging_signatures():
    import numpy as np

    from pipeline.dedup import NUM_PERM, cluster_signatures

    rng = np.random.default_rng(42)
    sig = rng.integers(0, 100, size=(50, NUM_PERM), dtype=np.uint64)
    for i in range(1, 50):
        sig[i, :100] = sig[i-1, :100]
        sig[i, 100:] = rng.integers(0, 100, size=28)
    for threshold in (0.5, 0.7, 0.9):
        assert np.array_equal(cluster_signatures(sig, threshold), clusters(len(sig), lsh_pairs(sig, threshold)))


def test_blocked_sparse_jaccard_matches_naive_all_pairs():
    from pipeline.dedup import exact_pairs_naive, exact_pairs_sparse, shingle_set

    sets = [shingle_set(text) for text in [BASE, BASE.upper(), BASE + ' Work remotely.', 'Serve coffee.', 'Bake bread.']]
    actual = exact_pairs_sparse(sets, block=2)
    for threshold, pairs in actual.items():
        assert pairs == exact_pairs_naive(sets, threshold)[0]


def test_blocked_exact_jaccard_matches_set_baseline():
    from pipeline.dedup import exact_pairs_naive, exact_pairs_sparse, shingle_set

    sets = [shingle_set(text) for text in [BASE, BASE + ' Extra tasks.', BASE.upper(), 'Make coffee.']]
    for threshold, pairs in exact_pairs_sparse(sets, block=2).items():
        assert pairs == exact_pairs_naive(sets, threshold)[0]


def test_embed_stage_publishes_complete_report_and_projection(tmp_path, monkeypatch):
    """Regression: successful embed work was hidden by a missing completion flag."""
    from types import SimpleNamespace

    import numpy as np

    from eval import bench_pipeline as bench
    from pipeline import embed

    monkeypatch.setattr(bench, "DATA", tmp_path)
    monkeypatch.setattr(bench, "RES", tmp_path)
    n = 24
    pl.DataFrame({"job_id": range(n), "description": [f"job {i}" for i in range(n)]}).write_parquet(tmp_path / "listings_night2.parquet")
    pl.DataFrame({"job_id": range(n), "is_canonical": [i % 2 == 0 for i in range(n)]}).write_parquet(tmp_path / "canonical_night2.parquet")
    calls = []

    def fake_worker(command, **kwargs):
        config = json.loads(bench.Path(command[-1]).read_text())
        directory = bench.Path(config["output"])
        rows = pl.read_parquet(config["input"])
        # Vectors by job ID keep sampled-row and subset alignment observable.
        all_vectors = np.random.default_rng(0).normal(size=(n, 16)).astype(np.float32)
        all_vectors /= np.linalg.norm(all_vectors, axis=1, keepdims=True)
        vectors = all_vectors[rows["job_id"].to_numpy()]
        engine = config["engine"]
        calls.append(engine)
        batches = [1, 64] if engine == "st" else [embed.LARGE_BATCH]
        worker = {"load_s": 0, "peak_rss_mb": 1, "token_ids_sha256": "same", "max_input_tokens": 128,
                  "artifact": {"sha256": embed.INT8_SHA256} if engine == "int8" else {},
                  "tokenization_audit_s": 0, "rungs": []}
        for batch in batches:
            path = directory / f"{engine}_{batch}.npy"
            np.save(path, vectors)
            worker["rungs"].append({"rung": f"{engine} batch {batch}", "texts": len(rows),
                                    "seconds": 1, "texts_per_s": len(rows), "vectors": str(path)})
        if engine == "int8":
            path = directory / "canonical.npy"
            keep = rows["is_canonical"].to_numpy()
            np.save(path, vectors[keep])
            worker["canonical_only"] = {"texts": int(keep.sum()), "input_listings": len(rows),
                                        "seconds": 1, "effective_listings_per_s": len(rows),
                                        "vectors": str(path), "batch": embed.LARGE_BATCH}
            index_rows = pl.read_parquet(config["index_input"])
            np.save(directory / "index.npy", all_vectors[index_rows["job_id"].to_numpy()])
            worker["index_embed_s"] = 1
        bench.Path(config["result"]).write_text(json.dumps(worker))

    monkeypatch.setattr(bench.subprocess, "run", fake_worker)
    args = SimpleNamespace(embed_n=n, index_n=12, threads=1, queries=8, embed_engine="all", resume=False)
    result = {"hardware": "test", "when": "test", "config": {"procs": 1, "threads": 1}}
    bench.stage_embed(args, result)
    assert result["embed"]["complete"]
    assert result["embed"]["canonical_only"]["fraction"] == 0.5
    assert result["embed"]["canonical_only"]["recall10_retained_corpus"] == 1
    args.embed_engine, args.resume = "int8", True
    bench.stage_embed(args, result)
    assert calls == ["st", "fp32", "int8", "int8"]
    bench.report(result)
    rendered = (tmp_path / "part_a.md").read_text()
    assert "## Embeddings" in rendered
    assert "canonical only" in rendered
    assert "16M embed h ESTIMATE" in rendered
    result.update(hash={"night2": {"pct_skipped": 90}, "rungs": [{"docs_per_s": 100}]},
                  dedup={"complete": True, "minhash_docs_per_s_1proc": 10, "minhash_docs_per_s_mp": 20})
    assert bench.projection(result)["hours"]["incremental optimized"]["embed"] > 0
    import pytest

    args.embed_n = n - 1
    with pytest.raises(ValueError, match="identical inputs and settings"):
        bench.stage_embed(args, result)
    assert calls == ["st", "fp32", "int8", "int8"]


def test_stream_parses_skips_and_embeds_only_changed_canonical(monkeypatch):
    import numpy as np

    from pipeline import embed, stream
    from pipeline.hashing import fp_polars_native
    from pipeline.parse import parse_sel_ld

    rows = [{"title": "Engineer", "company_name": "Acme", "location": "Remote", "description": text}
            for text in (BASE, BASE + " Changed.", "Serve coffee.")]
    pages = render_pages(rows, jsonld_frac=1)
    old = fp_polars_native(pl.DataFrame({"description": [parse_sel_ld(pages[0])["description"]]}))[0]
    previous = {10: old, 20: 0}
    calls = []

    def encode(model, texts, batch):
        calls.extend(texts)
        return np.ones((len(texts), 384), dtype=np.float32)

    monkeypatch.setattr(embed, "fe_encode", encode)
    functions = stream.stages(previous, {10, 20}, None)
    chunks = [{"ids": [job], "pages": [page]} for job, page in zip((10, 20, 30), pages)]
    sequential = stream.execute(chunks, functions, False)
    queued = stream.execute(chunks, functions, True)
    for left, right in zip(sequential, queued):
        assert left.keys() == right.keys()
        for key in left:
            assert np.array_equal(left[key], right[key])
    assert [job for item in queued for job in item["changed_ids"]] == [20, 30]
    assert [job for item in queued for job in item["embed_ids"]] == [20]
    import multiprocessing as mp

    with mp.get_context("spawn").Pool(2) as pool:
        pooled = stream.execute(chunks, stream.stages(previous, {10, 20}, None, pool), True)
    for left, right in zip(sequential, pooled):
        for key in left:
            assert np.array_equal(left[key], right[key])
    assert len(calls) == 3 and all("Changed" in text for text in calls)
    assert queued[0]["signatures"].shape == (0, 128)
    assert queued[0]["embeddings"].shape == (0, 384)


def test_round2_summary_uses_even_and_odd_medians():
    from eval.bench_pipeline import summarize_samples

    assert summarize_samples([{"seconds": 1}, {"seconds": 3}])["seconds"] == 2
    record = summarize_samples([{"seconds": 3}, {"seconds": 1}, {"seconds": 2}])
    assert (record["seconds"], record["min_s"], record["max_s"], record["repeats"]) == (2, 1, 3, 3)


def test_queue_drains_after_middle_stage_interrupt():
    import pytest

    from pipeline.stream import execute

    def interrupt(value):
        if value == 10:
            raise SystemExit("stop test")
        return value

    with pytest.raises(SystemExit, match="stop test"):
        execute(list(range(40)), [lambda x: x + 1, interrupt, lambda x: x * 2], True)


def test_round2_fresh_run_resets_samples_and_resume_rejects_source_drift(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import pytest

    from eval import bench_pipeline as bench

    monkeypatch.setattr(bench, "DATA", tmp_path)
    monkeypatch.setattr(bench, "JSON", tmp_path / "result.json")
    monkeypatch.setattr(bench, "physical_cores", lambda: 6)
    cache = tmp_path / "cache" / "part_a_embed"
    cache.mkdir(parents=True)
    pl.DataFrame({"job_id": [1, 2], "description": [BASE, "New job"], "is_canonical": [True, False]}).write_parquet(cache / "input.parquet")
    pl.DataFrame({"job_id": [1, 2], "is_canonical": [True, False]}).write_parquet(tmp_path / "canonical_night2.parquet")
    pl.DataFrame({"job_id": [1, 2], "status": ["unchanged", "new"]}).write_parquet(tmp_path / "night2_status.parquet")
    args = SimpleNamespace(resume=False, stream_n=2, scaling_step="none")
    result = {"round2": {"scaling": [{"samples": ["old"]}]}}
    bench.stage_scaling(args, result)
    assert result["round2"]["scaling"] == []
    assert result["round2"]["incremental_counts"] == {"listings": 2, "changed_new": 1, "changed_new_canonical": 0}
    args.resume = True
    pl.DataFrame({"job_id": [1, 2], "status": ["changed", "new"]}).write_parquet(tmp_path / "night2_status.parquet")
    with pytest.raises(ValueError, match="identical source hashes"):
        bench.stage_scaling(args, result)


def test_round2_projection_uses_joint_changed_canonical_fraction():
    import pytest

    from eval.bench_pipeline import round2_projection

    result = {
        "hash": {"rungs": [{"docs_per_s": 100}]},
        "dedup": {"minhash_docs_per_s_1proc": 50},
        "embed": {"rungs": [{"texts_per_s": 1}, {"texts_per_s": 10}]},
        "round2": {
            "incremental_counts": {"listings": 10, "changed_new": 5, "changed_new_canonical": 1},
            "scaling": [
                {"kind": "hash", "workers": 1, "rate": 1000},
                {"kind": "hash", "workers": 6, "rate": 2000},
                {"kind": "signature", "workers": 1, "rate": 100},
                {"kind": "signature64", "workers": 8, "rate": 200},
            ],
            "full_embed": [{"engine": "fp32", "threads": 6, "rate": 10},
                           {"engine": "int8", "threads": 2, "rate": 20}],
        },
    }
    projection = round2_projection(result)
    assert projection["conditional_canonical_fraction"] == pytest.approx(0.2)
    rows = {row["variant"]: row for row in projection["rows"]}
    incremental = rows["incremental int8, changed/new canonical"]
    full = rows["best measured int8, all rows"]
    assert incremental["embedded_listings"] == 1_600_000
    assert incremental["embed_h"] == pytest.approx(full["embed_h"] * 0.1)
    assert incremental["signature_h"] == pytest.approx(full["signature_h"] * 0.5)
    assert incremental["hash_h"] == full["hash_h"]


def test_report_accepts_new_projection_and_preserves_earlier_table(tmp_path, monkeypatch):
    from eval import bench_pipeline as bench

    monkeypatch.setattr(bench, "RES", tmp_path)
    result = {"hardware": "test", "when": "test", "config": {"procs": 3, "threads": 2},
              "projection": {"label": "new estimate", "rows": []},
              "earlier_projection": {"label": "historical estimate", "assumptions": "old config",
                                     "changed_fraction": 0.1, "canonical_fraction": 0.5,
                                     "hours": {"previous": {"hash": 1, "signatures": 2, "embed": 3,
                                                             "selected_compute_total": 6}}}}
    bench.report(result)
    rendered = (tmp_path / "part_a.md").read_text()
    assert "historical estimate" in rendered and "previous" in rendered
