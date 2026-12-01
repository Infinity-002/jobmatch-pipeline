"""Embedding ladder for BAAI/bge-small-en-v1.5. Same model everywhere; one variable changes per rung."""

from __future__ import annotations

import time
from collections import Counter
from pathlib import Path
from statistics import median

import numpy as np

MODEL = "BAAI/bge-small-en-v1.5"
MAX_LEN = 128  # tokens; applied identically in every rung
DATA = Path(__file__).resolve().parent.parent / "data"
FE_CACHE = str(DATA / "fe_cache")
_FP32_NAME = "local/bge-small-en-v1.5-onnx-fp32"
_INT8_NAME = "local/bge-small-en-v1.5-onnx-int8"
INT8_SOURCE = "Xenova/bge-small-en-v1.5"
INT8_REVISION = "ea104dacec62c0de699686887e3f920caeb4f3e3"
INT8_SHA256 = "6c9c6101a956d62dfb5e7190c538226c0c5bb9cb27b651234b6df063ee7dbfe4"
LARGE_BATCH = 64  # Larger batches approached/exceeded 2 GB and were slower in the probe.


def _unit(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float32)
    return a / np.linalg.norm(a, axis=1, keepdims=True)


# ---- sentence-transformers (torch, fp32) -----------------------------------------------------------
def st_model(threads: int):
    import torch
    from sentence_transformers import SentenceTransformer

    torch.set_num_threads(threads)
    m = SentenceTransformer(MODEL, device="cpu")
    m.max_seq_length = MAX_LEN
    return m


def st_encode(m, texts: list[str], batch: int) -> np.ndarray:
    return m.encode(texts, batch_size=batch, normalize_embeddings=True, show_progress_bar=False)


# ---- FastEmbed / ONNX -----------------------------------------------------------------------------
def _register_fp32():
    from fastembed import TextEmbedding
    from fastembed.common.model_description import ModelSource, PoolingType

    try:
        TextEmbedding.add_custom_model(model=_FP32_NAME, pooling=PoolingType.CLS, normalization=True,
                                       sources=ModelSource(hf=MODEL), dim=384, model_file="onnx/model.onnx")
    except ValueError:  # already registered
        pass


def _truncate(te):
    te.model.tokenizer.enable_truncation(max_length=MAX_LEN)
    probe = te.model.tokenizer.encode("token " * 1000)
    assert len(probe.ids) == MAX_LEN, "FastEmbed truncation is inconsistent"
    return te


def fe_fp32(threads: int):
    """FastEmbed running the fp32 ONNX export of the same checkpoint."""
    from fastembed import TextEmbedding

    _register_fp32()
    return _truncate(TextEmbedding(_FP32_NAME, cache_dir=FE_CACHE, threads=threads,
                                   providers=["CPUExecutionProvider"], enable_cpu_mem_arena=False))


def fe_shipped_q(threads: int, artifact: str = "model_quantized.onnx"):
    """Actual int8 export; retain the existing callable used by pipeline.stream.

    FastEmbed's default Qdrant graph is GPU-optimized fp16, despite the '-Q' name.
    Xenova's parent fp32 export has the same SHA256 as BAAI's onnx/model.onnx.
    """
    from fastembed import TextEmbedding
    from fastembed.common.model_description import ModelSource, PoolingType
    from huggingface_hub import snapshot_download

    expected_hash = {
        "model_quantized.onnx": INT8_SHA256,
        "model_int8.onnx": "bf64d05457cb391fa88d045faf5927a15ea36d96228ddf23ea970087afdc1197",
    }[artifact]  # The signed export remains selectable for reproducing the quality diagnosis.
    model_file = f"onnx/{artifact}"
    name = _INT8_NAME + ("-signed" if artifact == "model_int8.onnx" else "")
    try:
        TextEmbedding.add_custom_model(model=name, pooling=PoolingType.CLS, normalization=True,
                                       sources=ModelSource(hf=INT8_SOURCE), dim=384,
                                       model_file=model_file)
    except ValueError:  # already registered
        pass
    directory = snapshot_download(INT8_SOURCE, revision=INT8_REVISION, cache_dir=FE_CACHE,
                                  allow_patterns=[model_file, "config.json", "tokenizer.json",
                                                  "tokenizer_config.json", "special_tokens_map.json"])
    import hashlib

    with (Path(directory) / model_file).open("rb") as handle:
        assert hashlib.file_digest(handle, "sha256").hexdigest() == expected_hash, "Unexpected int8 artifact"
    return _truncate(TextEmbedding(name, specific_model_path=directory, threads=threads,
                                   providers=["CPUExecutionProvider"], enable_cpu_mem_arena=False))


def fe_encode(te, texts: list[str], batch: int) -> np.ndarray:
    return _unit(np.stack(list(te.embed(texts, batch_size=batch))))


# ---- quality + index -----------------------------------------------------------------------------
def knn(emb: np.ndarray, queries: np.ndarray, k: int = 10, ef: int = 200) -> np.ndarray:
    import hnswlib

    idx = hnswlib.Index(space="cosine", dim=emb.shape[1])
    idx.init_index(max_elements=len(emb), ef_construction=200, M=16, random_seed=0)
    idx.set_num_threads(1)
    idx.add_items(emb, np.arange(len(emb)))
    idx.set_ef(ef)
    return idx.knn_query(queries, k=k)[0]


def recall_at_k(ref_emb: np.ndarray, emb: np.ndarray, n_queries: int = 1000, k: int = 10, seed: int = 0) -> float:
    """Neighbours (in a hnswlib index of the corpus) of query docs, rung vs fp32 reference."""
    q = np.random.default_rng(seed).choice(len(emb), min(n_queries, len(emb)), replace=False)
    # k+1 and drop the query itself (always its own nearest neighbour)
    k = min(k, len(emb) - 1)
    def neighbours(v):
        got = knn(v, v[q], k + 1)
        return [row[row != query][:k] for row, query in zip(got, q)]
    a, b = neighbours(ref_emb), neighbours(emb)
    return float(np.mean([len(set(x) & set(y)) / k for x, y in zip(a, b)]))


def timed_encode(fn, texts, repeats: int = 3) -> tuple[float, np.ndarray]:
    fn(texts[:32])  # warm-up
    ts, cpu, out = [], [], None
    for _ in range(repeats):
        t, process_t = time.perf_counter(), time.process_time()
        out = fn(texts)
        ts.append(time.perf_counter() - t)
        cpu.append(time.process_time() - process_t)
    timed_encode.samples = ts
    timed_encode.cpu_samples = cpu
    return median(ts), out


def benchmark_worker(config: dict) -> dict:
    """One model runtime per process; never hold torch and two ONNX sessions together."""
    import hashlib
    import resource

    import polars as pl

    rows = pl.read_parquet(config["input"])
    texts = rows["description"].to_list()
    engine, threads = config["engine"], config["threads"]
    # Optional untimed diagnostic profile: inspect executed operators, not the repository name.
    if config.get("profile") and engine != "st":
        import onnxruntime as ort

        original_session = ort.InferenceSession

        def profiled_session(*args, **kwargs):
            kwargs["sess_options"].enable_profiling = True
            kwargs["sess_options"].profile_file_prefix = str(Path(config["output"]) / f"profile_{engine}")
            return original_session(*args, **kwargs)

        ort.InferenceSession = profiled_session
    start = time.perf_counter()
    if engine == "st":
        model = st_model(threads)
        encode = lambda x, batch: st_encode(model, x, batch)
        batches = [1, 64]
    else:
        model = fe_fp32(threads) if engine == "fp32" else fe_shipped_q(threads, config.get("int8_artifact", "model_quantized.onnx"))
        encode = lambda x, batch: fe_encode(model, x, batch)
        batches = [LARGE_BATCH]
    load_s = time.perf_counter() - start
    if config.get("profile") and engine != "st":
        ort.InferenceSession = original_session
    shapes = Counter()
    if engine == "st":
        hook = model.register_forward_pre_hook(
            lambda module, args: shapes.update([tuple(args[0]["input_ids"].shape)]))
    else:
        original_run = model.model._run_model

        def audited_run(onnx_input, onnx_output_names=None):
            shapes.update([tuple(onnx_input["input_ids"].shape)])
            return original_run(onnx_input, onnx_output_names)

        model.model._run_model = audited_run
    token_start = time.perf_counter()
    if engine == "st":
        tokens = [model.tokenizer.encode(text, truncation=True, max_length=MAX_LEN) for text in texts]
        tokenization_s = time.perf_counter() - token_start
        revision = getattr(model[0].auto_model.config, "_commit_hash", None)
        artifact = {"revision": revision, "source": MODEL}
    else:
        tokens = [[value for value, mask in zip(encoding.ids, encoding.attention_mask) if mask]
                  for encoding in model.model.tokenizer.encode_batch(texts)]
        tokenization_s = time.perf_counter() - token_start
        model_path = model.model._model_dir / model.model.model_description.model_file
        with model_path.open("rb") as weight_file:
            weight_hash = hashlib.file_digest(weight_file, "sha256").hexdigest()
        artifact = {"source": model.model.model_description.sources.hf, "model_file": str(model_path),
                    "sha256": weight_hash, "bytes": model_path.stat().st_size,
                    "providers": model.model.model.get_providers()}
    assert max(map(len, tokens)) <= MAX_LEN
    token_hash = hashlib.sha256(str(tokens).encode()).hexdigest()
    out = {"load_s": load_s, "rungs": [], "token_ids_sha256": token_hash,
           "max_input_tokens": max(map(len, tokens)), "artifact": artifact,
           "tokenization_audit_s": tokenization_s, "threads": threads}
    for batch in config.get("batches", batches):
        encode(texts[:min(batch, len(texts))], batch)  # warm the measured batch shape too
        shapes.clear()
        elapsed, vectors = timed_encode(lambda x, b=batch: encode(x, b), texts, config["repeats"])
        path = Path(config["output"]) / f"{engine}_{batch}.npy"
        np.save(path, vectors)
        out["rungs"].append({"rung": f"{engine} batch {batch}", "engine": engine, "batch": batch,
                             "texts": len(texts), "seconds": elapsed, "texts_per_s": len(texts) / elapsed,
                             "repeats": config["repeats"], "samples_s": timed_encode.samples,
                             "cpu_seconds": timed_encode.cpu_samples, "vectors": str(path),
                             "model_input_shapes": {str(shape): count for shape, count in shapes.items()}})
        assert shapes and max(shape[1] for shape in shapes) <= MAX_LEN, "Actual inference exceeds token cap"
        print(f"    {engine} batch {batch}: {len(texts)} texts / {elapsed:.3f}s = {len(texts)/elapsed:.2f} texts/s", flush=True)
    if engine == "st":
        hook.remove()
    if engine == "int8" and config.get("index_input"):
        keep = rows["is_canonical"].to_numpy()
        subset = [text for text, yes in zip(texts, keep) if yes]
        elapsed, vectors = timed_encode(lambda x: encode(x, LARGE_BATCH), subset, config["repeats"])
        path = Path(config["output"]) / "canonical.npy"
        np.save(path, vectors)
        out["canonical_only"] = {"texts": len(subset), "input_listings": len(texts), "seconds": elapsed,
                                  "effective_listings_per_s": len(texts) / elapsed, "vectors": str(path),
                                  "repeats": config["repeats"], "batch": LARGE_BATCH,
                                  "samples_s": timed_encode.samples, "cpu_seconds": timed_encode.cpu_samples}
        index_rows = pl.read_parquet(config["index_input"])
        start = time.perf_counter()
        index_vectors = encode(index_rows["description"].to_list(), LARGE_BATCH)
        out["index_embed_s"] = time.perf_counter() - start
        np.save(Path(config["output"]) / "index.npy", index_vectors)
    if config.get("profile") and engine != "st":
        import json

        profile = model.model.model.end_profiling()
        events = json.loads(Path(profile).read_text())
        out["operator_counts"] = dict(Counter(event["args"]["op_name"] for event in events
                                             if event.get("cat") == "Node" and "op_name" in event.get("args", {})))
        out["profile"] = profile
    out["peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    return out


if __name__ == "__main__":
    import json
    import sys

    cfg = json.loads(Path(sys.argv[1]).read_text())
    Path(cfg["result"]).write_text(json.dumps(benchmark_worker(cfg), indent=2))
