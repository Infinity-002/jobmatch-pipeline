"""Near-duplicate detection: word-shingle MinHash + LSH, with exact Jaccard as ground truth."""

from __future__ import annotations

import itertools
import multiprocessing as mp
import time

import numpy as np
import polars as pl
from datasketch import MinHash, MinHashLSH

from .hashing import normalize

NUM_PERM = 128
K = 3  # word shingle size
SCHEME = "affine32"
THRESHOLDS = (0.5, 0.7, 0.9)
DEFAULT_THRESHOLD = 0.7


def shingle_set(text: str, k: int = K) -> set[str]:
    w = normalize(text).split()
    return {" ".join(w[i:i + k]) for i in range(max(1, len(w) - k + 1))}


def signature(text: str) -> np.ndarray:
    m = MinHash(num_perm=NUM_PERM, scheme=SCHEME)
    m.update_batch([s.encode() for s in shingle_set(text)])
    return m.hashvalues


def _sig_chunk(texts: list[str]) -> list[np.ndarray]:
    return [signature(t) for t in texts]


def signatures(texts: list[str], procs: int = 1, chunk: int = 256) -> np.ndarray:
    if not texts:
        return np.empty((0, NUM_PERM), dtype=np.uint64)
    if procs == 1:
        return np.stack(_sig_chunk(texts))
    chunks = [texts[i:i + chunk] for i in range(0, len(texts), chunk)]
    with mp.get_context("fork").Pool(procs) as p:
        return np.stack([s for part in p.imap(_sig_chunk, chunks) for s in part])


# ---- exact side ---------------------------------------------------------------------------------
def exact_pairs_naive(sets: list[set[str]], thr: float) -> tuple[set[tuple[int, int]], int]:
    """O(n^2) python loop over all pairs. Returns (pairs with Jaccard >= thr, n_pairs_compared)."""
    out, n = set(), 0
    for i, j in itertools.combinations(range(len(sets)), 2):
        a, b = sets[i], sets[j]
        n += 1
        inter = len(a & b)
        if inter and inter / (len(a) + len(b) - inter) >= thr:
            out.add((i, j))
    return out, n


def exact_pairs_sparse(sets: list[set[str]], thresholds=(0.5, 0.7, 0.9), block: int = 128):
    """Exact all-pairs Jaccard, bounded row blocks, retaining only threshold pairs.

    The full 5k x 5k product is dense on common shingles. Row blocks avoid retaining
    several dense coordinate arrays at once. No approximation or candidate pruning.
    """
    import scipy.sparse as sp

    vocab: dict[str, int] = {}
    indptr, indices = [0], []
    for shingles in sets:
        for shingle in shingles:
            if shingle not in vocab:
                vocab[shingle] = len(vocab)
            indices.append(vocab[shingle])
        indptr.append(len(indices))
    matrix = sp.csr_matrix((np.ones(len(indices), dtype=np.float32),
                            np.asarray(indices, dtype=np.int32), np.asarray(indptr, dtype=np.int32)),
                           shape=(len(sets), len(vocab)))
    del vocab, indices, indptr
    sizes = np.asarray(matrix.sum(axis=1)).ravel()
    output = {threshold: set() for threshold in thresholds}
    transpose = matrix.T.tocsc()
    for begin in range(0, len(sets), block):
        intersection = (matrix[begin:begin + block] @ transpose).tocoo()
        row, col = intersection.row + begin, intersection.col
        similarity = intersection.data / (sizes[row] + sizes[col] - intersection.data)
        for threshold in thresholds:
            keep = (row < col) & (similarity >= threshold)
            output[threshold].update(zip(row[keep].tolist(), col[keep].tolist()))
    return output


def true_pairs(sets: list[set[str]], thr: float) -> set[tuple[int, int]]:
    return exact_pairs_sparse(sets, (thr,))[thr]


# ---- LSH side -----------------------------------------------------------------------------------
def _lsh(sigs: np.ndarray, thr: float) -> MinHashLSH:
    lsh = MinHashLSH(threshold=thr, num_perm=NUM_PERM)
    with lsh.insertion_session() as s:
        for i, h in enumerate(sigs):
            s.insert(i, MinHash(num_perm=NUM_PERM, hashvalues=h, scheme=SCHEME))
    return lsh


def lsh_pairs(sigs: np.ndarray, thr: float, verify: bool = True, star: bool = False) -> set[tuple[int, int]]:
    """Candidate pairs from LSH buckets; verify=True keeps those with estimated Jaccard >= thr."""
    lsh = _lsh(sigs, thr)
    out = set()
    for ht in lsh.hashtables:
        for k in ht.keys():  # noqa: SIM118 -- datasketch Storage is not an iterable mapping
            bucket = sorted(ht.get(k))
            if len(bucket) < 2:
                continue
            # star=True links each member to the bucket head: enough for clustering, O(n) per bucket
            it = ((bucket[0], o) for o in bucket[1:]) if star else itertools.combinations(bucket, 2)
            out.update(it)
    if verify:
        out = {(a, b) for a, b in out if (sigs[a] == sigs[b]).mean() >= thr}
    return out


def clusters(n: int, pairs: set[tuple[int, int]]) -> np.ndarray:
    """Union-find; returns cluster root index per item (root = smallest index in the cluster)."""
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in pairs:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    return np.array([find(i) for i in range(n)])


def canonical(df: pl.DataFrame, texts_sig: np.ndarray, thr: float = DEFAULT_THRESHOLD) -> pl.DataFrame:
    """One canonical job per cluster (lowest job_id). df needs job_id; sigs align with df rows."""
    root = cluster_signatures(texts_sig, thr)
    out = df.select("job_id").with_columns(pl.Series("cluster", root))
    return out.with_columns((pl.col("job_id") == pl.col("job_id").min().over("cluster")).alias("is_canonical"))


def exact_hash_dedup(fp: pl.Series, ids: pl.Series) -> pl.DataFrame:
    """Baseline: group by normalised-content fingerprint; canonical = lowest job_id."""
    d = pl.DataFrame({"job_id": ids, "fp": fp})
    return d.with_columns((pl.col("job_id") == pl.col("job_id").min().over("fp")).alias("is_canonical"))


def timeit(fn, *a, **k):
    t = time.perf_counter()
    r = fn(*a, **k)
    return time.perf_counter() - t, r


def cluster_signatures(sigs: np.ndarray, thr: float = DEFAULT_THRESHOLD) -> np.ndarray:
    """Same verified LSH graph as lsh_pairs, unioned one band at a time to bound RAM.

    Every candidate edge between different components is checked. Unlike bucket-star
    shortcuts this preserves bridges when a bucket contains multiple distinct clusters.
    """
    params = MinHashLSH(threshold=thr, num_perm=NUM_PERM)
    parent = list(range(len(sigs)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for band in range(params.b):
        buckets: dict[bytes, list[int]] = {}
        for i, row in enumerate(sigs[:, band * params.r:(band + 1) * params.r]):
            buckets.setdefault(row.tobytes(), []).append(i)
        for bucket in buckets.values():
            # Existing components need no more internal edges. Compare components in
            # vectorized batches, merging on the first verified cross-component edge.
            groups: dict[int, list[int]] = {}
            for item in bucket:
                groups.setdefault(find(item), []).append(item)
            pending = list(groups.values())
            while len(pending) > 1:
                current = pending.pop()
                merged = True
                while merged:
                    merged = False
                    for group in pending.copy():
                        match = any(np.any(np.count_nonzero(sigs[group] == sigs[item], axis=1) >= thr * NUM_PERM)
                                    for item in current)
                        if match:
                            ra, rb = find(current[0]), find(group[0])
                            parent[max(ra, rb)] = min(ra, rb)
                            current.extend(group)
                            pending.remove(group)
                            merged = True
                # No edge connects this component to any remaining component in
                # this bucket; later unions cannot create a previously absent edge.
    return np.array([find(i) for i in range(len(sigs))])


def signature_file(source, destination, procs: int = 3, resume: bool = False, block: int = 2048):
    """Stream physical Parquet row order into a resumable memory-mapped signature file."""
    import hashlib
    import json
    import resource
    from pathlib import Path

    source, destination = Path(source), Path(destination)
    progress_path = destination.with_suffix('.progress.json')
    with source.open('rb') as handle:
        source_hash = hashlib.file_digest(handle, 'sha256').hexdigest()
    spec = {'source_sha256': source_hash, 'num_perm': NUM_PERM, 'scheme': SCHEME, 'k': K,
            'normalize_source': hashlib.sha256(normalize.__code__.co_code + normalize.__globals__['LINE_PAT'].encode()).hexdigest()}
    rows = pl.scan_parquet(source).select(pl.len()).collect().item()
    previous = json.loads(progress_path.read_text()) if resume and progress_path.exists() else {}
    if previous.get('spec') != spec:
        previous = {}
    begin, elapsed = previous.get('completed_rows', 0), previous.get('seconds', 0.0)
    mode = 'r+' if begin and destination.exists() else 'w+'
    vectors = np.lib.format.open_memmap(destination, mode=mode, dtype=np.uint64, shape=(rows, NUM_PERM))
    if begin < rows:
        start = time.perf_counter()
        # Spawn keeps workers from inheriting the parent's resident arrays/native thread pools.
        with mp.get_context('spawn').Pool(procs) as pool:
            for offset in range(begin, rows, block):
                texts = (pl.scan_parquet(source).select('description').slice(offset, block)
                         .collect(engine='streaming')['description'].to_list())
                chunks = [texts[i:i + 128] for i in range(0, len(texts), 128)]
                part = np.stack([sig for chunk_out in pool.map(_sig_chunk, chunks) for sig in chunk_out])
                vectors[offset:offset + len(texts)] = part
                vectors.flush()
                progress = {'spec': spec, 'completed_rows': offset + len(texts),
                            'seconds': elapsed + time.perf_counter() - start,
                            'peak_rss_mb': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024}
                temporary = progress_path.with_suffix('.tmp')
                temporary.write_text(json.dumps(progress, indent=2))
                temporary.replace(progress_path)
                if offset % (block * 8) == 0:
                    print(f'    signatures {offset + len(texts):,}/{rows:,}', flush=True)
        previous = json.loads(progress_path.read_text())
    return previous | {'path': str(destination), 'rows': rows}
