"""Bounded queue micro-pipeline: identical retained outputs vs completion of each stage."""
from __future__ import annotations

import queue
import threading
from dataclasses import dataclass

import numpy as np
import polars as pl

from . import dedup, embed, parse
from .hashing import fp_polars_native


@dataclass
class StageFailure:
    error: BaseException


def execute(chunks: list, functions: list, queued: bool):
    if not queued:
        output = chunks
        for function in functions:
            output = [function(chunk) for chunk in output]
        return output
    queues = [queue.Queue(maxsize=2) for _ in range(len(functions) + 1)]

    def feed():
        for chunk in chunks:
            queues[0].put(chunk)
        queues[0].put(None)

    def worker(function, incoming, outgoing):
        while (item := incoming.get()) is not None:
            if not isinstance(item, StageFailure):
                try:
                    item = function(item)
                except BaseException as exc:  # noqa: BLE001 -- propagate interrupts to caller while draining downstream queues.
                    item = StageFailure(exc)
            outgoing.put(item)
        outgoing.put(None)

    threads = [threading.Thread(target=feed)] + [
        threading.Thread(target=worker, args=(function, queues[i], queues[i + 1]))
        for i, function in enumerate(functions)]
    for thread in threads:
        thread.start()
    output = []
    while (item := queues[-1].get()) is not None:
        output.append(item)
    for thread in threads:
        thread.join()
    for item in output:
        if isinstance(item, StageFailure):
            raise item.error
    return output


def stages(previous: dict, canonical_ids: set, model, pool=None, batch: int = 64):
    """Use a persisted full-night canonical map; LSH maintenance is outside this path."""
    def parse_stage(item):
        pages = item["pages"]
        parsed = list(map(parse.parse_sel_ld, pages)) if pool is None else pool.map(parse.parse_sel_ld, pages)
        return {"ids": item["ids"], "texts": [row["description"] for row in parsed]}

    def hash_skip(item):
        hashes = fp_polars_native(pl.DataFrame({"description": item["texts"]})).to_numpy()
        changed = [i for i, (job, fp) in enumerate(zip(item["ids"], hashes)) if previous.get(job) != fp]
        return {"ids": item["ids"], "hashes": hashes,
                "changed_ids": [item["ids"][i] for i in changed],
                "texts": [item["texts"][i] for i in changed]}

    def signature_stage(item):
        parts = [item["texts"][i:i + 16] for i in range(0, len(item["texts"]), 16)]
        values = list(map(dedup._sig_chunk, parts)) if pool is None else pool.map(dedup._sig_chunk, parts)
        sigs = np.asarray([sig for part in values for sig in part], dtype=np.uint64).reshape(-1, dedup.NUM_PERM)
        return item | {"signatures": sigs}

    def embed_stage(item):
        retained = [(job, text) for job, text in zip(item["changed_ids"], item["texts"]) if job in canonical_ids]
        vectors = embed.fe_encode(model, [text for _, text in retained], batch) if retained else np.empty((0, 384), dtype=np.float32)
        return {key: value for key, value in item.items() if key != "texts"} | {
            "embed_ids": [job for job, _ in retained], "embeddings": vectors}

    return [parse_stage, hash_skip, signature_stage, embed_stage]

