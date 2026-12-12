"""Isolate input dictionary encoding before EOS, truncation, mask construction and packing.

Run from the submission root with a FineWeb-Edu parquet (see preparation.py fetch).
The two paths use the same public tokenizer. No document contents are printed or saved.
"""

import argparse
import gc
import hashlib
import importlib.util
import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import tokenizers
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[2]
MODULE = ROOT / "halo/data/pipeline/text_pieces.py"
SAMPLES = 4096
BATCH = 1024
REPEATS = 4


def encoder():
    # Load just the pure CPU module, without importing any training stack.
    spec = importlib.util.spec_from_file_location("text_pieces", MODULE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def checksum(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def inputs(path):
    source = pq.ParquetFile(path)
    table = next(source.iter_batches(batch_size=SAMPLES, columns=["text"], use_threads=False))
    if len(table) != SAMPLES:
        raise ValueError("expected at least 4,096 documents")
    yield "prose", table.column(0).to_pylist()
    # Same number, lengths and alphabet of fragments. Vary only the number of distinct IDs.
    for kind, width in (("repeated", 256), ("distinct", BATCH * 24)):
        keys = [hashlib.sha256(str(i).encode()).hexdigest()[:16] for i in range(width)]
        if len(set(keys)) != width:
            raise ValueError("identifier collision")
        yield kind, [" ".join(keys[i % width] for i in range(j, j + 24)) for j in range(0, BATCH * 24, 24)]


def make_tokenizer(file):
    backend = tokenizers.Tokenizer.from_file(str(file))
    backend.no_padding()
    backend.no_truncation()
    return backend


def observe(module, file, texts):
    digest = hashlib.sha256()
    for text in texts:
        raw = text.encode()
        digest.update(len(raw).to_bytes(8, "little"))
        digest.update(raw)
    measurements = {"whole": [], "auto": []}
    order = []
    expected = None
    dictionary_rows = []
    for trial in range(REPEATS):
        for mode in ("auto", "whole") if trial % 2 else ("whole", "auto"):
            order.append(mode)
            backend = make_tokenizer(file)
            boundaries = module.piece_boundaries(backend)
            if not boundaries:
                raise ValueError("unrecognized boundary grammar")
            if mode == "whole":
                boundaries = None
            gc.collect()
            rows = []
            start = time.perf_counter_ns()
            for i in range(0, len(texts), BATCH):
                rows.extend(module.encode_documents(backend, texts[i : i + BATCH], boundaries))
            elapsed = (time.perf_counter_ns() - start) / 1e9
            measurements[mode].append(elapsed)
            if mode == "auto":
                dictionary_rows.append(sum(isinstance(row, np.ndarray) for row in rows))
            ids = pa.array(rows, type=pa.list_(pa.int32()))
            if len(ids) != len(texts):
                raise ValueError("number of outputs changed")
            if expected is None:
                expected = ids
            elif not ids.equals(expected):
                raise ValueError("ID or document boundary mismatch")
            del backend, rows, ids
    if len(set(dictionary_rows)) != 1:
        raise ValueError("path selection changed")
    h = hashlib.sha256()
    for arr in (expected.offsets, expected.values):
        h.update(arr.to_numpy().astype("<i4", copy=False).tobytes())
    return {
        "documents": len(texts),
        "characters": sum(map(len, texts)),
        "ids": len(expected.values),
        "input_sha256": digest.hexdigest(),
        "offsets_and_ids_sha256": h.hexdigest(),
        "rows_in_dictionary_batches": dictionary_rows[0],
        "order": order,
        "elapsed_s": measurements,
        "ratio": statistics.median(measurements["whole"]) / statistics.median(measurements["auto"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parquet", type=Path)
    parser.add_argument("--tokenizer", type=Path, help="optional local file for the pinned tokenizer.json")
    args = parser.parse_args()
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    if hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    model = json.loads((ROOT / "artifacts/arrowflow/result.json").read_text())["model"]
    file = args.tokenizer
    if file is None:
        file = Path(hf_hub_download(model["id"], "tokenizer.json", revision=model["revision"], token=False))
    report = {
        "model": model,
        "tokenizer_json_sha256": checksum(file),
        "implementation_sha256": checksum(MODULE),
        "study_sha256": checksum(Path(__file__)),
        "python": platform.python_version(),
        "machine": platform.machine(),
        "affinity_count": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "versions": {m.__name__: m.__version__ for m in (tokenizers, np, pa)},
        "workloads": {name: observe(encoder(), file, texts) for name, texts in inputs(args.parquet)},
    }
    sys.stdout.write(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
