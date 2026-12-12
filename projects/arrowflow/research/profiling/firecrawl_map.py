"""Replay the Firecrawl documents through two clean Halo trees on the official image.

Use firecrawl_replay.py collect for the local crawl, then run
python research/profiling/firecrawl_map.py DOCUMENTS STOCK HALO_HEAD OUTPUT
where STOCK and HALO_HEAD are separate checkouts. The output contains no page text.
"""

# Import Halo only in a child whose PYTHONPATH points at the requested checkout.
# ruff: noqa: PLC0415
import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from firecrawl_replay import MODULES, REVISION, STOCK_SHA256, TOKENIZER, digest, load_rows

WORKERS = 16
BOUND = 256
SCRIPT = Path(__file__).resolve()
ORIGINAL = SCRIPT.parents[2] / "artifacts" / "firecrawl-replay" / "result.json"


def measure(source, tokenizer, config, scratch):
    from halo.data.pipeline.coordinated_map import coordinated_pack, scratch_dataset_maps
    from halo.data.preprocessed.tokenization import tokenize_dataset
    from scripts.benchmarks.reference.preparation import digest_rows

    with scratch_dataset_maps(str(scratch)):
        start = time.perf_counter()
        raw = tokenize_dataset(source, tokenizer, config)
        mid = time.perf_counter()
        if config.pack_sequences:
            packed = coordinated_pack(raw, BOUND, strategy="bfd_split", num_proc=WORKERS)
        stop = time.perf_counter()
        rows = raw.to_list()
        if len(rows) != len(source) or any(r["input_ids"][-1] != tokenizer.eos_token_id for r in rows):
            raise ValueError("a document or its EOS is missing")
        result = {
            "map_and_filter_s": mid - start,
            "total_s": stop - start,
            "ordered_sha256": digest(json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()),
            "lengths": [len(r["input_ids"]) - 1 for r in rows],
            "raw": digest_rows(raw, ["input_ids", "attention_mask"]),
        }
        if config.pack_sequences:
            result["packed"] = digest_rows(packed, ["input_ids", "seq_lengths"])
            if result["packed"]["tokens"] != result["raw"]["tokens"]:
                raise ValueError("split packing failed to carry every ID")
        return result


def run_one(documents, model, output):
    from datasets import Dataset

    from halo.data.preprocessed.metadata import PreprocessingConfig
    from halo.data.preprocessed.prepare_dataset_tool import load_tokenizer
    from halo.data.preprocessed.tokenization import tokenize_dataset

    if Path(sys.modules[tokenize_dataset.__module__].__file__).resolve().parents[3] != Path.cwd():
        raise RuntimeError("Halo checkout mismatch")
    rows, _ = load_rows(documents)
    data = Dataset.from_dict({"text": rows})
    results = {}
    with tempfile.TemporaryDirectory() as root:
        for mode in ("clip", "split"):
            config = PreprocessingConfig(
                model_name_or_path=str(model),
                mode="text",
                text_field="text",
                max_length=BOUND,
                append_eos=True,
                packing_strategy="bfd_split" if mode == "split" else "bfd",
                pack_sequences=mode == "split",
                num_proc=WORKERS,
            )
            tok = load_tokenizer(config)
            results[mode] = measure(data, tok, config, Path(root) / mode)
    output.write_text(json.dumps(results))


def replay(documents, stock, head, output):
    from huggingface_hub import snapshot_download

    recorded = json.loads(ORIGINAL.read_text())
    rows, sources = load_rows(documents)
    if sources != recorded["sources"] or len(rows) != recorded["rows"]:
        raise ValueError("page hashes or document boundaries changed")
    if digest((stock / "halo/data/pipeline/text_rows.py").read_bytes()) != STOCK_SHA256:
        raise ValueError("unexpected baseline")
    model = Path(
        snapshot_download(TOKENIZER, revision=REVISION, token=False, allow_patterns=["*.json", "*.txt", "*.jinja"])
    )
    if digest((model / "tokenizer.json").read_bytes()) != recorded["tokenizer_json_sha256"]:
        raise ValueError("tokenizer drift")
    cores = sorted(os.sched_getaffinity(0))[:WORKERS]
    if len(cores) != WORKERS:
        raise ValueError("requires at least sixteen CPUs")
    os.sched_setaffinity(0, set(cores))
    timings = []
    references = {}
    old = {("clip" if m["truncate"] else "split"): m["ordered_sha256"] for m in recorded["modes"]}
    with tempfile.TemporaryDirectory() as root:
        for index in range(4):
            arms = [("stock", stock), ("candidate", head)]
            for label, tree in arms if index % 2 == 0 else arms[::-1]:
                path = Path(root) / f"{label}-{index}.json"
                env = dict(os.environ, PYTHONPATH=str(tree), HALO_CHECKOUT=str(tree), TOKENIZERS_PARALLELISM="false")
                subprocess.run(
                    [sys.executable, str(SCRIPT), "--once", str(documents), str(model), str(path)],
                    cwd=tree,
                    env=env,
                    check=True,
                )
                result = json.loads(path.read_text())
                for key, row in result.items():
                    elapsed = row.pop("total_s")
                    mapped = row.pop("map_and_filter_s")
                    if row["ordered_sha256"] != old[key] or row != references.setdefault(key, row):
                        raise ValueError(f"content or order changed in {label}, trial {index}, {key}")
                    timings.append({"trial": index, "arm": label, "mode": key, "seconds": elapsed, "map_s": mapped})
    short = references["clip"].pop("lengths")
    whole = references["split"].pop("lengths")
    offset = 0
    for name, source in zip(MODULES, sources, strict=True):
        end = offset + 1 + source["blocks"]
        source.update(
            section=name,
            full_page=whole[offset],
            clipped_page=short[offset],
            block_tokens=sum(whole[offset + 1 : end]),
            clipped_blocks=sum(short[offset + 1 : end]),
            affected=sum(x != y for x, y in zip(short[offset:end], whole[offset:end], strict=True)),
        )
        offset = end
    gains = {}
    for mode in references:
        medians = [
            statistics.median(r["seconds"] for r in timings if r["mode"] == mode and r["arm"] == a)
            for a in ("stock", "candidate")
        ]
        gains[mode] = medians[0] / medians[1]
    report = {
        "source": "firecrawl-local 0.1.1",
        "cloud": False,
        "urls": sources,
        "documents": len(rows),
        "distinct": len(set(rows)),
        "cpus": cores,
        "workers": WORKERS,
        "max_length": BOUND,
        "tokenizer": TOKENIZER,
        "revision": REVISION,
        "timings": timings,
        "verified": references,
        "ratios": gains,
    }
    output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("paths", nargs="+", type=Path)
    args = parser.parse_args()
    operation = run_one if args.once else replay
    operation(*(p.resolve() for p in args.paths))
