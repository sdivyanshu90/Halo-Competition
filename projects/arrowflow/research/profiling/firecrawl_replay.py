"""Collect a pinned web workload with Firecrawl Local and check both Halo encoders.

Install firecrawl-local 0.1.1. Run 'collect DIRECTORY' with the binary on PATH.
For 'replay DIRECTORY TOKENIZER STOCK_FILE', use the official Halo 1.3.0 image
with this submission on PYTHONPATH. Download the pinned Qwen tokenizer and run
git show b33183caa566f75af85d7d9d71b53f28ac91bd47:halo/data/pipeline/text_rows.py
to obtain STOCK_FILE. Only the summary and hashes need to be shared.
"""
import argparse
import hashlib
import importlib.util
import json
import os
import re
import statistics
import subprocess
import time
from pathlib import Path

MODULES = ("itertools", "csv", "decimal", "datetime", "json", "pathlib",
           "statistics", "tomllib", "fractions", "textwrap", "zoneinfo", "bisect")
TOKENIZER = "Qwen/Qwen3-4B-Instruct-2507"
REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
STOCK_SHA256 = "4364b3a9831402be93b5e704e439f0f155ce4449f474f1a2f57a28fa98f6d4d0"


def url(module):
    return f"https://docs.python.org/release/3.13.0/library/{module}.html"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def collect(directory):
    directory.mkdir(parents=True, exist_ok=True)
    version = subprocess.check_output(["firecrawl-local", "--version"], text=True).strip()
    if version.split()[-1] != "0.1.1":
        raise ValueError(f"expected Firecrawl Local 0.1.1, got {version}")
    for module in MODULES:
        markdown = subprocess.check_output(
            ["firecrawl-local", "scrape", url(module), "--markdown"],
            env={**os.environ, "FIRECRAWL_CLOUD": "off"}, timeout=120,
        )
        if len(markdown) < 1200 or module.encode() not in markdown[:4000].lower():
            raise ValueError(f"unexpected document for {module}")
        (directory / f"{module}.md").write_bytes(markdown)


def load_rows(directory):
    rows, sources = [], []
    for module in MODULES:
        data = (directory / f"{module}.md").read_bytes()
        page = data.decode()
        blocks = [part for part in re.split(r"\n[ \t]*\n", page) if part.strip()]
        rows.extend([page, *blocks])
        sources.append({"url": url(module), "sha256": digest(data),
                        "markdown_bytes": len(data), "blocks": len(blocks)})
    return rows, sources


def replay(directory, tokenizer_dir, stock_path):
    from transformers import AutoTokenizer
    from halo.data.pipeline.text_rows import build_text_batch_processor

    if digest(stock_path.read_bytes()) != STOCK_SHA256:
        raise ValueError("stock processor did not match organizer revision")
    spec = importlib.util.spec_from_file_location("stock_text_rows", stock_path)
    stock = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(stock)
    tokenizer_sha = digest((tokenizer_dir / "tokenizer.json").read_bytes())
    if tokenizer_sha != "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4":
        raise ValueError("tokenizer vocabulary did not match the pinned revision")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True)
    if not tokenizer.is_fast:
        raise ValueError("expected the fast tokenizer")
    rows, sources = load_rows(directory)
    report = {"collector": "firecrawl-local 0.1.1", "cloud_fallback": False,
              "tokenizer": TOKENIZER, "revision": REVISION, "stock_sha256": STOCK_SHA256,
              "tokenizer_json_sha256": tokenizer_sha,
              "sources": sources, "rows": len(rows), "batch_size": 64,
              "cpu_affinity": sorted(os.sched_getaffinity(0)), "modes": []}
    page_indices = set()
    offset = 0
    for source in sources:
        page_indices.add(offset)
        offset += 1 + source["blocks"]
    for truncate in (True, False):
        options = dict(max_length=256, append_eos=True, truncate=truncate, text_field="text")
        encode_one = stock.build_text_row_processor(tokenizer, **options)
        encode_batch = build_text_batch_processor(tokenizer, **options)

        def stock_rows():
            return [encode_one({"text": text}) for text in rows]

        def candidate_rows():
            result = []
            for start in range(0, len(rows), 64):
                batch = encode_batch({"text": rows[start:start + 64]})
                if hasattr(batch, "to_pylist"):
                    result.extend(batch.to_pylist())
                    continue
                result.extend(dict(zip(batch, values)) for values in zip(*batch.values(), strict=True))
            return result

        reference = stock_rows()
        if candidate_rows() != reference:
            raise ValueError(f"initial row mismatch for truncate={truncate}")
        timings = {"stock": [], "candidate": []}
        for trial in range(4):
            order = [("stock", stock_rows), ("candidate", candidate_rows)]
            for name, encode in (order if trial % 2 == 0 else reversed(order)):
                start = time.perf_counter()
                output = encode()
                timings[name].append(time.perf_counter() - start)
                if output != reference:
                    raise ValueError(f"row mismatch in {name}, trial {trial}")
        encoded = json.dumps(reference, sort_keys=True, separators=(",", ":")).encode()
        content_tokens = {"whole_pages": 0, "blocks": 0}
        for index, row in enumerate(reference):
            if row["input_ids"][-1] != tokenizer.eos_token_id:
                raise ValueError("record missing its document terminator")
            kind = "whole_pages" if index in page_indices else "blocks"
            content_tokens[kind] += len(row["input_ids"]) - 1
        report["modes"].append({"truncate": truncate, "matched_rows": len(reference),
            "content_tokens_without_eos": content_tokens,
            "tokens": sum(len(row["input_ids"]) for row in reference),
            "ordered_sha256": digest(encoded), "wall_seconds": timings,
            "stock_to_candidate_median_time_ratio": statistics.median(timings["stock"])
                                                    / statistics.median(timings["candidate"])})
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for operation in ("collect", "replay"):
        sub = commands.add_parser(operation)
        sub.add_argument("directory", type=Path)
        if operation == "replay":
            sub.add_argument("tokenizer_dir", type=Path)
            sub.add_argument("stock_path", type=Path)
    args = parser.parse_args()
    if args.command == "collect":
        collect(args.directory)
    else:
        replay(args.directory, args.tokenizer_dir, args.stock_path)
