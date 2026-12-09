"""Profile stock Halo offline tokenization on independently generated development rows."""

import argparse
import hashlib
import json
import os
import random
import resource
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack
from importlib.metadata import version
from pathlib import Path
from statistics import mean
from unittest.mock import patch

BASE = "b33183caa566f75af85d7d9d71b53f28ac91bd47"
MODEL = "openai/gpt-oss-20b"
REVISION = "6cee5e81ee83917806bbde320786a8fb61efebee"
SEED = 7129
FILES = {
    "config.json": "3a2a26ded679375b7928ddeca59764df7cea83220c1961035f6d6e232659e9ce",
    "special_tokens_map.json": "dd5e191d20c12d2fee1da5bae14ca1db0f5f4215300af691f23cdee97120a293",
    "tokenizer.json": "0614fe83cadab421296e664e1f48f4261fa8fef6e03e63bb75c20f38e37d07d3",
    "tokenizer_config.json": "9279e942392b742d633c7adbb89ebe002c98399db8926a7af5125c726f404070",
}


def corpus(size, distribution):
    rng = random.Random(SEED)
    fragments = (
        "field note ",
        "कक्षा ",
        " e\u0301",
        "資料",
        "\t  ",
        "<|endoftext|>",
        "🧑‍🔬",
    )
    rows = []
    for index in range(size):
        length = min(512, int(rng.paretovariate(1.3) * 8))
        text = f"{index} " + "".join(rng.choices(fragments, k=length))
        rows.append("" if index % 509 == 0 else text)
    if distribution == "clustered":
        rows.sort(key=len)
    elif distribution == "shuffled":
        rng.shuffle(rows)
    else:
        raise ValueError(distribution)
    return rows


def digest(values):
    total = hashlib.sha256()
    for value in values:
        data = json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()
        total.update(len(data).to_bytes(8, "big"))
        total.update(data)
    return total.hexdigest()


def check_output(rows, actual, native, eos):
    output = iter(actual)
    tokens = count = 0
    for index, text in enumerate(rows):
        if not text:
            continue
        ids = native.encode(text, add_special_tokens=False).ids + [eos]
        row = next(output, None)
        if row != {"input_ids": ids, "attention_mask": [1] * len(ids)}:
            raise ValueError(f"Output mismatch at input {index}")
        tokens += len(ids)
        count += 1
    if next(output, None) is not None:
        raise ValueError("Unexpected trailing output")
    return count, tokens


def cpu_seconds():
    usage = [
        resource.getrusage(who)
        for who in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)
    ]
    return sum(item.ru_stime + item.ru_utime for item in usage)


def observe(operation, name, workers, stages):
    def measured(*args, **kwargs):
        wall = time.time_ns()
        start_cpu = cpu_seconds()
        start = time.monotonic()
        result = operation(*args, **kwargs)
        elapsed = time.monotonic() - start
        stats = {"wall_s": elapsed, "cpu_s": cpu_seconds() - start_cpu}
        if name == "map":
            files = [Path(record["filename"]) for record in result.cache_files]
            if len(set(files)) != workers or len(files) != workers:
                raise ValueError(f"Expected {workers} distinct map shards, got {files}")
            offsets = [(f.stat().st_mtime_ns - wall) / 1e9 for f in files]
            if any(t < 0 or t > elapsed + 0.01 for t in offsets):
                raise ValueError("Shard write timestamp outside map interval")
            stats["shard_last_write_s"] = offsets
            stats["shard_output_bytes"] = [f.stat().st_size for f in files]
        stages[name] = stats
        return result

    return measured


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--rows", type=int, default=8192)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--distribution", choices=("shuffled", "clustered"), required=True
    )
    args = parser.parse_args()
    checkout = args.checkout.resolve()
    git = ["git", "-c", f"safe.directory={checkout}", "-C", str(checkout)]
    sha = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output([*git, "status", "--porcelain", "--", "halo"])
    if sha != BASE or dirty:
        parser.error("Stock profile requires the pinned commit and a clean halo/ tree")
    cpus = sorted(os.sched_getaffinity(0))
    if (
        not 1 <= args.workers <= len(cpus)
        or not max(2, args.workers) <= args.rows <= 65536
    ):
        parser.error(
            "Workers exceed affinity or row count is outside development limits"
        )
    os.sched_setaffinity(0, cpus[: args.workers])
    for filename, expected in FILES.items():
        if (
            hashlib.sha256((args.tokenizer / filename).read_bytes()).hexdigest()
            != expected
        ):
            parser.error(f"Tokenizer file failed verification: {filename}")

    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    sys.path.insert(0, str(checkout))
    from datasets import Dataset
    from halo.data.pipeline.coordinated_map import scratch_dataset_maps
    from halo.data.preprocessed import tokenization
    from halo.data.preprocessed.metadata import PreprocessingConfig
    from halo.data.preprocessed.prepare_dataset_tool import load_tokenizer
    from tokenizers import Tokenizer

    if (
        Path(tokenization.__file__).resolve()
        != checkout / "halo/data/preprocessed/tokenization.py"
    ):
        raise RuntimeError("Halo import did not resolve to the specified checkout")
    config = PreprocessingConfig(
        model_name_or_path=str(args.tokenizer.resolve()),
        mode="text",
        pack_sequences=True,
        max_length=4096,
        num_proc=args.workers,
    )
    texts = corpus(args.rows, args.distribution)
    stages = {}
    with tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
        dataset = Dataset.from_dict({"text": texts})
        stack.enter_context(scratch_dataset_maps(str(Path(directory) / "maps")))
        for name in ("map", "filter"):
            attr = f"coordinated_{name}"
            stack.enter_context(
                patch.object(
                    tokenization,
                    attr,
                    observe(getattr(tokenization, attr), name, args.workers, stages),
                )
            )
        start = time.monotonic()
        tokenizer = load_tokenizer(config)
        loaded = time.monotonic()
        result = tokenization.tokenize_dataset(dataset, tokenizer, config, "train")
        elapsed = time.monotonic() - start
        native = Tokenizer.from_file(str(args.tokenizer / "tokenizer.json"))
        eos = native.token_to_id("<|return|>")
        if eos is None or eos != tokenizer.eos_token_id:
            raise ValueError("Unexpected GPT-OSS EOS")
        count, tokens = check_output(texts, result, native, eos)
        output_digest = digest(result)
    offsets = stages["map"]["shard_last_write_s"]
    print(
        json.dumps(
            {
                "profile": "stock-development",
                "commit": sha,
                "import_path": tokenization.__file__,
                "model": MODEL,
                "revision": REVISION,
                "tokenizer_hashes": FILES,
                "distribution": args.distribution,
                "seed": SEED,
                "workers": args.workers,
                "affinity": sorted(os.sched_getaffinity(0)),
                "rows": args.rows,
                "output_rows": count,
                "input_sha256": digest(texts),
                "output_sha256": output_digest,
                "tokens": tokens,
                "load_s": loaded - start,
                "elapsed_s": elapsed,
                "tokens_per_s": tokens / elapsed,
                "stages": stages,
                "finish_skew_fraction": (max(offsets) - mean(offsets)) / elapsed,
                "peak_parent_rss_kib": resource.getrusage(
                    resource.RUSAGE_SELF
                ).ru_maxrss,
                "peak_reaped_child_rss_kib": resource.getrusage(
                    resource.RUSAGE_CHILDREN
                ).ru_maxrss,
                "versions": {
                    k: version(k)
                    for k in ("tokenizers", "transformers", "datasets", "torch")
                },
            }
        )
    )


if __name__ == "__main__":
    main()
