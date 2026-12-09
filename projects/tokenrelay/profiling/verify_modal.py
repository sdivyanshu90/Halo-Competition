"""Compare a completed Modal development profile to the four local stock passes."""

import argparse
import json
from pathlib import Path

ORDER = ("shuffled", "clustered", "clustered", "shuffled")
FIELDS = (
    "commit",
    "model",
    "revision",
    "tokenizer_hashes",
    "versions",
    "workers",
    "seed",
    "distribution",
    "rows",
    "output_rows",
    "tokens",
    "input_sha256",
    "output_sha256",
)


def verify(local_dir, remote_file):
    reports = [json.loads(line) for line in remote_file.read_text().splitlines()]
    if len(reports) != len(ORDER):
        raise ValueError(f"Expected four Modal passes, received {len(reports)}")
    for i, (name, remote) in enumerate(zip(ORDER, reports), 1):
        prefix = local_dir / f"{i}-{name}"
        metadata = json.loads(prefix.with_suffix(".json").read_text())
        local = json.loads(prefix.with_suffix(".stdout").read_text().splitlines()[-1])
        if metadata["returncode"] != 0 or remote["image"] not in metadata["image"]:
            raise ValueError(f"Run {i}: baseline failed or image changed")
        if remote["distribution"] != name:
            raise ValueError(f"Unexpected distribution in pass {i}")
        for field in FIELDS:
            if remote[field] != local[field]:
                raise ValueError(f"Run {i}: {field} differs from stock")
    return reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("local_dir", type=Path)
    parser.add_argument("remote_file", type=Path)
    args = parser.parse_args()
    for report in verify(args.local_dir, args.remote_file):
        print(
            f"{report['distribution']}: exact, {report['tokens']} tokens, "
            f"{report['elapsed_s']:.3f}s, {100 * report['finish_skew_fraction']:.2f}% skew"
        )
