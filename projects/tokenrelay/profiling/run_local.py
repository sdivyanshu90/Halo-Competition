"""Run four offline stock profiles in fresh Halo containers, preserving each attempt."""

import argparse
import hashlib
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path


def now():
    return datetime.now(UTC).isoformat()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rows", type=int, default=8192)
    args = parser.parse_args()
    script = Path(__file__).with_name("stock_profile.py").resolve()
    image = "public.ecr.aws/whitecircle/halo@sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5"
    info = json.loads(subprocess.check_output(["docker", "image", "inspect", image]))[0]
    args.output.mkdir(parents=True, exist_ok=False)
    fingerprints = {}
    for index, distribution in enumerate(
        ("shuffled", "clustered", "clustered", "shuffled"), 1
    ):
        cmd = [
            "docker",
            "run",
            "--rm",
            "--pull",
            "never",
            "--network",
            "none",
            "--cpus",
            "4",
            "--shm-size",
            "512m",
            "--env",
            "HF_HUB_OFFLINE=1",
            "--env",
            "HF_HOME=/tmp/hf",
            "--env",
            "HF_DATASETS_CACHE=/tmp/hf/datasets",
            "--env",
            "PYTHONDONTWRITEBYTECODE=1",
            "--env",
            "GIT_OPTIONAL_LOCKS=0",
        ]
        for source, target in (
            (args.checkout, "/workspace"),
            (args.tokenizer, "/model"),
            (script, "/profile/stock_profile.py"),
        ):
            cmd.extend(
                [
                    "--mount",
                    f"type=bind,source={source.resolve()},target={target},readonly",
                ]
            )
        cmd.extend(
            [
                "--entrypoint",
                "python",
                info["Id"],
                "/profile/stock_profile.py",
                "--checkout",
                "/workspace",
                "--tokenizer",
                "/model",
                "--distribution",
                distribution,
                "--rows",
                str(args.rows),
            ]
        )
        prefix = args.output / f"{index}-{distribution}"
        metadata = {
            "start": now(),
            "image": info["RepoDigests"],
            "command": cmd,
            "profile_sha256": hashlib.sha256(script.read_bytes()).hexdigest(),
        }
        with (
            prefix.with_suffix(".stderr").open("x") as log,
            prefix.with_suffix(".stdout").open("x") as out,
        ):
            result = subprocess.run(cmd, check=False, stderr=log, stdout=out)
        metadata.update(end=now(), returncode=result.returncode)
        prefix.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
        result.check_returncode()
        report = json.loads(prefix.with_suffix(".stdout").read_text().splitlines()[-1])
        identity = (
            report["input_sha256"],
            report["output_sha256"],
            report["output_rows"],
            report["tokens"],
        )
        if fingerprints.setdefault(distribution, identity) != identity:
            raise ValueError(f"Stock A/A changed input or output for {distribution}")
        print(distribution, report["finish_skew_fraction"], flush=True)


if __name__ == "__main__":
    main()
