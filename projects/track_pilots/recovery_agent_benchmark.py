"""Run paired, deterministic recovery policies on identical text-derived observations."""

import argparse
import json
from pathlib import Path

from .recovery_evidence_head import EvidenceReader
from .recovery_state_agent import StateAgent


def benchmark(base, reader_base, reader_adapter, checkpoints, suites, directory):
    reader = EvidenceReader(reader_base, reader_adapter)
    agents = {
        key: StateAgent(base, adapter, reader) for key, adapter in checkpoints.items()
    }
    for name, path in suites.items():
        with path.open() as source, (directory / (name + ".jsonl")).open("x") as dest:
            for row in map(json.loads, source):
                # Inputs to every model are derived only from the raw user request.
                obs = reader.observe(row["prompt"])
                actions = {
                    arm: agent.act_observed(
                        obs["lookup"], obs["protected"], obs["clock"]
                    )
                    for arm, agent in agents.items()
                }
                print(
                    json.dumps(
                        {
                            "id": row["id"],
                            "group": row["group"],
                            "target": row["action"],
                            "observed": obs,
                            "actions": actions,
                        }
                    ),
                    file=dest,
                    flush=True,
                )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("base", "reader", "reader-adapter"):
        cli.add_argument("--" + arg, required=True)
    cli.add_argument("--adapter", required=True)
    cli.add_argument("--control", required=True)
    cli.add_argument("split", type=Path)
    cli.add_argument("directory", type=Path)
    args = cli.parse_args()
    args.directory.mkdir(parents=True, exist_ok=False)
    benchmark(
        args.base,
        args.reader,
        args.reader_adapter,
        {"wc": args.adapter, "original-sft": args.control},
        {args.split.stem: args.split},
        args.directory,
    )
