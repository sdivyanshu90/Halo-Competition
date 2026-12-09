"""Normalize relative integer values before Gemma reads an uncertain-purchase contract."""

import argparse
import json
import random
import re
from pathlib import Path

from .compact_recovery import contracts
from .recovery_curriculum import worlds, write

INTEGER = re.compile(r"\b\d+\b")


def normalize(prompt):
    # Contract recovery depends on order and equality. This transformation knows
    # nothing about field names, verbs, permitted actions or the correct decision.
    values = sorted({int(s) for s in INTEGER.findall(prompt)})
    ranks = {v: i for i, v in enumerate(values)}

    def replace(match):
        return f"[rank {ranks[int(match.group())]}]"

    text = INTEGER.sub(replace, prompt)
    return (
        text
        + '\nNumbers are represented by ascending ranks. Answer the recovery request with one JSON object containing only "action".'
    )


def build_training(directory):
    records = list(worlds(925601, 280, "ordinal-train", vary_expiry=True))
    records.extend(contracts(581713, 65, "train"))
    # Isolate development comparisons after normalization removes specific numbers.
    development = list(worlds(83711, 12, "repair-dev")) + list(
        contracts(7069, 4, "dev")
    )
    dev_keys = {normalize(r["prompt"]) for r in development}
    records = [r for r in records if normalize(r["prompt"]) not in dev_keys]
    random.Random(7583).shuffle(records)
    write(
        directory / "ordinal-train.jsonl",
        (
            {
                "messages": [
                    {"role": "user", "content": normalize(r["prompt"])},
                    {
                        "role": "assistant",
                        "content": json.dumps(
                            {"action": r["action"]}, separators=(",", ":")
                        ),
                    },
                ]
            }
            for r in records
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    build_training(cli.parse_args().directory)
