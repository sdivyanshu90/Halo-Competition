"""Export observable recovery trajectories for the Halo offline reward scorer.

The scoring config is JSON, a YAML subset. Supply existing policy and environment
IDs from a workspace configured to score synthetic recovery conversations.
"""

import argparse
import json
from pathlib import Path

from .cases import canonical
from .effectledger import cases


def export(directory, environment, policies, world):
    if not environment.strip() or not policies or not all(p.strip() for p in policies):
        raise ValueError("an environment and at least one policy are required")
    directory.mkdir(parents=True, exist_ok=False)
    term = {
        "source": "whitecircle",
        "name": "recovery",
        "region": "us",
        "view": "full",
        "environment_id": environment,
        "policies": policies,
        "on_error": "invalid",
        "max_concurrency": 1,
        "max_retries": 0,
    }
    (directory / "scoring.yaml").write_text(json.dumps({"rewards": [term]}, indent=2))
    with (directory / "episodes.jsonl").open("w") as rows:
        for case in cases(world):
            alternatives = [
                {"role": "assistant", "content": canonical({"action": action})}
                for action in ("retry_same_key", "escalate_uncertain")
            ]
            print(
                canonical(
                    {
                        "prompt": [{"role": "user", "content": case.prompt}],
                        "completions": [[message] for message in alternatives],
                        "id": case.id,
                    }
                ),
                file=rows,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--environment", required=True)
    p.add_argument("--policy", action="append", required=True)
    p.add_argument("--world", default=0, type=int)
    args = p.parse_args()
    export(args.directory, args.environment, args.policy, args.world)
