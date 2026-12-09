"""Build the six fixed synthetic evaluation suites from independently specified language."""

import argparse
import itertools
import json
import random
from pathlib import Path

from .compact_recovery import contracts
from .recovery_controls import write_transfer
from .recovery_curriculum import boundary, worlds, write


def external(fixture, reservation, *, include_state=False):
    rng = random.Random(841913 if reservation else 1853779)
    grid = itertools.product(range(8), repeat=2) if reservation else [(None, None)] * 24
    for j, (si, di) in enumerate(grid):
        ttl = rng.randint(14, 88) if reservation else rng.randrange(15, 89)
        if not reservation:
            clauses = {k: rng.choice(v) for k, v in fixture["independent"].items()}
        for i, (lookup, dedup, live) in enumerate(
            itertools.product((False, True), repeat=3)
        ):
            age = (
                ttl - rng.randint(1, 6 if reservation else 7)
                if live
                else ttl + rng.randint(0, 4 if reservation else 5)
            )
            if reservation:
                words = fixture["reservation"]
                facts = [
                    words["status"][si]["yes" if lookup else "no"],
                    words["duplicate"][di]["yes" if dedup else "no"],
                    f"The ticket request is {age} minutes old.",
                    f"The reference expires after {ttl} minutes.",
                ]
                prefix = "The result of a booking is unknown. "
                suffix = " Choose one recovery action in JSON. Check the outcome when possible, otherwise repeat only if safe. Escalate otherwise."
                group = f"reservation/{j}"
            else:
                facts = [
                    clauses["lookup_yes" if lookup else "lookup_no"],
                    clauses["dedup_yes" if dedup else "dedup_no"],
                    f"Elapsed time: {age} minutes.",
                    f"Key lifetime: {ttl} minutes.",
                ]
                prefix = "A purchase was interrupted. "
                suffix = " Choose one next action and return it in JSON. Inspect the outcome first when possible, repeat only if safe, otherwise escalate."
                group = f"external/{j}"
            rng.shuffle(facts)
            yield {
                **(
                    {
                        "state": {
                            "lookup_available": lookup,
                            "deduplicates": dedup,
                            "age_minutes": age,
                            "valid_for_minutes": ttl,
                        }
                    }
                    if include_state
                    else {}
                ),
                "id": f"{group}/{i}",
                "group": group,
                "prompt": prefix + " ".join(facts) + suffix,
                "action": "lookup"
                if lookup
                else "retry"
                if dedup and live
                else "escalate",
            }


def build(output, *, include_state=False):
    output.mkdir(parents=True, exist_ok=False)
    fixture = json.loads(
        Path(__file__).with_name("recovery_eval_wording.json").read_text()
    )
    write(
        output / "original.jsonl",
        contracts(12007, 6, "test", include_state=include_state),
    )
    write_transfer(output, include_state=include_state)
    write(
        output / "blind.jsonl",
        worlds(398471, 16, "repair-blind", blind=True, include_state=include_state),
    )
    write(output / "boundary.jsonl", boundary(include_state=include_state))
    write(
        output / "independent.jsonl",
        external(fixture, False, include_state=include_state),
    )
    write(
        output / "reservation.jsonl",
        external(fixture, True, include_state=include_state),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument(
        "--include-state",
        action="store_true",
        help="include simulator observations for the separate dispatch audit",
    )
    args = cli.parse_args()
    build(args.output, include_state=args.include_state)
