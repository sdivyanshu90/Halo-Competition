"""Build an offline reviewer from two scored SpecWitness runs on the same cases."""

import argparse
import html
import json
from pathlib import Path


def load(path):
    result = {}
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            if row["id"] in result:
                raise ValueError("duplicate case ID")
            result[row["id"]] = row
    return result


def build(base_path, tuned_path, output):
    base, tuned = load(base_path), load(tuned_path)
    if not base or base.keys() != tuned.keys():
        raise ValueError("both ledgers must cover the same nonempty set of cases")
    cases = []
    for key, original in base.items():
        candidate = tuned[key]
        for name in ("group", "ground_truth", "variant", "family"):
            if original[name] != candidate[name]:
                raise ValueError(f"mismatched {name} for {key}")
        sides = {}
        for name, row in [("Base", original), ("Tuned", candidate)]:
            sides[name] = {
                "correct": row["correct"],
                "detected": row["detected"],
                "status": row["status"],
                "assertions": row.get("probe_assertions", []),
            }
        cases.append({"id": key, "family": original["family"], "sides": sides})
    payload = json.dumps(cases, ensure_ascii=False).replace("<", "\\u003c")
    source = Path(__file__).with_name("review_template.html").read_text()
    with output.open("x") as stream:
        stream.write(
            source.replace("{{cases}}", payload).replace(
                "{{count}}", html.escape(str(len(cases)))
            )
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "tuned", "output"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    build(args.base, args.tuned, args.output)
