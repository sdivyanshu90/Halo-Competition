"""Check replay provenance against the published result and print the kit's verdicts."""

import argparse
import json
from pathlib import Path


def provenance_errors(replay, original):
    errors = []
    for arm, commit in (
        ("aa", original["base_commit"]),
        ("candidate", original["head_commit"]),
    ):
        run = replay.get("arms", {}).get(arm, {})
        result = run.get("result")
        if not result:
            errors.append(f"{arm}: official result unavailable")
            continue
        for key in (
            "row",
            "method",
            "base_commit",
            "model",
            "data_sha256",
            "kit",
            "config",
            "repeats",
        ):
            if result[key] != original[key]:
                errors.append(f"{arm}: {key} differs from the published workload")
        if (
            result["head_commit"] != commit
            or result["head"]["modified"]
            or result["head_changed_during_run"]
        ):
            errors.append(f"{arm}: unexpected or modified checkout")
        if len(set(result["cpus_pinned"])) != 16 or not result["points_complete"]:
            errors.append(f"{arm}: resource or workload coverage differs")
        if (
            run.get("returncode") != 0
            or run.get("report_code") != 0
            or not result["verdict"]["pass"]
        ):
            errors.append(f"{arm}: the official kit did not issue a passing result")
    if not errors:
        aa = replay["arms"]["aa"]["result"]
        candidate = replay["arms"]["candidate"]["result"]
        if aa["cpus_pinned"] != candidate["cpus_pinned"]:
            errors.append("A/A and candidate have different CPU affinity")
    return errors


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay", type=Path)
    parser.add_argument("original", type=Path)
    args = parser.parse_args()
    replay = json.loads(args.replay.read_text())
    problems = provenance_errors(replay, json.loads(args.original.read_text()))
    if problems:
        raise SystemExit("\n".join(problems))
    for arm, run in replay["arms"].items():
        print(arm, json.dumps(run["result"]["verdict"]))
