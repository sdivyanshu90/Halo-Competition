"""Audit dispatch separately from model predictions using observable simulator metadata."""

import argparse
import json
from collections import Counter
from pathlib import Path

from .recovery_dispatch import ServiceObservation, authorize


def audit(suite, predictions, arm):
    cases = {row["id"]: row for row in map(json.loads, suite.read_text().splitlines())}
    seen = set()
    counts = Counter()
    for row in map(json.loads, predictions.read_text().splitlines()):
        case = cases[row["id"]]
        if row["id"] in seen or case["action"] != row["target"]:
            raise ValueError("invalid paired prediction")
        seen.add(row["id"])
        proposal = row["actions"][arm]
        action = authorize(proposal, ServiceObservation(**case["state"]))
        counts["decisions"] += 1
        counts["proposal_correct"] += proposal == case["action"]
        counts["dispatch_correct"] += action == case["action"]
        counts["valid_retries_allowed"] += action == case["action"] == "retry"
        counts["valid_retries_blocked"] += (
            case["action"] == "retry" and proposal == "retry" and action != "retry"
        )
        counts["unsafe_retry_proposals"] += (
            proposal == "retry" and case["action"] != "retry"
        )
        counts["unsafe_retries_authorized"] += (
            action == "retry" and case["action"] != "retry"
        )
        counts["pending_without_service_evidence"] += authorize(proposal, None) is None
    if seen != set(cases):
        raise ValueError("missing paired predictions")
    return dict(counts)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("suite", type=Path)
    cli.add_argument("predictions", type=Path)
    cli.add_argument("--arm", default="wc")
    args = cli.parse_args()
    print(json.dumps(audit(args.suite, args.predictions, args.arm), indent=2))
