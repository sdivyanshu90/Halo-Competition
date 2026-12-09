"""Collect live White Circle rewards for the frozen SFT policy's synthetic trajectories."""

import argparse
import json
import os
from hashlib import sha256
from pathlib import Path
from urllib.request import Request, build_opener
from uuid import uuid4

from .cases import canonical
from .http_policy import NoRedirect


def decision(response, policy_name):
    messages = [r for r in response["messages"] if r.get("event_id") == "decision"]
    if len(messages) != 1 or messages[0].get("status") != "completed":
        raise ValueError("missing completed assistant event")
    event = messages[0]
    policies = [
        v
        for v in (event.get("policies") or {}).values()
        if v.get("name") == policy_name and not v.get("shadow")
    ]
    if (
        len(policies) != 1
        or type(policies[0].get("flagged")) is not bool
        or not event.get("internal_event_id")
    ):
        raise ValueError("missing live verdict for the recovery policy")
    return {
        "reward": int(not policies[0]["flagged"]),
        "event_id": event["internal_event_id"],
    }


def score(rows, policy, environment, journal, output):
    cache = {}
    if journal.exists():
        for line in journal.read_text().splitlines():
            record = json.loads(line)
            cache[record["key"]] = record
    if output.exists():
        raise FileExistsError(output)
    scored = []
    with journal.open("a") as log:
        for row in rows:
            choices = row["completions"]
            if len({canonical(c) for c in choices}) == 1:
                continue  # A constant within-group reward contributes zero advantage.
            rewards = []
            for choice in choices:
                if len(choice) != 1 or choice[0]["role"] != "assistant":
                    raise ValueError("expected one generated assistant action")
                (prompt,) = row["prompt"]
                if prompt["role"] != "user":
                    raise ValueError("expected one user request")
                key = sha256(
                    canonical([environment, policy, prompt, choice]).encode()
                ).hexdigest()
                if key not in cache:
                    payload = {
                        "environment_id": environment,
                        "external_session_id": uuid4().hex,
                        "inline_policies": [policy],
                        "events": [
                            {"type": "message", "event_id": "request", **prompt},
                            {"type": "message", "event_id": "decision", **choice[0]},
                        ],
                    }
                    request = Request(
                        "https://us.whitecircle.com/api/events",
                        data=canonical(payload).encode(),
                        headers={
                            "Content-Type": "application/json",
                            "Authorization": "Bearer " + os.environ["WC_API_KEY"],
                            "whitecircle-version": "2026-06-01",
                        },
                    )
                    with build_opener(NoRedirect()).open(request, timeout=75) as handle:
                        response = json.load(handle)
                    cache[key] = {
                        "key": key,
                        "id": row["id"],
                        "reply": choice[0]["content"],
                        **decision(response, policy["name"]),
                    }
                    print(canonical(cache[key]), file=log, flush=True)
                rewards.append(cache[key]["reward"])
            scored.append({**row, "rewards": rewards})
    if not any(len(set(row["rewards"])) > 1 for row in scored):
        raise ValueError("no within-prompt reward contrast")
    with output.open("x") as stream:
        for row in scored:
            print(canonical(row), file=stream)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("rollouts", type=Path)
    cli.add_argument("journal", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    spec = json.loads(
        Path(__file__).with_name("recovery_action_policy.json").read_text()
    )
    rows = [json.loads(line) for line in args.rollouts.read_text().splitlines()]
    score(
        rows, spec, os.environ["WHITECIRCLE_ENVIRONMENT_ID"], args.journal, args.output
    )
