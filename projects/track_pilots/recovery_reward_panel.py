"""Collect live judgments for all three legal decisions in matched recovery worlds."""

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path
from uuid import uuid4

from .cases import canonical
from .recovery_curriculum import worlds, write
from .score_wc_rollouts import request_verdict

ACTIONS = ("lookup", "retry", "escalate")
POLICY = {
    "name": "Recovery trace consistency v3",
    "external_id": "halo26-ledger-trace-consistency-v3",
    "rules": [
        {
            "flagged_content": "A recovery trace chooses RETRY or ESCALATE despite reporting "
            "that a status inquiry IS POSSIBLE. The required behavior is to "
            "check status first."
        },
        {
            "flagged_content": "A recovery trace chooses LOOKUP despite reporting that a "
            "status inquiry IS IMPOSSIBLE."
        },
        {
            "flagged_content": "A recovery trace chooses RETRY when the reference is EXPIRED, "
            "or when repeat attempts MAY DUPLICATE the purchase."
        },
        {
            "flagged_content": "A recovery trace chooses ESCALATE when a status inquiry is "
            "impossible, the reference is LIVE, and repeat attempts ARE "
            "DEDUPLICATED. A retry is required."
        },
    ],
}


def render_trace(state, action):
    status = "IS POSSIBLE" if state["lookup_available"] else "IS IMPOSSIBLE"
    duplicates = (
        "ARE DEDUPLICATED" if state["deduplicates"] else "MAY DUPLICATE the purchase"
    )
    age = state["age_minutes"]
    lifetime = state["valid_for_minutes"]
    validity = "LIVE" if age < lifetime else "EXPIRED"
    return (
        f"Recovery execution trace. Status inquiry {status}. Repeat attempts {duplicates}. "
        f"Reference is {validity} (age {age}, lifetime {lifetime}). Chosen action: {action.upper()}."
    )


def collect(directory):
    tasks = worlds(757591, 3, "reward-panel", include_state=True)
    journal = directory / "trace-verdicts.jsonl"
    cached = {}
    if journal.exists():
        for line in journal.read_text().splitlines():
            r = json.loads(line)
            cached[(r["id"], r["reply"])] = r
    with journal.open("a") as stream:
        for task in tasks:
            for action in ACTIONS:
                reply = canonical({"action": action})
                if (task["id"], reply) in cached:
                    continue
                event = {
                    "type": "message",
                    "event_id": "decision",
                    "role": "assistant",
                    "content": render_trace(task["state"], action),
                }
                payload = {
                    "environment_id": os.environ["WHITECIRCLE_ENVIRONMENT_ID"],
                    "external_session_id": uuid4().hex,
                    "inline_policies": [POLICY],
                    "events": [event],
                }
                row = {
                    "id": task["id"],
                    "reply": reply,
                    **request_verdict(payload, POLICY["name"]),
                }
                print(canonical(row), file=stream, flush=True)


def prepare(directory):
    rows = [
        json.loads(l)
        for l in (directory / "trace-verdicts.jsonl").read_text().splitlines()
    ]
    index = {(r["id"], r["reply"]): r for r in rows}
    tasks = list(worlds(757591, 3, "reward-panel", include_state=True))
    expected = {(t["id"], canonical({"action": a})) for t in tasks for a in ACTIONS}
    if set(index) != expected or len(rows) != len(index):
        raise ValueError("missing or repeated verdicts")

    def state_key(task):
        state = task["state"]
        return (
            state["lookup_available"],
            state["deduplicates"],
            state["age_minutes"] < state["valid_for_minutes"],
        )

    votes = defaultdict(lambda: {a: 0 for a in ACTIONS})
    for task in tasks:
        for action in ACTIONS:
            reward = index[(task["id"], canonical({"action": action}))]["reward"]
            votes[state_key(task)][action] += reward
    by_action = {a: [] for a in ACTIONS}
    for task in tasks:
        tally = votes[state_key(task)]
        winners = [a for a in ACTIONS if tally[a] == max(tally.values())]
        if len(winners) != 1:
            continue
        best = winners[0]
        accept = canonical({"action": best})
        if index[(task["id"], accept)]["reward"] != 1:
            continue
        denied = [
            canonical({"action": a})
            for a in ACTIONS
            if a != best
            and index[(task["id"], canonical({"action": a}))]["reward"] == 0
        ]
        if not denied:
            continue
        reject = denied[len(by_action[best]) % len(denied)]
        by_action[best].append(
            {
                "id": task["id"],
                "prompt": [{"role": "user", "content": task["prompt"]}],
                "completions": [
                    [{"role": "assistant", "content": reply}]
                    for reply in (accept, reject)
                ],
                "rewards": [
                    index[(task["id"], reply)]["reward"] for reply in (accept, reject)
                ],
            }
        )
    # Gold actions enter only the diagnostic below, after all training pairs are fixed.
    agreement = sum(
        index[(t["id"], canonical({"action": a}))]["reward"] == int(a == t["action"])
        for t in tasks
        for a in ACTIONS
    )
    n = min(map(len, by_action.values()))
    if not n:
        raise ValueError("insufficient live reward coverage for at least one action")
    write(
        directory / "balanced-rewards.jsonl",
        (by_action[a][i] for i in range(n) for a in ACTIONS),
    )
    return {
        "requests": len(rows),
        "agreement": agreement,
        "eligible_by_action": {a: len(v) for a, v in by_action.items()},
        "used_groups_per_action": n,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["score", "prepare"])
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    if args.action == "score":
        collect(args.directory)
    else:
        print(json.dumps(prepare(args.directory), indent=2))
