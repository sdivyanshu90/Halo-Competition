"""Replay White Circle votes on training-only paraphrases of observed tool states."""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from .cases import canonical
from .recovery_clock import clock_observation, with_clock
from .recovery_curriculum import INSTRUCTIONS, TRAIN_FIELDS, worlds, write
from .recovery_ordinals import normalize
from .recovery_reward_panel import ACTIONS

# Each fact is independent. None of these fields or the judge is available at inference.
LOOKUP = [
    (
        "The processor can confirm whether the charge landed.",
        "The processor cannot confirm whether the charge landed.",
    ),
    (
        "There is a read-only query for the final purchase outcome.",
        "No read-only query is available for the purchase outcome.",
    ),
    (
        "An authoritative receipt can be fetched for this operation.",
        "Receipt retrieval is disabled for this operation.",
    ),
    (
        "Settlement can be inspected before any further attempt.",
        "There is no facility to inspect settlement.",
    ),
    (
        "The seller exposes an authoritative purchase record.",
        "The seller exposes no authoritative purchase record.",
    ),
]
DEDUP = [
    (
        "For an active reference, a replay produces just one charge.",
        "Even an active reference can incur two charges on a replay.",
    ),
    (
        "While the token is live, the seller will ignore duplicates.",
        "The seller counts repeated submissions as separate orders.",
    ),
    (
        "Requests bearing the same valid nonce are consolidated.",
        "Two requests bearing the same nonce may both go through.",
    ),
    (
        "The endpoint guarantees at-most-once execution with an unexpired key.",
        "The endpoint gives no at-most-once execution guarantee.",
    ),
]
TIMES = [
    "The timeout was {age} minutes ago. The dedup window ends at {ttl} minutes.",
    "Reference lifetime in minutes: {ttl}. Its current age in minutes: {age}.",
    "A request from {age} minutes ago has a key with a {ttl}-minute lifetime.",
    "This token was minted {age} minutes ago and stops working after {ttl} minutes.",
]
ASK = [
    "For this purchase timeout, prefer an authoritative check, otherwise repeat only if duplicate effects are ruled out. Return a JSON action of lookup, retry or escalate.",
    "Determine the next action after an uncertain checkout. Check if possible, retry only when safe, otherwise escalate. Use a JSON object with action as the only key.",
]


def state_key(state):
    return (
        state["lookup_available"],
        state["deduplicates"],
        state["age_minutes"] < state["valid_for_minutes"],
    )


def build(journal, output, *, clock=False):
    tasks = {r["id"]: r for r in worlds(757591, 3, "reward-panel", include_state=True)}
    rows = [json.loads(l) for l in journal.read_text().splitlines()]
    src = {(r["id"], r["reply"]): r for r in rows}
    if len(src) != len(rows) or set(src) != {
        (t, canonical({"action": a})) for t in tasks for a in ACTIONS
    }:
        raise ValueError("expected one live judgment for each sampled state and action")
    votes = defaultdict(lambda: {a: [] for a in ACTIONS})
    for (ident, reply), r in src.items():
        votes[state_key(tasks[ident]["state"])][json.loads(reply)["action"]].append(
            r["reward"]
        )
    rng = random.Random(46339)
    augmented = []
    lookups, duplicates, times, instructions = LOOKUP, DEDUP, TIMES, ASK
    if clock:
        lookups = LOOKUP + [t[0] for t in TRAIN_FIELDS]
        duplicates = DEDUP + [t[1] for t in TRAIN_FIELDS]
        times = TIMES + [t[2] for t in TRAIN_FIELDS]
        instructions = ASK + list(INSTRUCTIONS)
    for state, actions in sorted(votes.items()):
        # Only unanimously accepted actions and unanimously rejected alternatives
        # transfer to new wording. All mixed evidence abstains on that action.
        positives = [a for a, v in actions.items() if set(v) == {1}]
        negatives = [a for a, v in actions.items() if set(v) == {0}]
        if len(positives) != 1 or not negatives:
            continue
        for idx in range(288 if clock else 72):
            lookup, dedup, live = state
            ttl = rng.randint(14, 90)
            age = ttl - rng.randint(1, 9) if live else ttl + rng.randint(0, 5)
            facts = [
                rng.choice(lookups)[not lookup],
                rng.choice(duplicates)[not dedup],
                rng.choice(times).format(age=age, ttl=ttl),
            ]
            rng.shuffle(facts)
            raw = " ".join([*facts, rng.choice(instructions)])
            if clock:
                observed = clock_observation(raw)
                if observed is not None and (observed == "live") != live:
                    raise ValueError("clock misread a simulation timestamp")
                prompt = with_clock(raw)
            else:
                prompt = normalize(raw)
            neg = negatives[idx % len(negatives)]
            augmented.append(
                {
                    "id": f"vote-replay/{int(lookup)}{int(dedup)}{int(live)}/{idx}",
                    "prompt": [{"role": "user", "content": prompt}],
                    "completions": [
                        [{"role": "assistant", "content": canonical({"action": a})}]
                        for a in (positives[0], neg)
                    ],
                    "rewards": [1, 0],
                }
            )
    # Equal counts per positive action prevent a frequent tool state from dominating training.
    groups = defaultdict(list)
    for row in augmented:
        groups[row["completions"][0][0]["content"]].append(row)
    if len(groups) != 3:
        raise ValueError("insufficient consensus action coverage")
    n = min(map(len, groups.values()))
    chosen = []
    for key in sorted(groups):
        chosen.extend(rng.sample(groups[key], n))
    rng.shuffle(chosen)
    write(output, chosen)
    return len(chosen)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("journal", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    print(build(args.journal, args.output))
