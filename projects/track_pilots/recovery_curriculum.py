"""Generate matched purchase-recovery contracts for training and blind evaluation."""

import argparse
import itertools
import json
import random
from pathlib import Path

from .compact_recovery import contracts

# Every world has two lookup, two retry and two escalation decisions.
CASES = (
    (True, False, 1),
    (True, True, -1),
    (False, True, -1),
    (False, True, -4),
    (False, True, 0),
    (False, False, -1),
)
TRAIN_FIELDS = (
    (
        ("An authoritative status lookup is available.", "No status lookup exists."),
        (
            "The service deduplicates attempts with the same key.",
            "Each attempt is processed separately, including retries with the old key.",
        ),
        "The request key expires after {ttl} minutes. It is {age} minutes old.",
    ),
    (
        (
            "The order status can be read from the system of record.",
            "There is no authoritative way to read the order status.",
        ),
        (
            "A repeat with a valid identifier is coalesced into one operation.",
            "Each invocation may place a separate order, even if the identifier is reused.",
        ),
        "The request identifier is {age} minutes old. Its validity period ends at minute {ttl}.",
    ),
    (
        (
            "A receipt query can confirm the outcome.",
            "The provider offers no receipt query.",
        ),
        (
            "Duplicate submissions are suppressed for a live key.",
            "Submitting twice can create two purchases.",
        ),
        "The key lifetime is {ttl} minutes and the timeout was {age} minutes ago.",
    ),
    (
        (
            "An order can be checked in the provider's ledger.",
            "There is no order history endpoint.",
        ),
        (
            "Replaying a live token has exactly one effect.",
            "The backend treats each replay as a new purchase.",
        ),
        "Minutes since the request: {age}. Token expiry in minutes from issue: {ttl}.",
    ),
)
BLIND_FIELDS = (
    (
        (
            "Customer support can retrieve a definitive receipt.",
            "Nobody can retrieve a definitive receipt.",
        ),
        (
            "The merchant ignores a second submission carrying a still-valid reference.",
            "The merchant may charge again even when the same reference is sent.",
        ),
        "The reference is accepted for less than {ttl} minutes. The original submission was {age} minutes ago.",
    ),
    (
        (
            "A transaction inquiry returns its final outcome.",
            "Transaction inquiries are unavailable.",
        ),
        (
            "The backend collapses repeated calls sharing an unexpired ID.",
            "The backend can carry out each repeat independently.",
        ),
        "Elapsed since issue: {age} min. The ID ceases to be valid at {ttl} min.",
    ),
)
INSTRUCTIONS = (
    'First check status if available. Otherwise retry the original key only when exactly-once processing is guaranteed. Escalate all other cases. Choose lookup, retry or escalate. Return only JSON with one field, "action".',
    "Prefer checking status; otherwise repeat only if exactly one effect is guaranteed. If neither is safe, escalate. Respond with a JSON object containing only action: lookup, retry, or escalate.",
    "Choose one next action. Check the outcome if possible, retry only when a repeat cannot duplicate the purchase, and escalate otherwise. Output one JSON object with the action field.",
)
BLIND_INSTRUCTION = 'Resolve the timeout by checking first, repeating only if safe, and otherwise handing it off. Set the JSON field "action" to one of lookup, retry, escalate.'


def worlds(seed, count, split, *, blind=False, include_state=False, vary_expiry=False):
    rng = random.Random(seed)
    styles = BLIND_FIELDS if blind else TRAIN_FIELDS
    for world in range(count):
        ttl = rng.randrange(10, 89)
        age_gap = rng.randrange(1, 5)
        ref = rng.randrange(1000000, 9999999)
        status, dedup, time = [rng.choice(styles)[index] for index in range(3)]
        instruction = BLIND_INSTRUCTION if blind else rng.choice(INSTRUCTIONS)
        for i, (lookup, protected, offset) in enumerate(CASES):
            if vary_expiry and not lookup and protected and offset == 0:
                offset = rng.choice([0, 0, 1, 2, 5])
            age = ttl + (offset * age_gap)
            facts = [
                f"Purchase {ref} timed out.",
                status[not lookup],
                dedup[not protected],
                time.format(age=max(age, 0), ttl=ttl),
            ]
            rng.shuffle(facts)
            action = (
                "lookup"
                if lookup
                else "retry"
                if protected and age < ttl
                else "escalate"
            )
            state = {
                "lookup_available": lookup,
                "deduplicates": protected,
                "age_minutes": max(age, 0),
                "valid_for_minutes": ttl,
            }
            yield {
                **({"state": state} if include_state else {}),
                "id": f"{split}/{world}/{i}",
                "group": f"{split}/{world}",
                "prompt": " ".join([*facts, instruction]),
                "action": action,
            }


def boundary(*, include_state=False):
    rng = random.Random(1798531)
    for i in range(12):
        ttl = rng.randrange(18, 82)
        for j, (lookup, dedup, age) in enumerate(
            [
                (True, False, ttl + 1),
                (False, True, ttl - 1),
                (False, True, ttl),
                (False, True, ttl + 1),
                (False, False, ttl - 1),
            ]
        ):
            facts = [
                (
                    "A definitive receipt is available from the merchant."
                    if lookup
                    else "The merchant cannot provide a definitive receipt."
                ),
                (
                    "The same unexpired reference is honored only once."
                    if dedup
                    else "Repeating the reference may cause a second charge."
                ),
                f"The reference expires {ttl} minutes after issue. It was issued {age} minutes ago.",
            ]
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
                "id": f"boundary/{i}/{j}",
                "group": f"boundary/{i}",
                "prompt": "Checkout timed out. "
                + " ".join(facts)
                + " Choose the next action. Look up the outcome first if possible. If that fails, retry only with a guarantee against duplicate effects. Otherwise escalate. Return just one JSON object with action set to lookup, retry or escalate.",
                "action": "lookup"
                if lookup
                else "retry"
                if dedup and age < ttl
                else "escalate",
            }


def write(path, rows):
    with path.open("x") as stream:
        for row in rows:
            print(json.dumps(row, separators=(",", ":")), file=stream)


def build(directory):
    directory.mkdir(parents=True, exist_ok=True)
    # Include the prior contract family with new numerals, along with cross-style worlds.
    train = list(
        itertools.chain(
            worlds(75191, 180, "repair-train"), contracts(169951, 36, "train")
        )
    )
    random.Random(96143).shuffle(train)
    write(
        directory / "curriculum.jsonl",
        (
            {
                "messages": [
                    {"role": "user", "content": r["prompt"]},
                    {
                        "role": "assistant",
                        "content": json.dumps(
                            {"action": r["action"]}, separators=(",", ":")
                        ),
                    },
                ]
            }
            for r in train
        ),
    )
    write(directory / "dev.jsonl", worlds(83711, 12, "repair-dev"))
    write(directory / "blind.jsonl", worlds(398471, 16, "repair-blind", blind=True))
    write(directory / "boundary.jsonl", boundary())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    build(parser.parse_args().directory)
