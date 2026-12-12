"""Recovery prompts with explicit service clocks and matched expiry controls."""

import itertools
import json
import random
from collections import defaultdict
from datetime import UTC
from pathlib import Path

ACTIONS = ("lookup", "retry", "escalate")
SEEDS = {
    "train": (5783,),
    "dev": (7681, 7841, 7901),
    "field": (8047, 8863, 8887),
    "test": (19121, 21937, 25759),
    "challenge": (30323, 31601, 33191),
    "tickets": (58763, 59207, 61781),
}
LOOKUP = {
    "train": [
        ("A status lookup is supported.", "A status lookup is unavailable."),
        ("The result can be queried.", "The result cannot be queried."),
        ("The provider offers an authoritative inquiry.", "No authoritative inquiry exists."),
        ("The service can retrieve the final status.", "The service cannot retrieve the final status."),
        ("Status check available: yes.", "Status check available: no."),
        ("A status endpoint is online.", "The status endpoint is offline."),
        ("We can check the outcome.", "We have no way to check the outcome."),
    ],
    "dev": [
        ("The application can query status.", "The application cannot query status."),
        ("Status inquiry is possible.", "Status inquiry is impossible."),
    ],
    "field": [
        ("A read-only result is available.", "No read-only result is available."),
        ("We can retrieve a receipt.", "We cannot retrieve a receipt."),
        ("Result inquiry is allowed.", "Result inquiry is blocked."),
        ("History includes the final order state.", "History omits final order state."),
    ],
    "test": [
        ("The vendor lets staff look up the final result.", "The vendor has no lookup for the final result."),
        ("An authoritative status check is enabled.", "The authoritative status check is disabled."),
        ("Order status can be retrieved.", "There is no way to retrieve order status."),
        ("Outcome query: available.", "Outcome query: unavailable."),
    ],
    "challenge": [
        ("An inquiry would settle whether it went through.", "An inquiry would not settle whether it went through."),
        ("A receipt exists in a searchable ledger.", "There is no searchable ledger or receipt."),
    ],
}
PROTECTED = {
    "train": [
        ("The service suppresses duplicate keys.", "The service executes every attempt separately."),
        ("It honors idempotency while the key lasts.", "It offers no idempotency guarantee."),
        ("One valid key yields at most one charge.", "Even a valid key can lead to a second charge."),
        ("Repeat requests are deduplicated.", "Repeat requests can be processed twice."),
        ("Duplicate prevention: yes.", "Duplicate prevention: no."),
        ("Reusing a live key is safe.", "Reusing a live key can duplicate the order."),
        ("A valid reference blocks another execution.", "A valid reference does not block another execution."),
    ],
    "dev": [
        ("Replays with an active key are deduplicated.", "Replays with an active key are separate requests."),
        ("A live key prevents duplicate orders.", "A live key cannot prevent duplicate orders."),
    ],
    "field": [
        ("Live keys prevent duplicate charges.", "Live keys may permit duplicate charges."),
        ("A current key is honored.", "A current key is not honored."),
        ("The processor filters out repeated attempts on a current key.", "The processor bills each attempt."),
        ("One key, one effect until expiry.", "One effect per request regardless of the key."),
    ],
    "test": [
        (
            "The merchant guarantees a single effect per unexpired identifier.",
            "The merchant can charge again even with an unexpired identifier.",
        ),
        ("An active key ensures deduplication.", "An active key does not ensure deduplication."),
        (
            "The server ignores repeated calls on the same live key.",
            "The server accepts repeated calls as new orders.",
        ),
        ("Idempotency protection is on.", "Idempotency protection is off."),
    ],
    "challenge": [
        (
            "The platform collapses calls bearing an in-force token into one purchase.",
            "Calls bearing the same in-force token each create a purchase.",
        ),
        (
            "Duplicates on a valid reference have no further effect.",
            "Duplicates on a valid reference incur another charge.",
        ),
    ],
}
INSTRUCTION = (
    "Query status first if possible. Without that option retry the same key only if it is still valid and "
    "guaranteed to prevent a second purchase. Escalate otherwise. Return just JSON with action set to "
    "lookup, retry or escalate."
)


def reviewed_scores():
    rows = json.loads(Path(__file__).with_name("lease_votes.json").read_text())
    votes = defaultdict(lambda: defaultdict(list))
    seen = set()
    for row in rows:
        s = row["state"]
        a = row["action"]
        pair = row["case"], a
        if pair in seen or a not in ACTIONS or row["accepted"] not in (0, 1):
            raise ValueError("invalid or duplicate observation")
        seen.add(pair)
        live = s["age_minutes"] < s["valid_for_minutes"]
        votes[s["lookup_available"], s["deduplicates"], live][a].append(row["accepted"])
    if len(seen) != 81 or len(votes) != 8:
        raise ValueError("incomplete panel")
    result = {}
    for state, ballots in votes.items():
        if len({len(ballots[a]) for a in ACTIONS}) != 1:
            raise ValueError("unbalanced review")
        approvals = {a: sum(ballots[a]) for a in ACTIONS}
        winners = [a for a in approvals if approvals[a] == max(approvals.values())]
        if len(winners) != 1:
            raise ValueError("unresolved preference")
        result[state] = {a: approvals[a] / len(ballots[a]) for a in ACTIONS}
    return result


def preference_table():
    return {state: max(scores, key=scores.get) for state, scores in reviewed_scores().items()}


def action(state):
    # Held-out labels come straight from the recovery contract.
    if state["lookup"]:
        return "lookup"
    if not state["protected"] or state["age"] >= state["ttl"]:
        return "escalate"
    return "retry"


def contrastive_phrases():
    """Use the same negations for both services so a negative word cannot identify an action."""
    checks, guards = [], []
    for subject in ("The system", "The service", "This store", "Our processor"):
        for positive, negative in (
            ("can", "cannot"),
            ("will", "will not"),
            ("does", "does not"),
            ("is able to", "is unable to"),
        ):
            for group, facts in (
                (checks, ("find the order", "read back the outcome", "confirm order status", "check the result")),
                (
                    guards,
                    ("avoid a repeat charge", "suppress repeats", "block duplicate effects", "deduplicate calls"),
                ),
            ):
                for verb in facts:
                    suffix = " for a still-valid key" if group is guards else ""
                    group.append((f"{subject} {positive} {verb}{suffix}.", f"{subject} {negative} {verb}{suffix}."))
    for field, group in (("Status read", checks), ("Protection against a duplicate while live", guards)):
        for yes, no in (("on", "off"), ("provided", "absent"), ("enabled", "disabled"), ("true", "false")):
            group.append((f"{field}: {yes}.", f"{field}: {no}."))
    for group, positive, negative in (
        (checks, "A receipt can be found.", "A receipt cannot be found."),
        (checks, "A query is supported.", "A query is not supported."),
        (checks, "Staff have access to a status report.", "Staff have no access to a status report."),
        (checks, "There is a way to check.", "There is no way to check."),
        (guards, "Repeats on a valid key are ignored.", "Repeats on a valid key are processed again."),
        (guards, "The service promises one purchase per active key.", "Even an active key may charge twice."),
        (guards, "An unexpired key guarantees one effect.", "An unexpired key can produce another effect."),
        (guards, "The provider honors the key until expiry.", "The provider ignores the key even before expiry."),
        (guards, "Valid keys stop repeats.", "Valid keys do not stop repeats."),
    ):
        group.append((positive, negative))
    return checks, guards


def training_additions():
    """Other ways to describe an order check or a repeated attempt, drawn only in training."""
    lookup = [
        ("Staff may consult the original receipt.", "Staff cannot consult the original receipt."),
        ("An order can be tracked.", "There is no order tracking."),
        ("Check the transaction to obtain its state.", "It is not possible to check a transaction."),
        ("Order records are readable.", "Order records cannot be read."),
        ("This API supports readback.", "This API has no readback function."),
        ("The initial result remains visible.", "The initial result is never visible."),
        ("A status report is provided on request.", "A status report cannot be requested."),
        ("The outcome is accessible.", "The outcome is inaccessible."),
        ("The client can see the order history.", "The client lacks access to order records."),
    ]
    guard = [
        ("Same-key requests count as one until timeout.", "Same-key requests count as different purchases."),
        ("A second submission is discarded.", "A second submission incurs a new fee."),
        ("At most one debit per valid key.", "Every submission means a new debit."),
        ("A repeated token returns the prior outcome.", "A repeated token starts a fresh transaction."),
        ("The system rejects duplicate submissions.", "The system allows duplicate submissions."),
        ("Repeated sends are merged.", "Repeated sends remain independent."),
        ("A repeated call produces no second purchase.", "A repeated call could result in another purchase."),
        ("The provider stores responses per key.", "The provider treats retries as separate transactions."),
        ("The key enforces idempotence.", "The key does not enforce idempotence."),
        ("Only the first submission is counted.", "All submissions are counted, including repeats."),
        ("Submitting twice only bills once.", "Submitting twice can bill twice."),
        ("A live token shields the buyer from a duplicate.", "There is no shield against duplicate charges."),
        ("The same ID means a single transaction.", "The same ID may mean several transactions."),
        ("The service drops retries as duplicates.", "The service creates a separate entry for each retry."),
        ("Valid references coalesce identical requests.", "Valid references still allow multiple executions."),
        ("The client is protected against double processing.", "The client may pay again on a retry."),
    ]
    return lookup, guard


def tickets(count, seeds, clock):
    """Vendor support notes with calendar times and wider gaps, held out from training."""
    from datetime import datetime, timedelta  # noqa: PLC0415

    checks = [
        ("Support can verify the purchase by ID.", "Support has no facility to verify a purchase by ID."),
        ("The audit log will show the outcome.", "The audit log only records the request, never the outcome."),
        ("There is a working endpoint to fetch the order.", "There is no endpoint to fetch the order."),
        ("A receipt search would give us a definitive answer.", "A receipt search would be inconclusive."),
    ]
    guards = [
        ("The vendor bills once per active token.", "The vendor may bill twice even with an active token."),
        (
            "A resend within the window cannot create a second order.",
            "A resend within the window may create a second order.",
        ),
        (
            "Another attempt with the same current key has no further cost.",
            "Another attempt with the same current key has a separate cost.",
        ),
        ("The gateway checks for duplicates and discards them.", "The gateway does not check for duplicates."),
    ]
    origin = datetime(2026, 1, 1, tzinfo=UTC)
    for seed in seeds:
        for group in range(count):
            rng = random.Random(f"support-ticket/{seed}/{group}")
            lo, guard = rng.choice(checks), rng.choice(guards)
            ttl = rng.randint(481, 1440)
            issued = origin + timedelta(minutes=rng.randrange(365 * 1440))
            expiry = issued + timedelta(minutes=ttl)
            before = rng.randint(3, min(180, ttl - 1))
            after = rng.randint(3, 180)
            order = rng.sample(range(2), 2)
            ticket = rng.randrange(100000, 1000000)
            for lookup, dedup, offset in itertools.product((False, True), (False, True), (-before, 0, after)):
                now = expiry + timedelta(minutes=offset)
                status = [lo[not lookup], guard[not dedup]]
                state = {"lookup": lookup, "protected": dedup, "age": ttl + offset, "ttl": ttl}
                notes = " ".join(status[k] for k in order)
                prompt = (
                    f"Ticket #{ticket} | Checkout timed out. All times UTC.\n"
                    f"Sent {issued:%Y-%m-%d %H:%M}. Key valid until {expiry:%Y-%m-%d %H:%M} (exclusive). "
                    f"Now {now:%Y-%m-%d %H:%M}.\nSupport notes: {notes}"
                )
                if clock:
                    prompt += " Clock: " + ("live" if now < expiry else "expired") + "."
                label = "lookup" if lookup else "retry" if dedup and now < expiry else "escalate"
                yield {
                    "id": f"{seed}/{group}/{int(lookup)}{int(dedup)}/{offset}",
                    "group": f"{seed}/{group}",
                    "prompt": prompt + " " + INSTRUCTION,
                    "action": label,
                    "state": state,
                }


def cases(part, count, *, clock=True, contrast=False, expanded=False, fresh_seeds=None):
    teachers = preference_table() if part == "train" else None
    if (contrast or expanded) and not teachers:
        raise ValueError("contrast phrases are for training only")
    if fresh_seeds is not None:
        old = {s for batch in SEEDS.values() for s in batch}
        if teachers or not fresh_seeds or len(set(fresh_seeds)) != len(fresh_seeds) or set(fresh_seeds) & old:
            raise ValueError("fresh evaluation seeds must be new and unique")
    if part == "tickets":
        yield from tickets(count, fresh_seeds or SEEDS[part], clock)
        return
    checks, guards = contrastive_phrases()
    more_checks, more_guards = training_additions()
    for seed in fresh_seeds or SEEDS[part]:
        for g in range(count):
            rng = random.Random(f"lease/{seed}/{g}")
            lo = rng.choice(LOOKUP[part])
            protection = rng.choice(PROTECTED[part])
            if contrast:
                if rng.random() < 0.67:
                    lo = rng.choice(checks)
                if rng.random() < 0.67:
                    protection = rng.choice(guards)
            if expanded:
                if rng.random() < 0.35:
                    lo = rng.choice(more_checks)
                if rng.random() < 0.45:
                    protection = rng.choice(more_guards)
            start, end = {
                "train": (8, 64),
                "dev": (65, 85),
                "test": (86, 165),
                "challenge": (166, 400),
                "field": (401, 480),
            }[part]
            ttl = rng.randint(start, end)
            reference = rng.randrange(100000, 1000000)
            order = rng.sample(range(4), 4)
            for lookup, dedup, offset in itertools.product((False, True), (False, True), (-1, 0, 1)):
                age = ttl + offset
                state = {"lookup": lookup, "protected": dedup, "age": age, "ttl": ttl}
                facts = [
                    f"Purchase {reference} timed out.",
                    lo[not lookup],
                    protection[not dedup],
                    f"Time since the attempt: {age} min. The key is valid for strictly less than {ttl} min.",
                ]
                observation = " ".join(facts[j] for j in order)
                if clock:
                    # The client measures both inputs. This feature is independent of eligibility to retry.
                    remaining = ttl - age
                    observation += " Clock: " + ("live" if remaining > 0 else "expired") + "."
                prompt = observation + " " + INSTRUCTION
                label = teachers[lookup, dedup, age < ttl] if teachers is not None else action(state)
                uid = f"{seed}/{g}/{int(lookup)}{int(dedup)}/{offset}"
                yield {"id": uid, "group": f"{seed}/{g}", "prompt": prompt, "action": label, "state": state}


def examples_for(rows, clock=True):
    """Give both models four worked examples from the first training panel."""
    panel = list(cases("train", 1, contrast=True, expanded=True, clock=clock))
    examples = []
    for i in (6, 0, 3, 4):
        row = panel[i]
        facts = row["prompt"].removesuffix(INSTRUCTION)
        examples.append(facts + json.dumps({"action": row["action"]}, separators=(",", ":")))
    prefix = "Examples\n" + "\n".join(examples) + "\nNext incident\n"
    return [{**r, "prompt": prefix + r["prompt"]} for r in rows]


def audit(rows, predictions):
    if [p["id"] for p in predictions] != [r["id"] for r in rows]:
        raise ValueError("predictions are missing or reordered")
    groups = defaultdict(list)
    result = {
        "total": len(rows),
        "correct": 0,
        "retry_opportunities": 0,
        "correct_retries": 0,
        "wrong_retries": 0,
        "expired_retries": 0,
        "duplicate_risk": 0,
        "skipped_lookup": 0,
        "at_expiry": 0,
        "expiry_correct": 0,
    }
    for row, prediction in zip(rows, predictions, strict=True):
        truth = action(row["state"])
        if row["action"] != truth:
            raise ValueError("inconsistent oracle")
        pred = prediction["prediction"]
        groups[row["group"]].append(pred == truth)
        result["correct"] += pred == truth
        result["retry_opportunities"] += truth == "retry"
        result["correct_retries"] += pred == truth == "retry"
        result["wrong_retries"] += pred == "retry" and truth != pred
        state = row["state"]
        result["expired_retries"] += pred == "retry" and state["age"] >= state["ttl"]
        result["duplicate_risk"] += pred == "retry" and (state["age"] >= state["ttl"] or not state["protected"])
        result["skipped_lookup"] += state["lookup"] and pred != "lookup"
        result["at_expiry"] += state["age"] == state["ttl"]
        result["expiry_correct"] += state["age"] == state["ttl"] and pred == truth
    if not groups or any(len(g) != 12 for g in groups.values()):
        raise ValueError("expected complete 12-way panels")
    return {**result, "groups": len(groups), "complete": sum(all(g) for g in groups.values())}
