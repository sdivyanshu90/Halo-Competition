"""Matched four-case invoice tests for CounterProof."""

import hashlib
import random

# Each pair states complementary permitted ranges. Column one is an upper bound,
# column two a lower bound. The flag says whether the upper range includes k.
CLAUSES = {
    "train": {
        True: [
            ("The decrease must be at most {k}.", "The decrease must exceed {k}."),
            ("Allow a drop no higher than {k}.", "Require a drop higher than {k}."),
            ("A fall of {k} or less is required.", "A fall above {k} is required."),
            ("The maximum permitted decrease is {k}, inclusive.", "The minimum permitted decrease is {k}, exclusive."),
            ("The drop may not exceed {k}.", "The drop must be greater than {k}."),
            ("The price drop must be less than or equal to {k}.", "The price drop must be strictly greater than {k}."),
            ("Cuts require an inclusive ceiling of {k}.", "Cuts require an exclusive floor of {k}."),
            ("A reduction of at most {k} is required.", "A reduction of more than {k} is required."),
            ("Drops must be {k} or smaller.", "Drops must be larger than {k}."),
            ("The decrease cannot be more than {k}.", "The decrease has to exceed {k}."),
            ("The total must fall by at most {k}.", "The total must fall by more than {k}."),
            (
                "Only decreases up to and including {k} are acceptable.",
                "Only decreases strictly above {k} are acceptable.",
            ),
        ],
        False: [
            ("The decrease must be less than {k}.", "The decrease must be at least {k}."),
            ("Require a drop lower than {k}.", "Allow a drop no lower than {k}."),
            ("A fall below {k} is required.", "A fall of {k} or more is required."),
            ("The maximum permitted decrease is {k}, exclusive.", "The minimum permitted decrease is {k}, inclusive."),
            ("The drop must stay under {k}.", "The drop must reach or exceed {k}."),
            ("The price drop must be strictly less than {k}.", "The price drop must be greater than or equal to {k}."),
            ("Cuts require an exclusive ceiling of {k}.", "Cuts require an inclusive floor of {k}."),
            ("A reduction of less than {k} is required.", "A reduction of at least {k} is required."),
            ("Drops must be smaller than {k}.", "Drops must be {k} or larger."),
            ("The decrease has to be under {k}.", "The decrease cannot be less than {k}."),
            ("The total must fall by less than {k}.", "The total must fall by at least {k}."),
            ("Only decreases strictly below {k} are acceptable.", "Only decreases of {k} and above are acceptable."),
        ],
    },
    "dev": {
        True: [
            ("The drop must be less than or equal to {k}.", "The drop must be strictly greater than {k}."),
            ("The price must fall by at most {k}.", "The price must fall by more than {k}."),
        ],
        False: [
            ("The drop must be strictly less than {k}.", "The drop must be greater than or equal to {k}."),
            ("The price must fall by less than {k}.", "The price must fall by at least {k}."),
        ],
    },
    "challenge": {
        True: [
            (
                "Reject the invoice only if the drop exceeds {k}. Otherwise accept it.",
                "Reject the invoice if the drop is {k} or less. Otherwise accept it.",
            ),
            (
                "A drop of {k} is acceptable, as is any smaller drop. Larger drops fail.",
                "A drop of {k} fails, as does any smaller drop. Larger drops pass.",
            ),
        ],
        False: [
            (
                "Reject a price reduction of {k} or more. Accept anything smaller.",
                "Reject any reduction short of {k}. Accept the rest.",
            ),
            (
                "An invoice passes below {k} and fails at or above that decrease.",
                "An invoice fails below {k} and passes at or above that decrease.",
            ),
        ],
    },
    "test": {
        True: [
            ("The reduction cannot be more than {k}.", "The reduction has to exceed {k}."),
            (
                "The price decrease has an inclusive ceiling of {k}.",
                "The price decrease has an exclusive floor of {k}.",
            ),
            ("The price cut must be {k} or smaller.", "The price cut must be larger than {k}."),
        ],
        False: [
            ("The reduction has to be under {k}.", "The reduction cannot be less than {k}."),
            (
                "The price decrease has an exclusive ceiling of {k}.",
                "The price decrease has an inclusive floor of {k}.",
            ),
            ("The price cut must be smaller than {k}.", "The price cut must be {k} or larger."),
        ],
    },
}
SEEDS = {"train": [73], "dev": [6701, 6703, 6709], "test": [40111, 50311, 60521], "challenge": [71023, 82037, 93047]}
CUTS = {"train": (10, 49), "dev": (50, 59), "test": (60, 89), "challenge": (90, 119)}


def split(part, seed, worlds):
    return generate(seed, worlds, CLAUSES[part], CUTS[part])


def generate(seed, worlds, phrases, cuts, boundary_period=None):
    """Cross two executed traces with two rules. Both margins are balanced."""
    rows = []
    for group in range(worlds):
        rng = random.Random(f"invoice-v2/{seed}/{group}")
        inclusive = bool(group % 2)
        wording = phrases[inclusive]
        rules = wording[(group // 2) % len(wording)]
        rate = rng.randint(8, 39)
        cut = rng.randint(*cuts)
        limit = rng.randint(7, 45)
        # Two groups out of three include equality. The third straddles
        # the limit without touching it, so equality detection cannot suffice.
        low, high = limit - rng.randint(1, 6), limit + rng.randint(1, 6)
        if (group // (2 * (boundary_period or len(wording)))) % 3 != 2:
            if inclusive:
                low = limit
            else:
                high = limit
        for drop in [low, high]:
            discount = rate + drop
            old = (cut - 1) * rate
            new = cut * rate - discount
            assert old > new >= 0 and old - new == drop
            trace = (
                f"Unit price {rate}. A discount of {discount} starts at {cut} units. "
                f"The verified invoice total fell from {old} at {cut - 1} units to {new} at {cut} units. "
                f"Observed decrease: {old - new}."
            )
            for side, template in enumerate(rules):
                clause = template.format(k=limit)
                upper_ok = old - new <= limit if inclusive else old - new < limit
                allowed = upper_ok if side == 0 else not upper_ok
                token = hashlib.sha256(f"{seed}/{group}/{drop}/{side}".encode()).hexdigest()[:12]
                # The model interprets the rule. The invoice verifier applies
                # the predicted operator to the two public integer values.
                operator = ("A" if inclusive else "B") if side == 0 else ("D" if inclusive else "C")
                prompt = (
                    f"Case {token}. {trace}\n"
                    "Parse the invoice clause into one operator. "
                    "A means <=, B means <, C means >=, D means >. "
                    "Classify the permitted decrease.\n"
                    f"Clause: {clause}\nOperator:"
                )
                rows.append(
                    {
                        "id": token,
                        "seed": seed,
                        "group": group,
                        "prompt": prompt,
                        "answer": operator,
                        "decision": "N" if allowed else "Y",
                        "images": [],
                        "trace": trace,
                        "clause": clause,
                        "limit": limit,
                        "drop": drop,
                        "upper": side == 0,
                        "inclusive": inclusive if side == 0 else not inclusive,
                    }
                )
    return rows


def decision(row, prediction):
    """Apply the predicted comparison to the verified invoice decrease."""
    amount, k = row["drop"], row["limit"]
    permits = {"A": amount <= k, "B": amount < k, "C": amount >= k, "D": amount > k}
    return "N" if permits[prediction] else "Y"
