"""Capped recomputations with paired edits and fixed distractor types."""

import hashlib
import random

SEEDS = {"train": [73], "dev": [1187, 2203, 3299], "test": [4217, 5231, 6277]}
FIELDS = {
    "train": ["boxes", "packs", "loads", "units", "trays", "lots", "bags", "racks", "piles", "stacks"],
    "dev": ["cases", "crates", "bins", "sacks", "pallets", "parcels", "bundles", "sheets"],
    "test": ["cans", "drums", "drinks", "bottles", "wraps", "rows", "carts", "totes"],
}
RANGES = {"train": (6, 35), "dev": (19, 55), "test": (36, 75)}


def state(x, limit, scale, fee, keys):
    first, mid, end = keys
    m = min(x * scale, limit)
    return {first: x, mid: m, end: m + fee}


def split(part, seed, worlds):
    rows = []
    for group in range(worlds):
        rng = random.Random(f"transfer/{seed}/{group}")
        keys = rng.sample(FIELDS[part], 3)
        first, mid, end = keys
        source = rng.randint(*RANGES[part])
        scale = rng.randint(2, 9)
        fee = rng.randint(2, 14)
        edit = source + rng.randint(1, 4) * (-1 if group % 2 else 1)
        lower = min(source, edit) * scale
        upper = max(source, edit) * scale
        saturated = lower - rng.randint(0, 5)
        live = rng.randint(lower + 1, upper + 5)
        for kind, new, cap in (
            ("control", source, rng.choice([saturated, live])),
            ("saturated", edit, saturated),
            ("propagated", edit, live),
        ):
            before = state(source, cap, scale, fee, keys)
            after = state(new, cap, scale, fee, keys)
            changes = {k: v for k, v in after.items() if before[k] != v}
            # Every question offers the same four forms of response. The last
            # option executes an incorrect update to the dependent quantity.
            offset = 1 if part == "dev" else rng.choice([-1, 1])
            foil = {first: new, mid: after[mid] + offset, end: after[end] + offset}
            options = [{}, {first: new}, after, foil]
            rng.shuffle(options)
            token = hashlib.sha256(f"transfer/{seed}/{group}/{kind}".encode()).hexdigest()[:12]
            choices = " ".join(f"{c}={opt}." for c, opt in zip("ABCD", options, strict=True))
            prompt = (
                f"Case {token}. Repair the stored state after an edit. {mid}=min({first}*{scale},{cap}); {end}={mid}+{fee}. "
                f"Old state {before}. New {first}={new}. Choose exactly the changed fields "
                f"and their new values, including the edited source if changed. {choices} Answer A, B, C, or D."
            )
            rows.append(
                {
                    "id": token,
                    "seed": seed,
                    "group": group,
                    "kind": kind,
                    "prompt": prompt,
                    "answer": "ABCD"[options.index(changes)],
                    "images": [],
                    "before": before,
                    "after": after,
                    "options": options,
                    "direction": "down" if group % 2 else "up",
                }
            )
    return rows
