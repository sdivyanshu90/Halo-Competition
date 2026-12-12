"""Emit the value of each changed field, or a no-write token, for a branched inventory calculation."""

import hashlib
import random
from collections import Counter, defaultdict

SEEDS = {"dev": [7433, 7547, 7687], "test": [8093, 8263, 8453], "challenge": [9113, 9241, 9319]}
STRICT_SEEDS = [12821, 13291, 14431, 17291, 18701, 19661]
NAMES = {
    "train": "units orders loads pairs sacks trays books bags racks cards crates lots cases balls jars parcels",
    "dev": "bundles cartons tins drums packs ropes tools logs",
    "test": "apples vouchers lamps pears gowns boots vials mugs ropesets cushions",
    "challenge": "tickets keys boxes bricks cans papers discs shelves",
}
DIGITS = "0123456789X"


def compute(q, cap, floor, reserve, fork):
    allocated = min(q, cap)
    pending = q - allocated
    free = cap - allocated
    billed = max(floor, pending if fork else allocated)
    return [q, allocated, pending, free, billed, min(reserve, free)]


def reference(q, cap, floor, reserve, fork):
    """Independent unit-by-unit simulation for the scoring oracle."""
    used = left = 0
    for _ in range(q):
        if used == cap:
            left += 1
        else:
            used += 1
    remaining = sum(1 for _ in range(used, cap))
    amount = left if fork else used
    charged = floor if floor > amount else amount
    earmarked = sum(i < reserve for i in range(remaining))
    return [q, used, left, remaining, charged, earmarked]


def split(part, seed, worlds, *, mixed=False, start=0):
    if mixed and part != "train":
        raise ValueError("mixed order is a training intervention")
    rows = []
    for group in range(start, start + worlds):
        rng = random.Random(f"inventory/{part}/{seed}/{group}")
        words = rng.sample(NAMES[part].split(), 6)
        a, b, c, d, e, f = words
        low = rng.randint(2, 6)
        high = rng.randint(low + 1, 9)
        old, new = (low, high) if group % 2 == 0 else (high, low)
        floor = rng.randint(1, 6)
        reserve = rng.randint(1, 5)
        fork = (group // 2) % 2 == 1
        ceiling = rng.randint(1, low)
        active = rng.randint(low + 1, 9)
        for kind, current, cap in (
            ("control", old, rng.choice((ceiling, active))),
            ("capped", new, ceiling),
            ("moving", new, active),
        ):
            before = compute(old, cap, floor, reserve, fork)
            after = reference(current, cap, floor, reserve, fork)
            expressions = [
                f"{b}=min({a},{cap})",
                f"{c}={a}-{b}",
                f"{d}={cap}-{b}",
                f"{e}=max({floor},{c if fork else b})",
                f"{f}=min({reserve},{d})",
            ]
            orders = ((0, 1, 2, 3, 4), (4, 2, 0, 3, 1), (3, 1, 4, 0, 2))
            if mixed:
                order = orders[rng.choice((0, 0, 1, 2))]
                expressions = [expressions[i] for i in order]
            if part == "challenge":
                order = tuple(rng.sample(range(5), 5))
                while order in orders:
                    order = tuple(rng.sample(range(5), 5))
                expressions = [expressions[i] for i in order]
            context = (
                f"Allocation sheet: {', '.join(expressions)}. "
                f"Stored {dict(zip(words, before, strict=True))}. Set {a} to {current}. "
            )
            for j, field in enumerate(words):
                text = (
                    context + "Recompute. A patch writes only changed cells. Use X if this cell stays put, "
                    f"else its new digit. Write for {field}:"
                )
                uid = hashlib.sha256(text.encode()).hexdigest()[:12]
                rows.append(
                    {
                        "id": uid,
                        "group": group,
                        "seed": seed,
                        "prompt": f"Case {uid}. {text}",
                        "images": [],
                        "answer": str(after[j]) if after[j] != before[j] else "X",
                        "field": field,
                        "index": j,
                        "before": before[j],
                        "after": after[j],
                        "kind": kind,
                        "operands": [old, current, cap, floor, reserve, fork],
                    }
                )
    return rows


def states(rows):
    """Numeric problem instances before and after editing, independent of order and field names."""
    return {
        (q, cap, floor, reserve, fork)
        for row in rows
        for old, new, cap, floor, reserve, fork in [row["operands"]]
        for q in (old, new)
    }


def prior_states(train):
    blocked = states(train)
    for part, seeds in SEEDS.items():
        for seed in seeds:
            blocked.update(states(split(part, seed, 8 if part == "dev" else 16)))
    return blocked


def disjoint(train, worlds, seeds=None):
    """Draw complete triplets, rejecting prior arithmetic states before either model runs."""
    seeds = STRICT_SEEDS if seeds is None else seeds
    if not seeds or len(seeds) % 2 or len(set(seeds)) != len(seeds):
        raise ValueError("supply equal numbers of new seeds for ordered and shuffled formulas")
    if worlds % 4 or worlds < 4:
        raise ValueError("use complete four-group blocks for both edit directions and both dependencies")
    used = prior_states(train)
    accepted = []
    for i, seed in enumerate(seeds):
        part = "test" if i < len(seeds) // 2 else "challenge"
        for index in range(worlds):
            for start in range(index, index + worlds * 2000, worlds):
                group = split(part, seed, 1, start=start)
                numeric = states(group)
                if numeric & used:
                    continue
                used.update(numeric)
                accepted.extend(group)
                break
            else:
                raise ValueError("the requested number of non-overlapping arithmetic states is too high")
    return accepted


def apply(rows, predicted):
    by_id = {r["id"]: r["predicted"] for r in predicted}
    if set(by_id) != {r["id"] for r in rows} or len(by_id) != len(predicted) or len(by_id) != len(rows):
        raise ValueError("expected one output per field")
    groups = defaultdict(list)
    for row in rows:
        groups[row["seed"], row["group"], row["kind"]].append(row)
    counts = Counter()
    strict = defaultdict(list)
    patches = []
    for (seed, group, kind), cells in groups.items():
        if {c["index"] for c in cells} != set(range(6)):
            raise ValueError("incomplete sheet")
        before = {c["field"]: c["before"] for c in cells}
        after = {c["field"]: c["after"] for c in cells}
        expected = {k: v for k, v in after.items() if before[k] != v}
        written = {}
        for c in cells:
            response = by_id[c["id"]]
            if response != "X":
                if len(response) != 1 or response not in DIGITS:
                    raise ValueError("bad patch token")
                written[c["field"]] = int(response)
        counts.update(
            sheets=1,
            exact=written == expected,
            correct_state={**before, **written} == after,
            wrong_writes=sum(after[k] != v for k, v in written.items()),
            needless_writes=sum(before[k] == v == after[k] for k, v in written.items()),
            omissions=len(expected.keys() - written.keys()),
            writes=len(written),
            needed=len(expected),
        )
        counts[kind + "_exact"] += written == expected
        strict[seed, group].append(written == expected)
        patches.append({"seed": seed, "group": group, "kind": kind, "patch": written, "expected": expected})
    counts["groups"] = len(strict)
    counts["all_three"] = sum(len(results) == 3 and all(results) for results in strict.values())
    return {"counts": dict(counts), "patches": patches}
