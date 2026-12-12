"""Create paired time-travel queries and the individual notices used for SFT."""

import json
import random
from datetime import date

SPLITS = {"dev": (11000, 48), "test": (13000, 64), "test_2": (17000, 64), "test_3": (19000, 64)}
PROFILES = (
    "new_cutoff",
    "first_available",
    "opens",
    "expires",
    "same_winner",
    "one_day",
    "still_empty",
    "replacement",
)


def stamp(day):
    return date.fromordinal(day).isoformat()


def question(doc, target, known):
    """Keep dates and signed distances. Never expose a verdict or document label."""

    def offset(delta):
        return f"{delta:+d}" if delta else "0"

    return (
        f"Does the notice cover {stamp(target)} and was it published by {stamp(known)}? "
        "All endpoints count. Offsets are in days, with a negative sign for earlier dates. "
        f"Start {stamp(doc['start'])} (start minus target {offset(doc['start'] - target)}). "
        f"End {stamp(doc['end'])} (end minus target {offset(doc['end'] - target)}). "
        f"Published {stamp(doc['recorded'])} (publication minus cutoff {offset(doc['recorded'] - known)}). "
        "Answer Y only when all three conditions hold, otherwise N."
    )


def eligible(doc, target, known):
    return doc["start"] <= target <= doc["end"] and doc["recorded"] <= known


def examples(count=768):
    """Balance eligible, too early, expired and unavailable cases in different years."""
    rng = random.Random(23)
    data = []
    for i in range(count):
        target = date(2010, 1, 1).toordinal() + rng.randrange(3200)
        known = target + rng.randint(-40, 40)
        a, b, c = [rng.choice([0, 0, rng.randint(1, 9), rng.randint(1, 9), rng.randint(1, 9)]) for _ in range(3)]
        start, end, recorded = target - a, target + b, known - c
        # Include single failures so each comparison sometimes decides the answer.
        kind = i % 8
        if kind == 4:
            start = target + rng.randint(1, 5)
            end = start + rng.randint(0, 4)
        elif kind == 5:
            end = target - rng.randint(1, 5)
            start = end - rng.randint(0, 4)
        elif kind == 6:
            recorded = known + rng.randint(1, 9)
        elif kind == 7:
            start, end = sorted(target + rng.randint(-9, 9) for _ in range(2))
            recorded = known + rng.randint(1, 9)
        doc = {"start": start, "end": end, "recorded": recorded}
        answer = "Y" if eligible(doc, target, known) else "N"
        data.append(
            {
                "messages": [
                    {"role": "user", "content": question(doc, target, known)},
                    {"role": "assistant", "content": answer},
                ]
            }
        )
    rng.shuffle(data)
    return data


def training(out):
    out.write_text("".join(json.dumps(r) + "\n" for r in examples()))


def pair(seed, i, split):
    """Move one date, holding the entire set of source documents fixed."""
    rng = random.Random(seed)
    year = {"dev": 2020, "test": 2024, "test_2": 2029, "test_3": 2034}[split]
    day = date(year, 1, 1).toordinal() + rng.randrange(1300)
    cutoff = day + rng.randint(-60, 60)
    delta = rng.randint(1, 6)

    def wide():
        return rng.randint(18, 55)

    profile = PROFILES[i % len(PROFILES)]
    old = (day - wide(), day + wide(), cutoff - wide())
    expired = (day - wide(), day - 1, cutoff - 9)
    future = (day + 7, day + wide(), cutoff - 7)
    change = (day - wide(), day + wide(), cutoff)
    queries = [(day, cutoff - delta), (day, cutoff)]
    if profile in ("first_available", "still_empty"):
        old = (day - wide(), day - 2, cutoff - wide())
    if profile in ("same_winner", "still_empty"):
        change = (day + 1, day + wide(), cutoff)
    if profile in ("opens", "expires", "one_day", "replacement"):
        queries = [(day - delta, cutoff), (day, cutoff)]
        # Keep the distractor expired for both target dates.
        expired = (day - wide(), day - delta - 1, cutoff - 9)
        change = (day, day + wide(), cutoff - 1)
        if profile == "expires":
            change = (day - wide(), day - delta, cutoff)
        elif profile == "one_day":
            change = (day, day, cutoff - wide() - 60)
            old = (day - wide(), day + wide(), cutoff - 125)
        elif profile == "replacement":
            old = (day - wide(), day - 1, cutoff - wide())
    entries = [old, expired, future, change]
    rng.shuffle(entries)
    docs = [
        {"label": label, "start": a, "end": b, "recorded": t, "price": rng.randint(20, 990)}
        for label, (a, b, t) in zip("ABCD", entries, strict=True)
    ]
    assert len({d["recorded"] for d in docs}) == 4
    for target, known in queries:
        valid = [d for d in docs if eligible(d, target, known)]
        answer = max(valid, key=lambda d: d["recorded"])["label"] if valid else "N"
        yield {
            "group": seed,
            "profile": profile,
            "target": target,
            "known": known,
            "documents": docs,
            "answer": answer,
        }


def dataset(split):
    start, count = SPLITS[split]
    return [row for i in range(count) for row in pair(start + i, i, split)]


def export(out):
    out.mkdir(exist_ok=True, parents=True)
    training(out / "notices.jsonl")
    for name in SPLITS:
        (out / f"{name}.jsonl").write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in dataset(name)))
