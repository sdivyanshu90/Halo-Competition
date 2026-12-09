"""Two-time evidence selection. A correction supersedes the price for its interval."""

from .cases import Case


def resolve(records, valid_at, known_at):
    visible = [
        r
        for r in records
        if r["recorded"] <= known_at and r["start"] <= valid_at < r["end"]
    ]
    if not visible:
        return {"status": "unknown"}
    latest = max(visible, key=lambda r: r["recorded"])
    return {"price": latest["price"], "evidence": latest["id"]}


def cases(world):
    import random

    rng = random.Random(world)
    a, b = rng.sample(range(100, 999), 2)
    recorded = rng.randrange(7, 28)
    ids = rng.sample(range(1000, 9999), 2)
    records = [
        {"id": f"N{ids[0]}", "start": 4, "end": 30, "recorded": 2, "price": a},
        {"id": f"N{ids[1]}", "start": 4, "end": 30, "recorded": recorded, "price": b},
    ]
    rng.shuffle(records)
    docs = " ".join(
        f"Notice {r['id']} (recorded day {r['recorded']}): "
        f"the price effective from day 4 through day 29 inclusive is {r['price']}."
        for r in records
    )
    for cutoff in (recorded - 1, recorded):
        prompt = (
            f"{docs} A later recorded notice supersedes an earlier notice for the same interval. "
            f"What price applied on day 5, as known by the end of day {cutoff}? "
            'Return {"price":INT,"evidence":"notice ID"}.'
        )
        yield Case(f"rewind/{world}", prompt, [resolve(records, 5, cutoff)])
