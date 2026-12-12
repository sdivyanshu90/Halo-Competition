"""Dated price amendments with information arriving after the effective date."""

import hashlib
import itertools
import random
from datetime import date, timedelta

SEEDS = {"train": [73], "dev": [431, 557, 691], "test": [17333, 27947, 33493], "challenge": [44087, 55411, 66089]}
SWAP_SEEDS = [71837, 76993, 82549]
YEARS = {"train": 2001, "dev": 2013, "test": 2019, "challenge": 2026}
SOURCES = {
    "train": ("Garnet", "Wren", "Vine", "Mica", "Bay"),
    "dev": ("Tin", "Jade"),
    "test": ("Finch", "Harbour", "Mallow"),
    "challenge": ("Kelp", "Swallow"),
}
FIELDS = "ABCD"
WORDS = {
    "train": (
        ("Published on {}", "The bulletin became public on {}", "The release date was {}", "{} was its issue date"),
        ("The new rate starts on {}", "Effective from {}", "First eligible day: {}", "Coverage begins on {}"),
        (
            "The last covered date is {}",
            "Use this price through {}",
            "Offer expires at the end of {}",
            "Final day: {}",
        ),
        ("Reviewed internally on {}", "Drafted on {}", "The clerk signed off on {}", "Prepared on {}"),
    ),
    "dev": (
        ("The office published this on {}", "Release to the public: {}"),
        ("The price first applies on {}", "Effective starting {}"),
        ("The price lasts through {}", "Coverage ends after {}"),
        ("The committee reviewed it on {}", "Internal approval came on {}"),
    ),
    "test": (
        ("Customers could first read this on {}", "We made the rate public on {}", "Issued to customers on {}"),
        ("The first day at this rate is {}", "The rate takes effect on {}", "Apply from {} inclusive"),
        (
            "{} is the last day we honour this figure",
            "Valid through {} inclusive",
            "The final eligible day falls on {}",
        ),
        ("Internal clearance was granted on {}", "The draft reached our desk on {}", "The committee signed on {}"),
    ),
    "challenge": (
        ("This was disclosed externally on {}", "Readers gained access on {}"),
        ("{} opens the applicability window", "Billable service commences on {}"),
        ("Service later than {} is excluded", "Eligibility ceases immediately after {}"),
        ("Board vote dated {}", "Management consent dated {}"),
    ),
}


def decorate(part, seed, group, number, rng, stamps):
    source = rng.choice(SOURCES[part])

    # Internal milestones are optional and can repeat. A draft has no publication event.
    events = list(zip(FIELDS, stamps, strict=True))
    if rng.getrandbits(1):
        events.append(("D", stamps[3] - timedelta(days=rng.randint(1, 5))))
    elif stamps[0] is not None and rng.getrandbits(1):
        events.pop()
    elements = []
    for role, t in events:
        if t is not None:
            text = rng.choice(WORDS[part][FIELDS.index(role)]).format(t.isoformat())
            elements.append((role, text, t.isoformat()))
    rng.shuffle(elements)
    return notice(source, seed, group, number, elements, stamps)


def notice(source, seed, group, number, elements, stamps):
    text = f"{source} rate notice. " + ". ".join(line for _, line, _ in elements) + "."
    cases = []
    for index, (role, _, value) in enumerate(elements):
        sentences = [line for _, line, _ in elements]
        sentences[index] = sentences[index].replace(value, f"[{value}]")
        body = (
            f"{source} rate notice. " + ". ".join(sentences) + ". "
            "Which event does the bracketed date represent? A publication, B first applicable day, "
            "C last applicable day, D internal preparation. Answer A, B, C or D."
        )
        uid = hashlib.sha256(body.encode()).hexdigest()[:12]
        cases.append(
            {
                "id": uid,
                "prompt": f"Case {uid}. {body}",
                "answer": role,
                "seed": seed,
                "group": group,
                "number": number,
                "date": value,
                "images": [],
            }
        )
    return {"text": text, "spans": cases, "events": [s.isoformat() if s else None for s in stamps[:3]]}


def swaps(seed, worlds):
    """Preserve the exact dates and their order while exchanging the event descriptions."""
    for pair in range(worlds):
        rng = random.Random(f"swap/{seed}/{pair}")
        day = date(2033, 2, 1) + timedelta(days=rng.randint(0, 1400))
        first = day - timedelta(days=rng.randint(8, 24))
        last = day + timedelta(days=rng.randint(9, 25))
        early = day - timedelta(days=rng.randint(2, 7))
        late = day + timedelta(days=rng.randint(2, 8))
        source = rng.choice(("Slate", "Stone", "Bark"))
        phrases = {
            "A": rng.choice(
                ("Released publicly on {}", "The public release took place on {}", "Issued publicly on {}")
            ),
            "B": rng.choice(("Pricing starts on {}", "Effective date: {}")),
            "C": rng.choice(("The price runs through {}", "Final date of coverage: {}")),
            "D": rng.choice(
                ("An internal check occurred on {}", "Internal audit on {}", "The office review was on {}")
            ),
        }
        order = rng.sample([first, last, early, late], 4)
        reverse = bool(rng.getrandbits(1))
        for side in range(2):
            group = 2 * pair + side
            published, audit = (late, early) if reverse ^ bool(side) else (early, late)
            stamps = [published, first, last, audit]
            roles = dict(zip(stamps, FIELDS, strict=True))
            text = [(roles[d], phrases[roles[d]].format(d.isoformat()), d.isoformat()) for d in order]
            doc = notice(source, seed, group, 0, text, stamps)
            queries = []
            for service, cutoff in (
                (day, early),
                (first, day),
                (last, late - timedelta(days=1)),
                (day, late),
                (last + timedelta(days=1), late),
                (day, early - timedelta(days=1)),
            ):
                visible = cutoff >= published and first <= service <= last
                queries.append(
                    {"service": service.isoformat(), "known": cutoff.isoformat(), "winner": 0 if visible else None}
                )
            yield {"seed": seed, "group": group, "notices": [doc], "queries": queries}


def histories(part, seed, worlds):
    """Independent old and corrected rates. The earlier release can cover a longer interval."""
    for group in range(worlds):
        rng = random.Random(f"release/{seed}/{group}")
        day = date(YEARS[part], 1, 1) + timedelta(days=rng.randint(60, 1530))
        early = day - timedelta(days=rng.randint(20, 45))
        late = day + timedelta(days=rng.randint(2, 8))
        until = day + timedelta(days=rng.randint(12, 20))
        old = [early, day - timedelta(days=14), until + timedelta(days=10), early - timedelta(days=4)]
        new = [late, day, until, day - timedelta(days=rng.randint(1, 3))]
        if group % 2:
            # A forward announcement instead of a correction. Internal dates precede publication.
            new[0], new[3] = day - timedelta(days=5), day - timedelta(days=11)
        if group % 4 in (2, 3):
            old[2] = day - timedelta(days=1)
        documents = [old, new]
        if group % 3:
            # An unreleased draft can cover the very same service dates.
            documents.append([None, day - timedelta(days=1), until + timedelta(days=3), new[0] + timedelta(days=1)])
        rng.shuffle(documents)
        notices = [decorate(part, seed, group, idx, rng, times) for idx, times in enumerate(documents)]
        queries = []
        for service, cutoff in [
            (day, new[0] - timedelta(days=1)),
            (day, new[0]),
            (until, late),
            (until + timedelta(days=1), late),
            (day - timedelta(days=1), late),
            (day, early - timedelta(days=1)),
        ]:
            eligible = [
                (times[0], i)
                for i, times in enumerate(documents)
                if times[0] is not None and times[0] <= cutoff and times[1] <= service <= times[2]
            ]
            winner = max(eligible)[1] if eligible else None
            queries.append({"service": service.isoformat(), "known": cutoff.isoformat(), "winner": winner})
        yield {"seed": seed, "group": group, "notices": notices, "queries": queries}


def split(part, seed, worlds):
    return [case for story in histories(part, seed, worlds) for note in story["notices"] for case in note["spans"]]


def assign(notice, scores):
    """Assign first and last days. Leave publication absent when internal scores explain it better."""
    spans = notice["spans"]

    # Use the all-internal score as a constant reference for every assignment.
    def benefit(i, role):
        logits = scores[spans[i]["id"]]
        return logits[role] - logits[3]

    options = []
    for first, last in itertools.permutations(range(len(spans)), 2):
        endpoints = benefit(first, 1) + benefit(last, 2)
        options.append((endpoints, None, first, last))
        for issued in range(len(spans)):
            if issued not in (first, last):
                options.append((endpoints + benefit(issued, 0), issued, first, last))
    _, published, start, end = max(options, key=lambda option: option[0])
    return [spans[i]["date"] if i is not None else None for i in (published, start, end)]


def replay(story, scores):
    docs = [assign(note, scores) for note in story["notices"]]
    outcomes = []
    for q in story["queries"]:
        best = None
        for i, (published, start, end) in enumerate(docs):
            if published is None or published > q["known"] or q["service"] < start or q["service"] > end:
                continue
            if best is None or docs[best][0] < published:
                best = i
        outcomes.append(best)
    return outcomes
