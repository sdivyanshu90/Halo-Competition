"""Contract variants for executable change review. This module generates public cases and score keys."""

import hashlib
import json
import random
import re
from itertools import product

from .specification import Domain, Field, refactor, render

# Each row names a service, two quantities, two exceptions and four possible outcomes.
SERVICES = {
    "train": [
        "freight boxes crates fragile priority bulk parcel cushion express",
        "library books journals instructor overdue desk locker reserve block",
        "warranty price fees recalled member inspect accept recall upgrade",
        "parking hours minutes prepaid resident meter permit confirm exempt",
        "storage files images archive trial standard light freeze trialspace",
        "catering seats guests staff outdoor banquet cafe canteen picnic",
        "printing pages covers sample color press copy proof studio",
        "lodging nights extras group voucher suite room dorm redeem",
    ],
    "dev": [
        "rentals cars vans insured loyalty depot garage protect reward",
        "tickets adults children student festival gate lobby discount wristband",
    ],
    "shadow": [
        "copyshop cards envelopes recycled laminated box mail green seal",
        "leasing desks floors furnished temporary long short setup popin",
        "trade tiles rugs certified damaged outlet retail auction reclaim",
        "journal volumes papers invited internal press review publish archive",
    ],
    "test": [
        "laundry shirts coats delicate urgent drum basket handwash rush",
        "transit riders bikes weekend charter train shuttle pass coach",
        "repair jobs parts certified remote shop counter verify courier",
        "office chairs tables donated preorder warehouse pickup gift waitlist",
    ],
    "memo": [
        "festival booths tents artisan sponsor square hall market gallery",
        "recycling bottles cans glass deposit trailer bin separate refund",
        "venue tables benches accessible covered terrace lounge entrance canopy",
        "garden shrubs trees native wholesale truck cart nursery pallet",
    ],
    "field": [
        "museum posters prints signed loaned exhibition cabinet frame return_item",
        "tailor seams hems bridal linen fitting mend gown steam",
        "harvest apples plums organic export wagon box certify label",
        "courier streets blocks frozen express hub office cooler bike",
    ],
    "desk": [
        "translation words captions sworn embargoed agency community notary secure",
        "campus attendees speakers recording keynote auditorium seminar studio mainstage",
        "fulfillment hardbacks paperbacks gift pickup carton mailer wrap counter",
        "compute pages batches retry interactive queue inline recovery priority",
    ],
}
SEEDS = {
    "train": [73],
    "dev": [1531, 2039, 2473],
    "shadow": [3359, 3863, 4423],
    "test": [11071, 12109, 13553],
    "memo": [15277, 17209, 19333],
    "field": [22091, 23333, 25523],
    "desk": [40123, 42197, 44111],
}
CONFIRM = {
    "test": [30313, 31489, 32503],
    "memo": [33613, 34703, 35809],
    "field": [36913, 37991, 39107],
}
BOUNDS = {
    "train": (12, 75),
    "dev": (83, 110),
    "shadow": (408, 474),
    "test": (120, 180),
    "memo": (200, 280),
    "field": (300, 395),
    "desk": (493, 565),
}
CODES = "ABCD"
SENSE = {
    "train": [
        ("at least", "more than", "at most", "less than"),
        ("greater than or equal to", "greater than", "less than or equal to", "below"),
        ("no less than", "above", "no more than", "under"),
        ("equal to or higher than", "strictly over", "equal to or lower than", "strictly under"),
    ],
    "dev": [("at or above", "over", "at or below", "lower than")],
    "shadow": [
        ("equal to or greater than", "in excess of", "equal to or less than", "strictly below"),
        ("no lower than", "strictly higher than", "no higher than", "strictly lower than"),
    ],
    "test": [
        ("at or beyond", "strictly greater than", "at or beneath", "strictly less than"),
        ("above or equal to", "higher than", "below or equal to", "short of"),
    ],
    "memo": [
        ("not below", "strictly above", "not above", "strictly below"),
        ("at least", "higher than", "at most", "lower than"),
    ],
    "field": [("at or above", "past", "at or below", "short of")],
    "desk": [("at least", "over", "at most", "under")],
}
RANK = {
    "train": [
        "When both flags apply, {a} has priority over {b}.",
        "When both flags apply, {b} yields to {a}.",
        "With both flags, use {a} and ignore {b}.",
        "In a conflict apply {a} before {b}.",
        "{b} loses to {a} if both are present.",
        "If both are active the winning flag is {a}.",
    ],
    "dev": ["Resolve a tie in favor of {a} over {b}.", "Where both apply, {b} defers to {a}."],
    "shadow": [
        "If both occur, {a} beats {b}.",
        "If both occur, {b} is trumped by {a}.",
        "Between {b} and {a}, the latter prevails.",
        "Between {a} and {b}, the former prevails.",
    ],
    "test": [
        "The {a} flag outranks {b}.",
        "The {b} flag is subordinate to {a}.",
        "If both are set, {a} takes precedence.",
        "When both are set, discard {b} and follow {a}.",
    ],
    "memo": [
        "If both occur, {a} has the final say.",
        "The {b} exception gives way to {a}.",
        "On a tie, keep {a}, dropping {b}.",
        "On a tie, drop {b}, keeping {a}.",
    ],
    "field": ["When both exceptions occur, {a} wins.", "Override {b} whenever {a} is present."],
    "desk": ["If both apply, {a} takes priority over {b}.", "Give {a} preference over {b} on overlap."],
}
INSTRUCTION = (
    "Implement the revised dispatch policy for all three requests. Each outcome has a unique requirement letter. "
    "Return a JSON array of exactly three letters in request order, one correct requirement for each. "
    'Use A, B, C or D. Example format: ["B","A","D"]. No other text.'
)


def key(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def expression(names, op):
    x, y = names[:2]
    return (f"{x} + {y}", f"{x} - {y}", f"2 * {x} + {y}")[op]


def amount(item, names, op):
    x, y = (item[k] for k in names[:2])
    return (x + y, x - y, x + x + y)[op]


def reference(example, item, *, previous=False):
    """A priority list and integer comparison, independent of the implementation AST."""
    f = example["fields"]
    state = example["before" if previous else "after"]
    active = [i for i, name in enumerate(f[2:]) if item[name]]
    if active:
        if state["priority"] in active:
            return state["priority"] + 2
        return active[0] + 2
    distance = amount(item, f, example["op"]) - state["cut"]
    orientation = 1 if example["high"] else -1
    return 0 if orientation * distance >= int(not state["include"]) else 1


def implementation(names, op, high, outcomes, state, *, inverted=False, drop=None):
    metric = expression(names, op)
    comparator = (">" if high else "<") + ("=" if state["include"] else "")
    predicate = f"{metric} {comparator} {state['cut']}"
    if inverted:
        flipped = ("<" if high else ">") + ("=" if state["include"] else "")
        predicate = f"{state['cut']} {flipped} {metric}"
    body = f"{outcomes[0]!r} if {predicate} else {outcomes[1]!r}"
    for i in (1 - state["priority"], state["priority"]):
        if i != drop:
            body = f"{outcomes[i + 2]!r} if {names[i + 2]} else ({body})"
    return render(names, refactor(body) if inverted else body)


def requests(names, op, cut, rng, extra):
    """Use public inputs at the cutoff, at both active exceptions, and in a third stratum."""
    x, y, a, b = names
    center = cut // 2 if op == 2 else cut
    domain = Domain(
        (
            Field(x, tuple(range(center - 4, center + 5))),
            Field(y, (0, 1, 2)),
            Field(a, (False, True)),
            Field(b, (False, True)),
        )
    )
    eq = [r for r in domain if not r[a] and not r[b] and amount(r, names, op) == cut]
    both = [r for r in domain if r[a] and r[b]]
    if extra < 2:
        check = [r for r in domain if r[names[extra + 2]] and not r[names[3 - extra]]]
    else:
        check = [r for r in domain if not r[a] and not r[b] and amount(r, names, op) != cut]
    selected = [rng.choice(pool) for pool in (eq, both, check)]
    rng.shuffle(selected)
    return [f.public() for f in domain.fields], selected


def policy(service, names, op, high, outcomes, letters, state, word, tie, order, part):
    flags = names[2:]
    n = state["cut"]
    leader = state["priority"]
    phrase = word[2 * (not high) + (not state["include"])]
    labels = [f"{letters[i]} ({outcomes[i]})" for i in range(4)]
    rank = tie.format(a=flags[leader], b=flags[1 - leader])
    metric = expression(names, op)
    if part == "desk":
        main, fallback, first, second = labels
        if service == "translation":
            return (
                f"Translator handoff. Sworn requests need a notary, so route sworn to {first}. "
                f"Anything embargoed goes to {second}. {rank} "
                f"For remaining work, total = {metric}. Send {phrase} {n} to {main} and the rest to {fallback}."
            )
        if service == "campus":
            return (
                f"Space request for a guest lecture. Allow one seat per person, giving a total of {metric}. "
                f"Reserve {main} if that total is {phrase} {n}, else {fallback}. "
                f"Two bookings override capacity. A keynote goes to {second} and a recording needs {first}. {rank}"
            )
        if service == "fulfillment":
            return (
                f"Notes for packers. A pickup order always uses {second} unless the gift policy outranks it. "
                f"Gift wrapping sends a gift order to {first}. {rank} "
                f"Ordinary orders with {phrase} {n} books ship via {main}. Use {fallback} for other ordinary orders. "
                f"Count books as {metric}."
            )
        if service != "compute":
            raise ValueError("unrecognized incident")
        return (
            f"We changed the request router. In normal operation the work estimate is {metric}. "
            f"For an estimate of {phrase} {n} send the job to {main}, otherwise to {fallback}. "
            f"Before estimating work, dispatch interactive jobs to {second} and retry jobs to {first}. {rank}"
        )
    if part == "routing":
        body = [
            f"Send an ordinary case to {labels[0]} if the total is {phrase} {n}. If not, send it to {labels[1]}.",
            f"Choose {labels[2]} if {flags[0]} applies.",
            f"Choose {labels[3]} if {flags[1]} applies.",
        ]
        prelude = f"Revised {service} guidelines. Compute total as {metric}. Process flags first. "
    elif part == "notice":
        body = [
            f"For unflagged cases, totals {phrase} {n} get {labels[0]}, all others get {labels[1]}.",
            f"{flags[0]} requires {labels[2]}.",
            f"{flags[1]} requires {labels[3]}.",
        ]
        prelude = f"{service.title()} changes. Both flags take precedence over base service. Total is {metric}. "
    elif part == "shadow":
        body = [
            f"Standard service is {labels[0]} for a total {phrase} {n}, {labels[1]} otherwise.",
            f"Requests tagged {flags[0]} go to {labels[2]}.",
            f"Requests tagged {flags[1]} go to {labels[3]}.",
        ]
        prelude = f"Instructions for {service}. Total is {metric}. Tags take priority over standard service. "
    elif part == "memo":
        body = [
            f"Ordinary requests go to {labels[0]} for a total {phrase} {n}, and to {labels[1]} otherwise.",
            f"With {flags[0]} use {labels[2]}.",
            f"With {flags[1]} use {labels[3]}.",
        ]
        prelude = f"Update from the {service} desk. Total means {metric}. Flags outrank the ordinary rule. "
    elif part == "field":
        body = [
            f"With neither flag active, use {labels[0]} when total is {phrase} {n}. In all other ordinary cases use {labels[1]}.",
            f"{flags[0]} orders use {labels[2]}.",
            f"{flags[1]} orders use {labels[3]}.",
        ]
        prelude = f"{service.title()} revision. Use total = {metric}. Check exceptions first. "
    else:
        body = [
            f"Default: if total is {phrase} {n}, choose {labels[0]}. Otherwise choose {labels[1]}.",
            f"Flag {flags[0]} selects {labels[2]}.",
            f"Flag {flags[1]} selects {labels[3]}.",
        ]
        prelude = f"{service.title()} policy. Total = {metric}. Flags override the default. "
    return prelude + " ".join(body[i] for i in order) + " " + rank


def panels(part, count, *, seeds=None, single=False, varied=False):
    if count <= 0 or (part != "train" and (single or varied)):
        raise ValueError("positive group count and training-only unpaired control required")
    if seeds is not None and (not seeds or len(set(seeds)) != len(seeds) or set(seeds) & set(sum(SEEDS.values(), []))):
        raise ValueError("extra seeds must be new")
    for seed in seeds or SEEDS[part]:
        for g in range(count):
            rng = random.Random(f"fork/{part}/{seed}/{g}")
            service, x, y, a, b, *outputs = SERVICES[part][g % len(SERVICES[part])].split()
            f = [x, y, a, b]
            letters = rng.sample(CODES, 4)
            op = 0 if part == "desk" else (rng.randrange(2) if part != "field" else 2)
            high = rng.choice([True, False])
            cut = rng.randint(*BOUNDS[part])
            extra = g % 3 if part != "field" else (g + g // len(SERVICES[part])) % 2
            probes = requests(f, op, cut, rng, extra)
            before = {
                "cut": cut + rng.choice((-3, 3)),
                "include": rng.choice([False, True]),
                "priority": rng.randrange(2),
            }
            actual = {"cut": cut, "include": rng.choice([False, True]), "priority": rng.randrange(2)}
            order = rng.sample(range(3), 3)
            word = rng.choice(SENSE[part])
            tie = rng.choice(RANK[part])
            style = part
            if varied:
                alt = random.Random(f"fork/new-wording/{seed}/{g}")
                style = alt.choice(["train", "train", "routing", "notice"])
                word = alt.choice(
                    SENSE["train"]
                    + [
                        ("equal to or above", "over", "equal to or below", "under"),
                        (
                            "greater than or equal to",
                            "strictly larger than",
                            "smaller than or equal to",
                            "strictly smaller than",
                        ),
                        ("not less than", "larger than", "not more than", "smaller than"),
                        ("as high as or higher than", "strictly over", "as low as or lower than", "strictly under"),
                        ("at or over", "in excess of", "at or under", "less than"),
                        ("a minimum of", "above", "a maximum of", "below"),
                    ]
                )
                tie = alt.choice(
                    RANK["train"]
                    + [
                        "If {a} and {b} apply, favor the former.",
                        "If {b} and {a} apply, favor the latter.",
                        "Select {a} instead of {b} on a tie.",
                        "Treat {b} as secondary to {a}.",
                        "If both hold, never use {b}. Use {a}.",
                        "A tie always goes to {a}.",
                        "If the flags conflict, prefer {a} to {b}.",
                    ]
                )
            versions = list(product((False, True), (0, 1)))
            rng.shuffle(versions)
            for include, leader in versions[:1] if single else versions:
                after = {"cut": cut, "include": include, "priority": leader}
                example = {
                    "group": f"{seed}/{g}",
                    "seed": seed,
                    "part": part,
                    "fields": f,
                    "outputs": outputs,
                    "letters": letters,
                    "op": op,
                    "high": high,
                    "before": before,
                    "after": after,
                    "valid_inputs": probes[0],
                    "requests": probes[1],
                    "original_code": implementation(f, op, high, outputs, before),
                    "candidate_code": implementation(f, op, high, outputs, actual),
                    "alternative_code": implementation(f, op, high, outputs, actual, inverted=True),
                    "old_policy": policy(service, f, op, high, outputs, letters, before, word, tie, order, style),
                    "revised_policy": policy(service, f, op, high, outputs, letters, after, word, tie, order, style),
                }
                if part == "field":
                    example["missing_guard"] = implementation(f, op, high, outputs, actual, drop=extra)
                    example["other_missing_guard"] = implementation(f, op, high, outputs, actual, drop=1 - extra)
                example["id"] = key([example["group"], example["revised_policy"], probes[1]])[:16]
                yield example


def target(ex):
    return [ex["letters"][reference(ex, item)] for item in ex["requests"]]


def rename(ex):
    """Rename input symbols everywhere, preserving amounts, actions, prompt order and case pairing."""
    rng = random.Random("alias/" + ex["group"])
    names = rng.sample(("olive", "cherry", "plum", "lemon", "peach", "apple", "grape", "pear"), 4)
    if set(names) & set(ex["fields"]):
        raise ValueError("alias collision")
    mapping = dict(zip(ex["fields"], names, strict=True))
    renamed = dict(ex, fields=names)
    for field in (
        "old_policy",
        "revised_policy",
        "original_code",
        "candidate_code",
        "alternative_code",
        "missing_guard",
        "other_missing_guard",
    ):
        if field in ex:
            renamed[field] = re.sub(r"\b\w+\b", lambda m: mapping.get(m[0], m[0]), ex[field])
    renamed["requests"] = [{mapping[k]: v for k, v in row.items()} for row in ex["requests"]]
    renamed["valid_inputs"] = [dict(f, name=mapping[f["name"]]) for f in ex["valid_inputs"]]
    return renamed


def question(ex, *, omit=False, previous=False, relative=False):
    lines = []
    for pos, item in enumerate(ex["requests"]):
        facts = ", ".join(f"{k}={v}" for k, v in item.items())
        total = amount(item, ex["fields"], ex["op"])
        line = f"{pos + 1}. {facts}, total={total}"
        if relative:
            # Each notice names the comparison after the metric definition and uses no later numbers.
            text = ex["old_policy" if previous else "revised_policy"]
            cut = int(re.findall(r"\b\d+\b", text)[-1])
            relation = "less than" if total < cut else "greater than" if total > cut else "equal to"
            line += f" ({relation} {cut})"
        lines.append(line)
    text = ex["old_policy" if previous else "revised_policy"]
    return ("[Policy unavailable]" if omit else text) + "\n" + "\n".join(lines)


def messages(ex, *, train=False, omit=False, previous=False, relative=False):
    result = [
        {"role": "system", "content": INSTRUCTION},
        {"role": "user", "content": question(ex, omit=omit, previous=previous, relative=relative)},
    ]
    if train:
        result.append({"role": "assistant", "content": json.dumps(target(ex))})
    return result
