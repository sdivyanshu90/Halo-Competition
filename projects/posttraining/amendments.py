"""Generate independent clauses for training and six related versions of each review policy."""

import hashlib
import json
import random

from routing import ACTIONS, CONDITIONS, FORMS, SUBJECTS

ACTIONS_OUT = ("pay", "deny", "ask", "escalate")
OPS = ("<=", "<", ">=", ">")
PARSER_TASK = (
    "Read the current invoice policy. The amount is the fall in the invoice total, measured in whole cents. "
    "Return only a JSON object with these four keys. "
    '"limit" is the active integer threshold in cents. "test" is one of "<=", "<", ">=", ">". '
    '"yes" is the instruction if this test holds and "no" applies otherwise. '
    'For those instructions use "pay" for approval, "deny" for rejection, "ask" for requesting evidence '
    'or "escalate" for referral. Ignore other numbers and any superseded guidance.\n\n'
)
# Training uses no comparison between revisions and no counterexample labels.
VERBS = tuple(
    ACTIONS[letter] + extra
    for letter, extra in zip(
        "ABCD",
        (
            ("accept the bill", "settle the invoice", "authorize the transfer", "approve it for payment"),
            ("refuse payment", "decline the bill", "disallow payment", "decline the charge"),
            ("ask for proof", "get a receipt", "require documents", "ask for documentation"),
            ("pass it to the supervisor", "consult a manager", "refer to management", "escalate for a decision"),
        ),
        strict=True,
    )
)
TERMS = tuple(
    CONDITIONS[letter] + extra
    for letter, extra in zip(
        "ABCD",
        (
            ("not over", "not above", "a maximum of", "at or under", "no larger than"),
            ("strictly under", "beneath", "underneath", "strictly smaller than", "not as much as"),
            ("not below", "not under", "a minimum of", "at or over", "not less than"),
            ("strictly greater than", "over", "strictly above", "beyond", "in an amount above"),
        ),
        strict=True,
    )
)
STYLES = FORMS["train"] + (
    "Take this action when {condition}. Please {yes}. For all other amounts, {no}.",
    "If {condition}, then we {yes}. When the condition is false, we {no}.",
    "Please {no} for a failed check. The check passes if {condition}. For a passed check, {yes}.",
    "When {condition} the clerk must {yes}. If that is not so the clerk must {no}.",
    "A clerk should {no} if our check fails. Check whether {condition}. On success, {yes}.",
    "If {condition} the instruction is to {yes}. The alternative is to {no}.",
    "Unless {condition}, the clerk must {no}. On meeting the condition the clerk must {yes}.",
    "The clerk should {yes} so long as {condition}. The fallback is to {no}.",
)
CONTEXT = (
    "{rule}",
    "{rule}",
    "Retired threshold {other}. {rule}",
    "{rule} A suggestion to switch to {other} cents was not adopted.",
    "This is memo {other}. {rule}",
    "The old limit was {other} cents. It no longer applies. {rule}",
    "Use the following for this bill. {rule} Store receipts for {other} days.",
    "Our team initially wanted to {decoy}. That suggestion was rejected. {rule}",
    "Reference {other}. The previous version said to {decoy}. Its replacement follows. {rule}",
)
# Separate forms for smoke tests. The final review also has its own action vocabulary.
DEV_STYLE = (
    "Test whether {condition}. A pass means we {yes}. Otherwise we {no}.",
    "The standing order is to {no} unless {condition}. For that exception, {yes}.",
    "Provided {condition}, {yes}. Failing this, {no}.",
    "Current instruction for staff. We {yes} if {condition}, and {no} if it is not.",
)
DEV_CONTEXT = (
    "A limit of {other} was rejected last month. {rule}",
    "{rule} This replaces rule {other}.",
    "We no longer automatically {decoy}. {rule}",
    "Message {other} from operations. {rule}",
)
REVIEW_WORDS = (
    ("release the funds", "pay this bill", "authorize settlement", "approve the charge"),
    ("decline the request for payment", "reject the charge", "withhold payment", "refuse this bill"),
    ("get supporting evidence", "obtain the invoice backup", "ask to see the receipt", "obtain documentation"),
    ("escalate to management", "refer this to a manager", "send to a supervisor", "refer this for review"),
)
REVIEW_TESTS = (
    ("no greater than", "equal to or less than", "not more than"),
    ("strictly less than", "lower than", "short of"),
    ("no smaller than", "equal to or more than", "not short of"),
    ("strictly more than", "larger than", "in excess of"),
)
REVIEW_STYLE = (
    "When {condition}, the desk will {yes}. The desk will {no} for every other amount.",
    "For ordinary cases {no}. Only if {condition} should you depart from that and {yes}.",
    "Our procedure is simple. Is it true that {condition}? For yes, {yes}. For no, {no}.",
    "Test whether {condition}. If the answer is negative, {no}. With an affirmative answer, {yes}.",
    "A direction to {no} applies everywhere except where {condition}. In that event, {yes}.",
    "For your information, we {yes} in cases where {condition}. Outside this range we {no}.",
)
REVIEW_CONTEXT = (
    "Excerpt from handbook {other}. {rule}",
    "{rule} Please discard the old threshold of {other} cents.",
    "Audit trail. A request to {decoy} in every case was withdrawn. {rule}",
    "The previous cutoff of {other} cents is obsolete. Our replacement is below. {rule}",
    "This month some suppliers asked us to {decoy} by default. We declined. {rule}",
    "{rule} Staff may see a proposed limit of {other} on the intranet. Do not use it.",
)
SEEDS = {
    "dev": [401119, 411241, 421289],
    "review": [440117, 449971, 463183],
    "language": [470153, 481031, 492031],
    "memos": [510031, 521021, 536033],
}
PARTS = ("review", "language", "memos")
CHANGE = ("old", "rephrased", "complement", "equality", "moved", "action")


def record(cut, low, high, test):
    """cut is the first nonnegative integer with the upper action."""
    if cut < 2 or low == high or test not in OPS:
        raise ValueError("expected two distinct commands and a positive cut")
    below = test.startswith("<")
    return {
        "limit": cut - int(test in ("<=", ">")),
        "test": test,
        "yes": low if below else high,
        "no": high if below else low,
    }


def clause(rng, part, rule):
    if part == "train":
        subject = rng.choice(SUBJECTS["train"])
        verbs, ops, styles, context = VERBS, TERMS, STYLES, CONTEXT
    elif part == "dev":
        subject = rng.choice(("fall in the bill", "invoice saving"))
        verbs, ops, styles, context = VERBS, TERMS, DEV_STYLE, DEV_CONTEXT
    else:
        subject = rng.choice(
            ("discount on the bill", "reduction in the invoice total", "amount saved", "drop in cost")
        )
        styles = REVIEW_STYLE
        verbs, ops = (VERBS, TERMS) if part == "review" else (REVIEW_WORDS, REVIEW_TESTS)
        context = REVIEW_CONTEXT if part == "memos" else ("{rule}",)
    test = rng.choice(ops[OPS.index(rule["test"])])
    test_text = f"the {subject} is {test} {rule['limit']} cents"
    sentence = rng.choice(styles).format(
        condition=test_text,
        yes=rng.choice(verbs[ACTIONS_OUT.index(rule["yes"])]),
        no=rng.choice(verbs[ACTIONS_OUT.index(rule["no"])]),
    )
    amount = rng.randint(1, min(4201, rule["limit"] - 1))
    other = rule["limit"] + rng.choice((-amount, amount))
    decoy = rng.choice(verbs[rng.randrange(4)])
    return rng.choice(context).format(rule=sentence, other=other, decoy=decoy)


def identifier(text):
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def training(groups):
    rng = random.Random("amend/73")
    samples = []
    for i in range(groups):
        first = rng.choice((25, 1000, 10000))
        cut = rng.randint(first, first + (220 if first == 25 else 590))
        spec = record(cut, *rng.sample(ACTIONS_OUT, 2), OPS[i % 4])
        text = clause(rng, "train", spec)
        samples.append(
            {
                "messages": [
                    {"role": "user", "content": PARSER_TASK + text},
                    {"role": "assistant", "content": json.dumps(spec, separators=(",", ":"))},
                ]
            }
        )
    rng.shuffle(samples)
    if len({r["messages"][0]["content"] for r in samples}) != len(samples):
        raise ValueError("duplicate training input")
    return samples


def render_group(part, seed, i):
    if part not in SEEDS or i < 0:
        raise ValueError("unknown cohort or group")
    rng = random.Random(f"amend/{part}/{seed}/{i}")
    first = {"dev": 3100, "review": 5700, "language": 16900, "memos": 77100}[part]
    cut = rng.randint(first, first + 1499)
    low, high, spare = rng.sample(ACTIONS_OUT, 3)
    op = OPS[i % 4]
    other = {"<=": ">=", "<": ">", ">=": "<=", ">": "<"}[op]
    toggled = {"<=": "<", "<": "<=", ">=": ">", ">": ">="}[op]
    shifted = cut - 1 if op in ("<=", ">") else cut + 1
    move = rng.randint(8, 60) * rng.choice([-1, 1])
    swap = (low, spare) if rng.getrandbits(1) else (spare, high)
    rules = [
        record(cut, low, high, op),
        record(cut, low, high, op),
        record(cut, low, high, other),
        record(shifted, low, high, toggled),
        record(cut + move, low, high, op),
        record(cut, *swap, op),
    ]
    seen = set()
    for label, spec in zip(CHANGE, rules, strict=True):
        text = clause(rng, part, spec)
        for _ in range(16):
            if text not in seen:
                break
            text = clause(rng, part, spec)
        if text in seen:
            raise ValueError("identical clauses in a panel")
        seen.add(text)
        yield {
            "id": identifier(text),
            "group": f"{seed}/{i}",
            "part": part,
            "edit": label,
            "text": text,
            "expected": spec,
        }


def cases(split, groups, seeds=None):
    if split == "audit":
        if seeds:
            raise ValueError("use a single test family with extra seeds")
        return [r for part in PARTS for r in cases(part, groups)]
    if seeds and (set(seeds) & set(sum(SEEDS.values(), [])) or len(set(seeds)) != len(seeds)):
        raise ValueError("choose fresh, distinct seeds")
    return [r for seed in seeds or SEEDS[split] for i in range(groups) for r in render_group(split, seed, i)]
