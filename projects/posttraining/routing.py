"""Compile unseen invoice policies into a comparison and two possible dispositions."""

import hashlib
import itertools
import random

SEEDS = {
    "train": [73],
    "dev": [181211, 184079, 189011],
    "test": [210241, 215117, 223069],
    "challenge": [230011, 230053, 231001],
}
RANGES = {"train": (10, 299), "dev": (300, 399), "test": (400, 699), "challenge": (700, 999)}
SUBJECTS = {
    "train": ("invoice decrease", "price reduction", "drop", "discount impact", "decrease", "fall in total"),
    "dev": ("change in the bill", "price cut"),
    "test": ("reduction in payable amount", "difference in net cost", "decline in the subtotal"),
    "challenge": ("decrease in quoted total", "size of the markdown"),
}
CONDITIONS = {
    "A": ("at most", "no higher than", "less than or equal to", "no more than", "at or below"),
    "B": ("strictly below", "smaller than", "less than", "below", "under"),
    "C": ("at least", "no lower than", "greater than or equal to", "no less than", "at or above"),
    "D": ("strictly over", "greater than", "higher than", "more than", "above"),
}
NOVEL = {"A": "not in excess of", "B": "short of", "C": "not short of", "D": "in excess of"}
ACTIONS = {
    "A": ("accept it", "release payment", "pay the invoice", "approve payment", "authorize payment"),
    "B": ("reject it", "refuse the invoice", "deny payment", "reject payment", "decline the invoice"),
    "C": (
        "request evidence",
        "ask for receipts",
        "request supporting documents",
        "obtain proof",
        "seek documentation",
    ),
    "D": (
        "send it to a manager",
        "escalate to a supervisor",
        "route to manual review",
        "escalate it",
        "refer for review",
    ),
}
NEW_ACTIONS = {
    "A": "pay as billed",
    "B": "turn down payment",
    "C": "obtain the receipts",
    "D": "refer to a supervisor",
}
FORMS = {
    "train": (
        "If {condition}, {yes}. Otherwise {no}.",
        "When {condition}, {yes}. In all remaining cases {no}.",
        "The default is to {no}. If {condition}, {yes} instead.",
        "We {yes} when {condition}. In every other case we {no}.",
        "First check whether {condition}. On a match, {yes}. Without a match, {no}.",
        "Normally {no}, except when {condition}. In that case {yes}.",
        "Only when {condition} do we {yes}. Otherwise we {no}.",
        "The rule is to {no} unless {condition}, in which case we {yes}.",
    ),
    "dev": (
        "Where {condition}, the team must {yes}. For the rest it must {no}.",
        "As a default, {no}. A different rule applies when {condition}. Then {yes}.",
    ),
    "test": (
        "Does this apply? {condition}. If so, {yes}. If not, {no}.",
        "For invoices where {condition} we shall {yes}. All other invoices require us to {no}.",
        "The usual procedure is to {no}. There is one exception. Whenever {condition}, {yes}.",
        "Our instruction is to {no}, with one exception. Should the following test hold, {yes}. Test: {condition}.",
    ),
    "challenge": (
        "These are the instructions if {condition}: {yes}. Failing that, {no}.",
        "Typically we {no}. In the event that {condition} we instead {yes}.",
    ),
}
ASK = {
    "comparison": "Which numeric test is written in the policy? A means <=, B means <, C means >=, D means >.",
    "match": "The stated numeric test is true. What action applies?",
    "miss": "The stated numeric test is false. What action applies?",
}
MENU = " A means approve, B means reject, C means request evidence, D means escalate for review."
PAIRS = list(itertools.combinations("ABCD", 2))
SEEDS["field"] = [276007, 280031, 290021]
PARTS = ("test", "challenge", "field")
SEEDS["audit"] = [s for part in PARTS for s in SEEDS[part]]
RANGES["field"] = (1000, 3000)
SUBJECTS["field"] = ("amount saved on the invoice", "drop in what we owe", "supplier's reduction")
FIELD_CONDITIONS = {
    "A": ("no greater than", "equal to or below"),
    "B": ("strictly less than", "lower than"),
    "C": ("equal to or above", "no smaller than"),
    "D": ("strictly more than", "larger than"),
}
FIELD_ACTIONS = {
    "A": ("approve this bill", "clear the invoice for payment"),
    "B": ("reject the bill", "deny the supplier's claim"),
    "C": ("ask the vendor for proof", "request a copy of the receipt"),
    "D": ("forward this to a manager", "escalate for manual review"),
}
FORMS["field"] = (
    "On the phone the vendor asked us to pay immediately. Ignore that request. "
    "Our rule is to {yes} if {condition}. In any other case, {no}.",
    "Accounts payable memo, entries over 30 days old are handled separately. This one is current. "
    "We generally {no}. The exception is when {condition}. For that exception we {yes}.",
    "We updated the handbook yesterday. If {condition}, please {yes}. "
    "For everything outside that range, please {no}. The date of the update does not affect this test.",
    "Reconciliation note. The clerk wanted to change the policy but we did not change it. "
    "Unless {condition}, {no}. If the test holds, {yes}.",
    "This concerns ordinary invoices. The service fee is already included in the total. "
    "For any invoice where {condition}, {yes}. If that doesn't describe this invoice, {no}.",
    "Ignore the previous limit of 600. The new test is whether {condition}. "
    "If the answer is no, {no}. If the answer is yes, {yes}.",
)


def execute(n, price, threshold, rebate):
    return price * n - (rebate if n >= threshold else 0)


def disposition(drop, limit, fields):
    comparison, match, miss = fields
    cond = {"A": drop <= limit, "B": drop < limit, "C": drop >= limit, "D": drop > limit}
    return match if cond[comparison] else miss


def identifier(text):
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def split(part, seed, worlds):
    """Each pair reverses the dispositions, preserving the test and all money amounts."""
    if part == "audit":
        matches = [p for p in PARTS if seed in SEEDS[p]]
        if len(matches) != 1:
            raise ValueError("use test, challenge or field for a new seed")
        part = matches[0]
    rows = []
    for group in range(worlds):
        rng = random.Random(f"routing/{seed}/{group}")
        limit = rng.randint(*RANGES[part])
        price = rng.randint(45, 97)
        threshold = rng.randint(35, 110)
        op = "ABCD"[group % 4]
        act, alt = PAIRS[(group // 4) % 6]
        if rng.getrandbits(1):
            act, alt = alt, act
        subject = rng.choice(SUBJECTS[part])
        compare = rng.choice(CONDITIONS[op])
        word, other = rng.choice(ACTIONS[act]), rng.choice(ACTIONS[alt])
        if part == "challenge":
            compare, word, other = NOVEL[op], NEW_ACTIONS[act], NEW_ACTIONS[alt]
        if part == "field":
            compare = rng.choice(FIELD_CONDITIONS[op])
            word, other = rng.choice(FIELD_ACTIONS[act]), rng.choice(FIELD_ACTIONS[alt])
            threshold += 70
        form = rng.choice(FORMS[part])
        cond = f"the {subject} is {compare} {limit}"
        amounts = [limit - rng.randint(1, 8), limit, limit + rng.randint(1, 8)]
        for side, (yes, no, first, second) in enumerate(((word, other, act, alt), (other, word, alt, act))):
            rule = form.format(condition=cond, yes=yes, no=no)
            # Use independent comparisons to label traces on both sides and at equality.
            for drop in amounts:
                rebate = price + drop
                old = execute(threshold - 1, price, threshold, rebate)
                new = execute(threshold, price, threshold, rebate)
                if old - new != drop or new < 0:
                    raise ValueError("incorrect invoice totals")
                applies = drop < limit and op in "AB" or drop == limit and op in "AC" or drop > limit and op in "CD"
                answer = first if applies else second
                trace = f"{threshold} units at {price} with a rebate of {rebate} from that quantity: {old} to {new}."
                body = f"{rule}\n{trace}"
                uid = identifier(body)
                rows.append(
                    {
                        "id": uid,
                        "group": group,
                        "side": side,
                        "seed": seed,
                        "answer": answer,
                        "images": [],
                        "prompt": f"Case {uid}. {body}",
                        "clause": rule,
                        "limit": limit,
                        "drop": drop,
                        "before": old,
                        "after": new,
                        "unit_price": price,
                        "units": threshold,
                        "rebate": rebate,
                        "fields": [op, first, second],
                    }
                )
    return rows


def prompts(clause):
    # Every query receives the entire clause. No rule parser supplies a match or a disposition.
    for field, question in ASK.items():
        if field == "comparison":
            body = f"{question}\nInvoice policy: {clause}\nNumeric test:"
        elif field == "match":
            body = f"{MENU.strip()}\nInvoice policy: {clause}\nThe condition HOLDS. Apply the EXCEPTION:"
        else:
            body = f"{MENU.strip()}\nInvoice policy: {clause}\nThe condition FAILS. Apply the DEFAULT:"
        key = identifier(body)
        yield field, key, f"Case {key}. {body}"


def questions(examples):
    cases = {}
    for row in examples:
        for (field, uid, text), label in zip(prompts(row["clause"]), row["fields"], strict=True):
            item = {
                "id": uid,
                "prompt": text,
                "answer": label,
                "group": row["group"],
                "seed": row["seed"],
                "field": field,
                "images": [],
            }
            if uid in cases and item != cases[uid]:
                raise ValueError("repeated policy question across groups")
            cases[uid] = item
    return list(cases.values())


def decode(examples, predictions):
    by_id = {r["id"]: r["predicted"] for r in predictions}
    if len(by_id) != len(predictions) or set(by_id) != {q["id"] for q in questions(examples)}:
        raise ValueError("missing or duplicated predictions")
    results = []
    for row in examples:
        parts = [by_id[key] for _, key, _ in prompts(row["clause"])]
        predicted = disposition(row["before"] - row["after"], row["limit"], parts)
        results.append(
            {
                "id": row["id"],
                "seed": row["seed"],
                "group": row["group"],
                "side": row["side"],
                "predicted": predicted,
                "expected": row["answer"],
                "parts": parts,
                "expected_parts": row["fields"],
            }
        )
    return results


def few_shot(train, held):
    """Four fixed demonstrations per field using only training clauses, one per letter."""
    demos = {}
    for question in train:
        demos.setdefault((question["field"], question["answer"]), question["prompt"].split(". ", 1)[1])
    for row in held:
        field = row["field"]
        prefix = "\n".join(f"{demos[field, k]} {k}" for k in "ABCD")
        heading, question = row["prompt"].split(". ", 1)
        yield {**row, "prompt": f"{heading}. Examples:\n{prefix}\nNew question:\n{question}"}
