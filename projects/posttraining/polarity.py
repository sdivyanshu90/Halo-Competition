"""CounterProof follow-up. Include rejection rules and evaluate on fresh language."""

from invoices import CLAUSES, decision, generate

__all__ = ["SEEDS", "decision", "split"]
SEEDS = {"train": [73], "dev": [71023, 82037, 93047], "test": [110017, 120043, 130051]}

# A pair specifies complementary accepted sets, in upper-then-lower order.
ADDITIONS = {
    True: [
        ("Reject drops above {k}. All others pass.", "Reject drops of {k} or less. All others pass."),
        ("A cut higher than {k} is forbidden.", "A cut no higher than {k} is forbidden."),
        (
            "A fall of {k} passes. Smaller falls pass and larger ones fail.",
            "A fall of {k} fails. Smaller falls fail and larger ones pass.",
        ),
        ("Any drop exceeding {k} fails. Accept the rest.", "Any drop not exceeding {k} fails. Accept the rest."),
        (
            "A decrease is unacceptable only when it exceeds {k}.",
            "A decrease is unacceptable at or below {k}. Larger ones pass.",
        ),
        (
            "The reduction passes at or below {k}. Reject the rest.",
            "The reduction fails at or below {k}. Approve the rest.",
        ),
        ("Reject a reduction greater than {k}.", "Reject a reduction less than or equal to {k}."),
        (
            "Apply a ceiling of {k}. A drop of exactly {k} passes.",
            "Apply a floor of {k}. A drop of exactly {k} fails.",
        ),
        ("The decrease has an inclusive upper bound of {k}.", "The decrease has an exclusive lower bound of {k}."),
        (
            "A reduction above {k} fails the contract. Anything smaller or equal passes.",
            "A reduction above {k} passes the contract. Anything smaller or equal fails.",
        ),
        (
            "The rule rejects an invoice when the price falls by more than {k}. It accepts all others.",
            "The rule rejects an invoice when the price falls by at most {k}. It accepts all others.",
        ),
        (
            "The decrease may go as high as {k}, including the boundary.",
            "The decrease must clear {k}, excluding the boundary.",
        ),
    ],
    False: [
        ("Reject drops at or above {k}. All others pass.", "Reject drops below {k}. All others pass."),
        ("A cut no lower than {k} is forbidden.", "A cut lower than {k} is forbidden."),
        (
            "A fall of {k} fails. Smaller falls pass and larger ones fail.",
            "A fall of {k} passes. Smaller falls fail and larger ones pass.",
        ),
        ("Any drop reaching or exceeding {k} fails. Accept the rest.", "Any drop under {k} fails. Accept the rest."),
        (
            "A decrease is unacceptable at or above {k}. Smaller ones pass.",
            "A decrease is unacceptable only when it is less than {k}.",
        ),
        (
            "The reduction fails at or above {k}. Approve the rest.",
            "The reduction passes at or above {k}. Reject the rest.",
        ),
        ("Reject a reduction greater than or equal to {k}.", "Reject a reduction less than {k}."),
        (
            "Apply a ceiling of {k}. A drop of exactly {k} fails.",
            "Apply a floor of {k}. A drop of exactly {k} passes.",
        ),
        ("The decrease has an exclusive upper bound of {k}.", "The decrease has an inclusive lower bound of {k}."),
        (
            "A reduction below {k} passes the contract. Anything larger or equal fails.",
            "A reduction below {k} fails the contract. Anything larger or equal passes.",
        ),
        (
            "The rule rejects an invoice when the price falls by at least {k}. It accepts all others.",
            "The rule rejects an invoice when the price falls by less than {k}. It accepts all others.",
        ),
        (
            "The decrease must stay under {k}, excluding the boundary.",
            "The decrease must reach {k}, including the boundary.",
        ),
    ],
}
FRESH = {
    True: [
        (
            "The permitted decrease is capped at {k}, inclusive.",
            "The required decrease has a floor at {k}, exclusive.",
        ),
        (
            "An amount no greater than {k} is required for the decrease.",
            "An amount strictly greater than {k} is required for the decrease.",
        ),
        (
            "Reject any invoice showing a decrease beyond {k}. Accept other decreases.",
            "Reject any invoice showing a decrease of at most {k}. Accept other decreases.",
        ),
        ("Only reductions over {k} are forbidden.", "Only reductions of {k} or less are forbidden."),
        (
            "Drops above {k} fail inspection. Equality and smaller drops pass.",
            "Drops above {k} pass inspection. Equality and smaller drops fail.",
        ),
        (
            "Below {k} is fine for a decrease. Exactly that much is fine too, but more fails.",
            "Below {k} is too small a decrease. Exactly that much also fails, but more passes.",
        ),
    ],
    False: [
        (
            "The permitted decrease is capped at {k}, exclusive.",
            "The required decrease has a floor at {k}, inclusive.",
        ),
        (
            "An amount strictly less than {k} is required for the decrease.",
            "An amount no less than {k} is required for the decrease.",
        ),
        (
            "Reject any invoice showing a decrease of at least {k}. Accept other decreases.",
            "Reject any invoice showing a decrease under {k}. Accept other decreases.",
        ),
        ("Only reductions of {k} or more are forbidden.", "Only reductions below {k} are forbidden."),
        (
            "Drops below {k} pass inspection. Equality and larger drops fail.",
            "Drops below {k} fail inspection. Equality and larger drops pass.",
        ),
        (
            "Above {k} is too large a decrease. Exactly that much also fails, but less passes.",
            "Above {k} is fine for a decrease. Exactly that much is fine too, but less fails.",
        ),
    ],
}


def split(part, seed, worlds):
    if part == "train":
        phrases = {k: CLAUSES["train"][k] + ADDITIONS[k] for k in (True, False)}
        return generate(seed, worlds, phrases, (10, 49))
    if part == "dev":
        return generate(seed, worlds, CLAUSES["challenge"], (90, 119))
    if part == "test":
        return generate(seed, worlds, FRESH, (120, 159))
    raise ValueError(part)
