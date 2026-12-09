"""Localize repairs after a changed premise in a tiny dependency graph."""

from .cases import Case


def cases(world):
    items, unit = 1 + world % 9, 3 + world // 9 % 17
    fee = 2 + world // 153
    free_at = items * unit + 1
    for change in (0, 1):

        def evaluate(n):
            subtotal = n * unit
            shipping = fee if subtotal < free_at else 0
            return {
                "subtotal": subtotal,
                "shipping": shipping,
                "due": subtotal + shipping,
                "store": 17,
            }

        old = evaluate(items)
        updated = evaluate(items + change)
        repair = {name: value for name, value in updated.items() if old[name] != value}
        prompt = (
            f"Units originally {items}, now {items + change}. Unit price {unit}. "
            f"Shipping is {fee} when subtotal is below {free_at}, otherwise zero. "
            f"Due is subtotal plus shipping. Store ID is independent. Old values: {old}. "
            'Return {"repairs":{...}} with only changed derived fields and new integer values.'
        )
        yield Case(f"looptutor/{world}", prompt, [{"repairs": repair}])
