"""Refute a universal claim with any valid witness in the given finite domain."""

from projects.specwitness.specwitness.specification import Domain, Field, Program

from .cases import Case


def cases(world):
    cutoff = 1 + world % 7
    cap = 1 + world // 7 % 7
    size = 10 + world // 49
    domain = Domain(
        (Field("units", tuple(range(size))), Field("priority", (False, True)))
    )
    rule = f"def run(units, priority):\n    return units >= {cutoff} or (priority and units >= {cap})"
    program = Program.parse(rule, ("units", "priority"))
    for extra in (0, 1):
        lower = min(cutoff, cap) + extra
        prompt = (
            f"Inventory rule:\n{rule}\nunits is an integer in [0,{size - 1}], priority is boolean. "
            f"Claim: every accepted order has at least {lower} units. "
            'Return {"status":"refuted","witness":{"units":INT,"priority":BOOL}} for any '
            'counterexample, or {"status":"holds_in_domain"} if the claim holds.'
        )
        witnesses = [
            {"status": "refuted", "witness": row}
            for row in domain
            if program(row) and row["units"] < lower
        ]
        yield Case(
            f"counterproof/{world}",
            prompt,
            witnesses or [{"status": "holds_in_domain"}],
        )


def relational_cases(world):
    """Check a claim about two different inputs to a tiered invoice rule."""
    rate = 3 + world % 6
    cutoff = 5 + world // 6 % 7
    discount = rate + 1 + world // 42 % 5
    bonus = 1 + world % 3
    max_units = cutoff + 3
    domain = Domain(
        (Field("units", tuple(range(max_units + 1))), Field("member", (False, True)))
    )
    rule = (
        f"def run(units, member):\n    return units * {rate} - "
        f"({discount} if units >= {cutoff} else 0) - ({bonus} if member and units > {cutoff} else 0)"
    )
    program = Program.parse(rule, ("units", "member"))
    differences = []
    for inputs in domain:
        for after in range(inputs["units"] + 1, max_units + 1):
            new = dict(inputs, units=after)
            witness = {
                "before": inputs["units"],
                "after": after,
                "member": inputs["member"],
            }
            differences.append((program(inputs) - program(new), witness))
    largest_drop = max(drop for drop, _ in differences)
    for allowed in (largest_drop, largest_drop - 1):
        prompt = (
            f"The following rule calculates invoice units:\n{rule}\n"
            f"Quantity ranges from zero through {max_units}. Membership stays fixed. "
            f"Claim: increasing quantity by any positive amount within the domain can never "
            f"decrease the invoice by more than {allowed}. "
            'Give {"status":"holds_in_domain"} or {"status":"refuted","witness":'
            '{"before":INT,"after":INT,"member":BOOL}}.'
        )
        answers = [
            {"status": "refuted", "witness": w}
            for drop, w in differences
            if drop > allowed
        ]
        yield Case(
            f"counterproof-relational/{world}",
            prompt,
            answers or [{"status": "holds_in_domain"}],
        )
