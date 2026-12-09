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
