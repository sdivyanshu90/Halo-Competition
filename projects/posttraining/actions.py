"""Test a narrow invoice rule format with an explicit action and its opposite."""

import hashlib
import re

from invoices import decision, generate

SEEDS = {"test": [150061, 160073, 170081]}
SUBJECTS = ("the net price decrease", "the drop in the quoted subtotal", "the reduction before tax")
BOUNDS = {
    "A": ("at most {k}", "no more than {k}", "{k} or smaller", "less than or equal to {k}"),
    "B": ("under {k}", "less than {k}", "strictly below {k}", "smaller than {k}"),
    "C": ("at least {k}", "no less than {k}", "{k} or larger", "greater than or equal to {k}"),
    "D": ("over {k}", "more than {k}", "strictly above {k}", "larger than {k}"),
}
COMPLEMENT = {"A": "D", "B": "C", "C": "B", "D": "A"}
FORM = re.compile(r"If ([^,.\n]+), (accept|reject) the invoice\. Otherwise (reject|accept) it\.")


def split(part, seed, worlds):
    """Cross identical conditions with opposite actions on two executed price traces."""
    if part != "test" or seed not in SEEDS["test"] or worlds != 48:
        raise ValueError("The action comparison uses three fixed cohorts of 48 groups")
    subject = SUBJECTS[SEEDS["test"].index(seed)]
    phrases = {}
    for inclusive, operators in [(True, "AD"), (False, "BC")]:
        rules = []
        for operator in operators:
            for bound in BOUNDS[operator]:
                clause = f"If {subject} is {bound}, "
                allow = clause + "accept the invoice. Otherwise reject it."
                deny = clause + "reject the invoice. Otherwise accept it."
                rules.append((allow, deny) if operator in "AB" else (deny, allow))
        phrases[inclusive] = rules
    return generate(seed, worlds, phrases, (160, 219))


def decompose(clause):
    """Read the action from the surface form. Leave comparison words untouched."""
    match = FORM.fullmatch(clause)
    if match is None or match[2] == match[3]:
        raise ValueError("Expected an explicit two-action invoice rule")
    condition = match[1][0].upper() + match[1][1:] + "."
    return condition, match[2] == "reject"


def condition_prompt(prompt):
    """Make the same parser request for either action on an identical trace."""
    prefix, clause = prompt.split("\nClause: ")
    condition, invert = decompose(clause.removesuffix("\nOperator:"))
    body = prefix.split(". ", 1)[1] + "\nClause: " + condition + "\nOperator:"
    uid = hashlib.sha256(body.encode()).hexdigest()[:12]
    return uid, f"Case {uid}. {body}", invert


def questions(examples):
    """Score each distinct condition on a given trace once."""
    selected = {}
    for row in examples:
        uid, prompt, invert = condition_prompt(row["prompt"])
        operator = COMPLEMENT[row["answer"]] if invert else row["answer"]
        if uid in selected:
            if selected[uid]["prompt"] != prompt or selected[uid]["answer"] != operator:
                raise ValueError("Conflicting condition labels")
            continue
        selected[uid] = {
            "id": uid,
            "prompt": prompt,
            "seed": row["seed"],
            "group": row["group"],
            "images": [],
            "answer": operator,
        }
    return list(selected.values())


def decode(examples, predictions):
    answers = {r["id"]: r["predicted"] for r in predictions}
    if len(answers) != len(predictions):
        raise ValueError("Duplicate condition prediction")
    results = []
    for row in examples:
        uid, _, invert = condition_prompt(row["prompt"])
        selected = COMPLEMENT[answers[uid]] if invert else answers[uid]
        violation = decision(row, selected)
        results.append(
            {
                "id": row["id"],
                "seed": row["seed"],
                "group": row["group"],
                "choice_predicted": selected,
                "predicted": violation,
                "choice_expected": row["answer"],
                "expected": row["decision"],
            }
        )
    return results
