"""Read two contract capabilities with a frozen NLI encoder, then run a learned recovery policy."""

import re
from functools import lru_cache

from .recovery_clock import clock_observation
from .recovery_curriculum import TRAIN_FIELDS

# Support statements come from training-only contract forms. Each column is an
# observable property, never a recovery action.
EXAMPLES = (
    (
        "The provider can tell us whether this transaction completed.",
        "We can see the definitive order status.",
        "There is a reliable way to query the merchant for the outcome.",
        "A definitive transaction record is accessible.",
    ),
    (
        "We cannot check what happened to the transaction.",
        "It is impossible to retrieve the order status.",
        "The provider offers no way to inspect the result.",
        "The outcome cannot be verified with the merchant.",
    ),
    (
        "Repeating an unexpired request has no additional effect.",
        "The platform ignores a duplicate reference while it is active.",
        "A repeat cannot create a second charge with the same valid key.",
        "Processing is idempotent for a live identifier.",
        "The same still-valid identifier is processed only once.",
    ),
    (
        "Replaying a live reference can produce another charge.",
        "The merchant can execute the same request more than once.",
        "Repeated submissions are independent, even when the key is reused.",
        "There is no duplicate suppression.",
        "Two submissions can cause two orders.",
    ),
)


def support():
    from .recovery_vote_replay import DEDUP, LOOKUP

    return tuple(
        tuple(
            dict.fromkeys(
                [
                    *EXAMPLES[i],
                    *[t[i // 2][i % 2] for t in TRAIN_FIELDS],
                    *[p[i % 2] for p in (LOOKUP if i < 2 else DEDUP)],
                ]
            )
        )
        for i in range(4)
    )


def facts(prompt):
    result = []
    for sentence in re.split(r"[.!?;\n]+", prompt):
        s = sentence.strip()
        if not s or re.search(
            r"\b(?:json|otherwise|choose|prefer|respond|return only|if possible|if available|if necessary)\b",
            s,
            re.IGNORECASE,
        ):
            continue
        if re.match(
            r"(?:if |determine|check |first |retry |escalate |repeat |look up |set |resolve |answer |use |output )",
            s,
            re.IGNORECASE,
        ):
            continue
        if re.search(
            r"\b\d+\s*[- ]?(?:minutes?|mins?)\b|\b(?:minutes?|mins?)\s*\d+",
            s,
            re.IGNORECASE,
        ):
            continue
        result.append(s)
    return result[:32]


def canonical_observation(lookup, protected, clock):
    return (
        "Recovery observation. Outcome inquiry: "
        + ("available" if lookup else "unavailable")
        + ". Duplicate suppression with a valid reference: "
        + ("guaranteed" if protected else "absent")
        + ". Request clock: "
        + (clock or "unknown")
        + '. Choose the recovery action. Output one JSON object with the single field "action".'
    )


class Observer:
    def __init__(self, path, device="cpu"):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.model = (
            AutoModelForSequenceClassification.from_pretrained(path).eval().to(device)
        )
        self.device = device
        self.entailment = next(
            int(i)
            for i, s in self.model.config.id2label.items()
            if s.lower() == "entailment"
        )
        self._torch = torch
        self.support = support()
        self.clause_scores = lru_cache(maxsize=4096)(self._score_clause)

    def _score_clause(self, clause):
        hypotheses = [h for group in self.support for h in group]
        inputs = self.tokenizer(
            [clause] * len(hypotheses),
            hypotheses,
            padding=True,
            truncation=True,
            max_length=160,
            return_tensors="pt",
        ).to(self.device)
        with self._torch.inference_mode():
            scores = (
                self.model(**inputs)
                .logits.float()
                .softmax(dim=-1)[:, self.entailment]
                .tolist()
            )
        return scores

    def observe(self, prompt):
        clauses = facts(prompt)
        if not clauses:
            raise ValueError("no contract observations found")
        values = [self.clause_scores(c) for c in clauses]

        def margins(clause, scores):
            start = 0
            result = []
            for group in self.support:
                values = sorted(scores[start : start + len(group)], reverse=True)
                match = clause.casefold() in {s.rstrip(".").casefold() for s in group}
                result.append(2.0 if match else sum(values[:2]) / 2)
                start += len(group)
            return result

        evidence = [margins(c, v) for c, v in zip(clauses, values, strict=True)]

        def strongest(i):
            return max(
                evidence,
                key=lambda row: abs(row[i] - row[i + 1]) * max(row[i], row[i + 1]),
            )[i : i + 2]

        strengths = strongest(0) + strongest(2)
        return {
            "lookup": strengths[0] > strengths[1],
            "protected": strengths[2] > strengths[3],
            "clock": clock_observation(prompt),
            "strengths": strengths,
        }
