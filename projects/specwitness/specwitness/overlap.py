"""Compare both verbatim and canonicalized user-message four-word sequences across splits."""

import json
import re
import sys
from collections import Counter, defaultdict

from .forks import CONFIRM, panels, question


def features(item, canonical):
    words = re.findall(r"\w+", question(item).casefold())
    if canonical:
        mapping = {w: "var" + str(i) for i, w in enumerate(item["fields"] + item["outputs"])}
        words = [mapping.get(w, "number" if w.isdecimal() else "letter" if w in "abcd" else w) for w in words]
    return set(zip(words, words[1:], words[2:], words[3:], strict=False))


def overlap(training, evaluation, *, canonical):
    index = defaultdict(list)
    sizes = []
    for i, row in enumerate(training):
        feats = features(row, canonical)
        sizes.append(len(feats))
        for f in feats:
            index[f].append(i)
    values = []
    for row in evaluation:
        feats = features(row, canonical)
        counts = Counter(i for f in feats for i in index[f])
        values.append(max((n / (len(feats) + sizes[i] - n) for i, n in counts.items()), default=0))
    values.sort()
    return {
        "median": values[len(values) // 2],
        "maximum": values[-1],
        "at_least_0.8": sum(x >= 0.8 for x in values),
        "n": len(values),
    }


def report():
    training = list(panels("train", 576, varied=True))
    existing = {question(x) for x in training}
    results = {}
    for part in [*CONFIRM, "desk"]:
        evaluation = list(panels(part, 24, seeds=CONFIRM.get(part)))
        results[part] = {
            "exact": sum(question(x) in existing for x in evaluation),
            "words": overlap(training, evaluation, canonical=False),
            "canonical": overlap(training, evaluation, canonical=True),
        }
    return results


if __name__ == "__main__":
    sys.stdout.write(json.dumps(report(), indent=2) + "\n")
