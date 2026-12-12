"""Reconstruct and score each temporal decision from frozen date-role scores. Run with Python only."""

import argparse
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from bulletins import FIELDS, SEEDS, SWAP_SEEDS, assign, histories, replay, split, swaps


def sentence(row):
    """Keep only the local words around a marked date. Remove every digit, source and ID."""
    contexts = [s for s in row["prompt"].split(". ") if "[" in s]
    if len(contexts) != 1:
        raise ValueError("ambiguous date context")
    return re.sub(r"\[[0-9-]+\]", "@", contexts[0].lower())


def features(text):
    co = Counter(text[i : i + n] for n in (2, 3, 4) for i in range(len(text) - n + 1))
    norm = math.sqrt(sum(v * v for v in co.values()))
    return {k: v / norm for k, v in co.items()}


def lexical(train, held):
    # Maximum cosine per role over distinct example phrases, independent of phrase count and date order.
    examples = {label: {sentence(r) for r in train if r["answer"] == label} for label in FIELDS}
    by_label = [[features(s) for s in sorted(examples[label])] for label in FIELDS]
    lookup = {}
    scores = {}
    for row in held:
        text = sentence(row)
        if text not in lookup:
            x = features(text)
            lookup[text] = [max(sum(v * y.get(k, 0) for k, v in x.items()) for y in group) for group in by_label]
        scores[row["id"]] = lookup[text]
    return scores


def evaluate(stories, scores):
    counts = Counter()
    per_seed = defaultdict(Counter)
    decisions = []
    for story in stories:
        pred = replay(story, scores)
        decisions.append(pred)
        if len(pred) != 6:
            raise ValueError("incomplete query group")
        total = Counter(histories=1)
        for note in story["notices"]:
            fields = assign(note, scores)
            total.update(
                notices=1,
                exact_notice=fields == note["events"],
                drafts=note["events"][0] is None,
                draft_as_public=note["events"][0] is None and fields[0] is not None,
            )
            for r in note["spans"]:
                label = FIELDS[max(range(4), key=scores[r["id"]].__getitem__)]
                total.update(roles=1, correct_roles=label == r["answer"])
        for i, (query, picked) in enumerate(zip(story["queries"], pred, strict=True)):
            true = query["winner"]
            ok = picked == true
            total.update(
                questions=1,
                correct=ok,
                abstentions=true is None,
                correct_abstain=picked is None and true is None,
                missed=picked is None and true is not None,
                wrong_source=picked is not None and true is not None and not ok,
                spurious=picked is not None and true is None,
            )
            total[f"q{i + 1}"] += ok
        total["complete"] = int(total["correct"] == 6)
        counts.update(total)
        per_seed[story["seed"]].update(total)
    return {"counts": counts, "cohorts": dict(per_seed), "decisions": decisions}


def report(record):
    part, n = record["split"], record["worlds"]
    seeds = record.get("fresh_seeds") or (SWAP_SEEDS if part == "swaps" else SEEDS[part])
    if part == "swaps":
        stories = [s for seed in seeds for s in swaps(seed, n)]
    else:
        stories = [s for seed in seeds for s in histories(part, seed, n)]
    rows = [r for s in stories for note in s["notices"] for r in note["spans"]]
    train = split("train", 73, record["train_worlds"])
    keys = {r["id"] for r in train + rows}
    if len(keys) != len(rows) + len(train):
        raise ValueError("overlap or repetition")
    refs = {r["id"]: r["answer"] for r in rows}
    result = {}
    for arm in ("base", "adapter"):
        out = record[arm]
        if len(out) != len(rows) or {r["id"]: r["expected"] for r in out} != refs:
            raise ValueError("incomplete or mislabeled outputs")
        for r in out:
            if len(r["scores"]) != 4 or not all(math.isfinite(x) for x in r["scores"]):
                raise ValueError("invalid score vector")
            if FIELDS[max(range(4), key=r["scores"].__getitem__)] != r["predicted"]:
                raise ValueError("prediction disagrees with logits")
        result[arm] = evaluate(stories, {r["id"]: r["scores"] for r in out})
        if result[arm]["decisions"] != record[arm + "_decisions"]:
            raise ValueError("replay disagrees with saved decisions")
    result["lexical"] = evaluate(stories, lexical(train, rows))
    for values in result.values():
        decisions = values.pop("decisions")
        if part == "swaps":
            complete = flipped = 0
            for i in range(0, len(stories), 2):
                successes = []
                for j in range(6):
                    ok = all(decisions[x][j] == stories[x]["queries"][j]["winner"] for x in (i, i + 1))
                    if j < 3:
                        flipped += ok
                    successes.append(ok)
                complete += all(successes)
            values["swaps"] = {"pairs": len(stories) // 2, "complete": complete, "both_changed": flipped}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("record", type=Path)
    args = parser.parse_args()
    sys.stdout.write(json.dumps(report(json.loads(args.record.read_text())), indent=2) + "\n")
