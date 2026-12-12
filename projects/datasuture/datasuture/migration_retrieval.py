"""Transfer the answer of the closest training contract after replacing schema names by roles."""

import argparse
import json
import math
import re
import statistics
import sys
from collections import Counter, defaultdict

from .migration_check import report
from .migrations import SPLITS, evaluation, generate, proposal_target


def words(row):
    contract = row["prompt"].split("\nContract: ", 1)[1].splitlines()[0].casefold()
    names = {name: f"col{i}" for i, name in enumerate(row["columns"])}
    return [names.get(term, term) for term in re.findall(r"\w+|[=<>]", contract)]


def grams(sequence, n):
    return [tuple(sequence[i : i + n]) for i in range(len(sequence) - n + 1)]


def features(tokens):
    return Counter(g for n in (1, 2, 3) for g in grams(tokens, n))


def retrieval(train, cases):
    """Use only the last user turn and public schema. Adapt a complete neighbor's answer to this schema."""
    vectors = [features(words(row)) for row in train]
    contracts = {tuple(words(r)) for r in train}
    corpus = {r["prompt"] for r in train}
    freq = Counter(g for v in vectors for g in v)
    index = defaultdict(list)

    def weight(g, count):
        return math.log((1 + len(train)) / (1 + freq[g])) * count

    def normalized(vec):
        weights = {g: weight(g, count) for g, count in vec.items() if g in freq}
        length = math.sqrt(sum(w * w for w in weights.values()))
        return {g: w / length for g, w in weights.items()} if length else {}

    for i, vector in enumerate(vectors):
        for g, value in normalized(vector).items():
            index[g].append((i, value))
    trace = []
    match = Counter()
    predictions = []
    for row in cases:
        tokens = words(row)
        match["identical_user_turn"] += row["prompt"] in corpus
        match["identical_normalized_contract"] += tuple(tokens) in contracts
        scores = [0.0] * len(train)
        for term, query_weight in normalized(features(tokens)).items():
            for i, w in index.get(term, ()):
                scores[i] += query_weight * w
        best = max(range(len(train)), key=scores.__getitem__)
        neighbor = train[best]
        candidate = proposal_target(neighbor)
        if "sql" in candidate:
            mapping = dict(zip(neighbor["columns"], row["columns"], strict=True))
            candidate["sql"] = re.sub(r"\b[a-z_]+\b", lambda m, names=mapping: names.get(m[0], m[0]), candidate["sql"])
        predictions.append({"id": row["id"], "raw": json.dumps(candidate)})
        trace.append({"id": row["id"], "neighbor": neighbor["id"], "cosine": scores[best]})
    values = [r["cosine"] for r in trace]
    return {
        "cases": len(cases),
        "training": len(train),
        "collisions": match,
        "nearest_cosine": {"median": statistics.median(values), "max": max(values)},
        "scores": report(cases, predictions)["scores"],
        "matches": trace,
        "predictions": predictions,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--train-groups", type=int, default=256)
    cli.add_argument("--split", choices=SPLITS, default="audit")
    cli.add_argument("--groups", type=int, default=8)
    cli.add_argument("--varied", action="store_true")
    cli.add_argument("--enriched", action="store_true")
    cli.add_argument("--fresh-seeds", type=int, nargs="+")
    args = cli.parse_args()
    train_rows = list(
        generate("train", args.train_groups, mixed=True, propose=True, varied=args.varied, enriched=args.enriched)
    )
    examples = evaluation(args.split, args.groups, mixed=True, propose=True, seeds=args.fresh_seeds)
    sys.stdout.write(json.dumps(retrieval(train_rows, examples), indent=2) + "\n")
