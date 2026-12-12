"""Reconstruct connector decisions from the comparison outputs and score every diagram."""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import flow
import flow_report
import map_exports
import map_reader
import map_transfer


def geometry_fit():
    """Select a width ratio on the 768 training crops, breaking ties toward a higher threshold."""

    def predict(values, t):
        return "D" if values is None else map_reader.direction(values, t)

    rows = flow.split("train", 73, 768)
    features = []
    for row in rows:
        tile = row["images"][0]
        features.append((None if flow_report.disconnected(tile) else map_reader.thickness(tile), row["answer"]))
    score, threshold = max((sum(predict(x, i / 100) == y for x, y in features), i) for i in range(30, 101))
    return score, threshold / 100


def original(record):
    """Audit the native round-node template with no coordinates passed to the detector."""
    count, threshold = geometry_fit()
    graphs = [g for seed in flow.SEEDS["paired"] for g in flow.maps("paired", seed, 8)]
    held = {row["id"]: row for g in graphs for row in g["cases"]}
    models = {}
    for arm in ("base", "adapter"):
        entries = record[arm]
        if len(entries) != len(held) or {r["id"]: r["expected"] for r in entries} != {
            k: r["answer"] for k, r in held.items()
        }:
            raise ValueError("connector record does not match this suite")
        models[arm] = {r["id"]: r["predicted"] for r in entries}
    images = centers = crops = 0
    for g in graphs:
        for v in g["views"]:
            points, contacts = map_reader.round_nodes(v["image"])
            if points != g["points"] or contacts != g["contacts"]:
                raise ValueError("incorrect inferred boxes or order")
            images += 1
            centers += len(points)
            for tile, key in zip(flow.crops(v["image"], points, contacts), v["refs"], strict=True):
                if tile.tobytes() != held[key]["images"][0].tobytes():
                    raise ValueError("crop differs from the public replay")
                crops += 1
    arms = {arm: {} for arm in (*models, "geometry", "width")}
    for key, row in held.items():
        tile = row["images"][0]
        labels = {arm: values[key] for arm, values in models.items()}
        labels["geometry"] = map_reader.endpoints(tile)
        labels["width"] = map_reader.direction(map_reader.thickness(tile), threshold)
        blank = flow_report.disconnected(tile)
        for arm, predicted in labels.items():
            arms[arm][key] = "D" if blank else predicted
    scores = {arm: flow_report.assess(graphs, predictions)["counts"] for arm, predictions in arms.items()}
    return {
        "detected_images": images,
        "matched_centers": centers,
        "matched_crops": crops,
        "distinct_inputs": len(held),
        "width_train_correct": count,
        "width_threshold": threshold,
        "scores": scores,
    }


def audit(references, replay):
    if set(replay) != set(references) or not references:
        raise ValueError("missing or surplus maps")
    names = {r[0]: i for i, r in enumerate(map_exports.WORKFLOWS)}
    arms = ("base", "adapter", "base_raw", "adapter_raw", "geometry")
    charts = defaultdict(dict)
    details = {}
    unique = {}
    for key, sample in sorted(replay.items()):
        target = references[key]
        name = target["name"]
        theme = target["theme"]
        side = target["reverse"]
        if map_exports.graph(names[name], theme, side)[1] != target:
            raise ValueError("unexpected reference specification")
        if set(sample["boxes"]) != set(target["nodes"]):
            raise ValueError("unmatched steps")
        links = set(map(tuple, target["edges"]))
        proof = flow.certificate(links)
        rows = []
        for (a, b), ident in zip(sample["contacts"], sample["refs"], strict=True):
            expected = {(1, 0): "A", (0, 1): "B", (1, 1): "C", (0, 0): "D"}[((a, b) in links, (b, a) in links)]
            if unique.setdefault(ident, expected) != expected:
                raise ValueError("one bitmap has conflicting labels")
            rows.append(expected)
        if flow.edges(sample["contacts"], rows) != links:
            raise ValueError("missed candidate link")
        details[key] = {"expect": proof, "labels": rows}
        for arm in arms:
            pred = sample[arm]
            labels = pred["labels"]
            guess = pred["proof"]
            inferred = flow.edges(sample["contacts"], labels)
            if flow.certificate(inferred) != guess:
                raise ValueError("saved proof is inconsistent with predicted edges")
            correct = ("path" in proof) == ("path" in guess)
            valid = flow.verify(guess, links)
            if valid and not correct:
                raise ValueError("valid proof implies the correct bypass decision")
            details[key][arm] = {
                "correct": correct,
                "valid": valid,
                "all_edges": inferred == links,
                "false_alarm": not correct and "path" in guess,
                "missed": not correct and "path" in proof,
                "connectors": len(rows),
                "right": sum(a == b for a, b in zip(rows, labels, strict=True)),
            }
        pair = charts[(name, theme)]
        if side in pair:
            raise ValueError("duplicate view")
        pair[side] = key
    if len(charts) != len(names) * len(map_exports.THEMES):
        raise ValueError("missing workflow or theme")

    def reduce_pairs(subset, arm):
        totals = Counter()
        for pair in subset:
            k0, k1 = pair[False], pair[True]
            kind = references[k0]["kind"]
            actual = sum("path" in details[k]["expect"] for k in (k0, k1))
            if actual != {"flip": 1, "both": 2, "neither": 0}[kind]:
                raise ValueError("pair is inconsistent with the test design")
            totals.update(
                pairs=1,
                diagrams=2,
                paths=actual,
                both_valid=all(details[k][arm]["valid"] for k in (k0, k1)),
                both_correct=all(details[k][arm]["correct"] for k in (k0, k1)),
            )
            for k in (k0, k1):
                totals.update(details[k][arm])
        return dict(totals)

    def summary(subset):
        return {arm: reduce_pairs(subset, arm) for arm in arms}

    by_theme = {
        str(i): summary([pair for (_, j), pair in charts.items() if i == j]) for i in range(len(map_exports.THEMES))
    }
    scores = summary(charts.values())
    for arm in arms:
        scores[arm]["all_versions"] = sum(
            all(details[k][arm]["valid"] for (n, _), pair in charts.items() if n == name for k in pair.values())
            for name in names
        )
    return {
        "scores": scores,
        "by_theme": by_theme,
        "distinct_crops": len(unique),
        "templates": len(names),
        "details": details,
    }


def compare(directory, images=None):
    def load(name):
        return json.loads((directory / name).read_text())

    boards, cases = map_reader.read(map_transfer.inputs(images))
    replies = load("responses.json")
    if set(replies) != {"base", "adapter"}:
        raise ValueError("expected both inference arms")
    replay = map_transfer.predictions(boards, cases, replies)
    if json.loads(json.dumps(replay)) != load("proofs.json"):
        raise ValueError("saved replay is not reproducible")
    return audit(load("references.json"), replay)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument("--images", type=Path)
    cli.add_argument(
        "--connectors",
        type=Path,
        default=Path(__file__).resolve().parent / "evidence/muse/flow/connectors.json",
        help="Predictions for the separate two-lane benchmark",
    )
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    native = original(json.loads(args.connectors.read_text()))
    result = compare(args.directory, args.images)
    payload = {"native": native, "exports": result}
    saved = args.directory / "scores.json"
    if saved.is_file() and json.loads(saved.read_text()) != json.loads(json.dumps(payload)):
        raise ValueError("recomputed results differ from the recorded scores")
    if args.out:
        args.out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    sys.stdout.write(json.dumps({"native": native, "exports": result["scores"]}, indent=2) + "\n")
