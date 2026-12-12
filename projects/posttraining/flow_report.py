"""Recompute graph outcomes from stored connector predictions, offline."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import flow
import numpy as np
from PIL import Image


def features(rows):
    out = []
    for row in rows:
        image = row["images"][0].convert("L").resize((48, 21), Image.Resampling.BILINEAR)
        x = np.asarray(image, dtype=np.float32)
        x = np.abs(x - x[0, 0]).reshape(-1)
        out.append(x / max(np.linalg.norm(x), 1e-6))
    return np.stack(out)


def reference_models(train, cases):
    """Two inexpensive comparators on the same ink-normalized 48 by 21 inputs."""
    x, y = features(train), features(cases)
    classes = np.array([r["answer"] for r in train])
    nearest = classes[np.argmax(y @ x.T, axis=1)]
    labels = np.array(list("ABCD"))
    z = (classes[:, None] == labels).astype(np.float32)
    coeff = np.linalg.solve(x @ x.T + 0.01 * np.eye(len(x)), z)
    ridge = labels[np.argmax((y @ x.T) @ coeff, axis=1)]
    return {
        name: {r["id"]: str(p) for r, p in zip(cases, values, strict=True)}
        for name, values in (("nearest", nearest), ("ridge", ridge))
    }


def assess(graphs, predictions):
    counts = Counter()
    details = []
    for graph in graphs:
        contacts = graph["contacts"]
        answers = []
        cases = graph["cases"]
        counts.update(connectors=len(cases), exact=sum(r["answer"] == predictions[r["id"]] for r in cases))
        for view in graph["views"]:
            truth = flow.edges(contacts, view["labels"])
            inferred = flow.edges(contacts, [predictions[key] for key in view["refs"]])
            expected = flow.certificate(truth)
            observed = flow.certificate(inferred)
            valid = flow.verify(observed, truth)
            bypass = "path" in expected
            found = "path" in observed
            if valid and found != bypass:
                raise ValueError("certificate disagrees with true decision")
            counts.update(
                diagrams=1,
                decisions=found == bypass,
                valid=valid,
                routes=bypass,
                misses=bypass and not found,
                false_alarms=found and not bypass,
                all_edges=truth == inferred,
            )
            answers.append({"expected": expected, "predicted": observed, "valid": valid, "correct": found == bypass})
        kind = graph["kind"]
        counts["pairs"] += 1
        counts["both_correct"] += all(r["correct"] for r in answers)
        counts["both_valid"] += all(r["valid"] for r in answers)
        counts[f"kind_{kind}_total"] += 1
        counts[f"kind_{kind}_valid"] += all(r["valid"] for r in answers)
        details.append(
            {
                "seed": graph["seed"],
                "group": graph["group"],
                "kind": kind,
                "renderer": graph["renderer"],
                "answers": answers,
            }
        )
    return {"counts": dict(counts), "details": details}


def disconnected(tile):
    """A blank central band cannot carry a connector in this drawing grammar."""
    light = np.asarray(tile.convert("L"), dtype=np.int16)
    middle = light.shape[1] // 2
    return np.abs(light[:, middle - 6 : middle + 6] - light[0, 0]).max() < 12


def report(record, controls=True):
    part = record["split"]
    seeds = record.get("fresh_seeds", flow.SEEDS[part])
    if "fresh_seeds" in record:
        flow.check_fresh(seeds)
    graphs = [g for seed in seeds for g in flow.maps(part, seed, record["worlds"])]
    cases = [r for g in graphs for r in g["cases"]]
    truth = {r["id"]: r["answer"] for r in cases}
    arms = {}
    for arm in ("base", "adapter"):
        rows = record[arm]
        if len(rows) != len(truth) or {r["id"]: r["expected"] for r in rows} != truth:
            raise ValueError(f"stale or missing cases for {arm}")
        arms[arm] = {r["id"]: r["predicted"] for r in rows}
    if controls:
        arms.update(reference_models(flow.split("train", 73, record["train_worlds"]), cases))
    if record["control"] == "normal":
        gaps = {r["id"] for r in cases if disconnected(r["images"][0])}
        for arm, predictions in list(arms.items()):
            arms[f"{arm}_gap"] = {k: ("D" if k in gaps else v) for k, v in predictions.items()}
    reports = {arm: assess(graphs, predictions) for arm, predictions in arms.items()}
    for arm, predictions in arms.items():
        reports[arm]["cohorts"] = {
            str(seed): assess([g for g in graphs if g["seed"] == seed], predictions)["counts"] for seed in seeds
        }
    return reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("result", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    measurements = report(json.loads(args.result.read_text()))
    sys.stdout.write(json.dumps({k: v["counts"] for k, v in measurements.items()}, indent=2) + "\n")
    if args.out:
        args.out.write_text(json.dumps(measurements, indent=2) + "\n")
