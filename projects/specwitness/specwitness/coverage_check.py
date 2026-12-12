"""Replay missing branch detections on the complete finite domains, including false reports."""

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from .coverage_probe import across, cohort, paired_inputs, prompts, repeat, rotations
from .fork_report import inspect, issued, oracle, parse, read
from .forks import amount, expression, implementation, key
from .specification import render


def sentence_lookup(text, flag):
    """Read an explicit exception label only if one sentence ties it to one letter."""
    letters = []
    for line in text.split("."):
        if re.search(rf"\b{re.escape(flag)}\b", line):
            matches = re.findall(r"\b([A-D])\s*\(\w+\)", line)
            if len(matches) == 1:
                letters.extend(matches)
    return letters[0] if len(letters) == 1 else None


def review(ex, source, first, second, method):
    """Build a report before accessing the hidden interpretation or full-domain scores."""
    if method in ("staged", "rotate"):
        return staged(ex, source, first, second, rotate=method == "rotate")
    if method == "paired":
        return corroborated(ex, source, first, second)
    claims = issued(ex, first, source)
    if claims is None:
        return "invalid", []
    if method == "three":
        return "valid", claims
    if method == "six":
        additional = issued(across(ex), second, source)
        if additional is None:
            return "invalid", []
        return "valid", claims + additional
    extra, index = repeat(ex)
    if method == "lookup":
        flag = next(f for f in ex["fields"][2:] if extra["requests"][index][f])
        letters = parse(first)
        letters[index] = sentence_lookup(ex["revised_policy"], flag)
        second = json.dumps(letters)
    elif method != "four":
        raise ValueError("unknown method")
    more = issued(extra, second, source)
    if more is None:
        return "invalid", []
    if any(claims[i] != more[i] for i in range(3) if i != index):
        return "conflict", []
    return "valid", [*claims, more[index]]


def corroborated(ex, source, first, second):
    """Stop on an existing report. Otherwise require both off-boundary checks to agree on a reversal."""
    status, initial = review(ex, source, first, None, "lookup")
    if status != "valid" or any(c["report"] for c in initial):
        return status, initial
    added = issued(across(ex), second, source)
    if added is None:
        return "invalid", []
    _, index = paired_inputs(ex["fields"], ex["requests"])
    if added.pop(index) != initial[-1]:
        return "conflict", []
    below, above = sorted(added, key=lambda c: amount(c["inputs"], ex["fields"], ex["op"]))
    if below["claim"] == above["claim"] or below["report"] != above["report"]:
        return "conflict", []
    if below["report"] and (below["claim"], above["claim"]) != (above["actual"], below["actual"]):
        return "conflict", []
    return "valid", initial + added


def staged(ex, source, first, second, *, rotate):
    """Check both sides when the four-request check finds no witness. Do not require symmetry."""
    status, initial = review(ex, source, first, None, "lookup")
    if status != "valid" or any(c["report"] for c in initial):
        return status, initial
    if rotate:
        if len(second) != 3:
            raise ValueError("expected three positions")
        parsed = [parse(raw) for raw in second]
        if any(answer is None for answer in parsed):
            return "invalid", []
        winners = []
        for pos in range(3):
            counts = Counter(answers[(pos - i) % 3] for i, answers in enumerate(parsed))
            letter, votes = counts.most_common(1)[0]
            if votes < 2:
                return "conflict", []
            winners.append(letter)
        second = json.dumps(winners)
    extra = issued(across(ex), second, source)
    if extra is None:
        return "invalid", []
    _, index = paired_inputs(ex["fields"], ex["requests"])
    if extra.pop(index) != initial[-1]:
        return "conflict", []
    return "valid", initial + extra


def tally(ex, broken, status, claims):
    good = bad = 0
    for c in claims:
        if c["report"]:
            if c["claim"] == oracle(ex, c["inputs"]):
                good += 1
            else:
                bad += 1
    return {
        "cases": 1,
        "broken": int(broken),
        "invalid": int(status == "invalid"),
        "conflicting": int(status == "conflict"),
        "clean_detections": int(good > 0 and not bad and broken),
        "false_accusations": int(not broken and bad > 0),
        "misses": int(broken and not good),
        "false_reports": bad,
        "clean_verdicts": int(status == "valid" and not bad and bool(good) == broken),
    }


def variants(ex):
    # Negative control. The direction is wrong on every non-equality ordinary request.
    inverse = implementation(ex["fields"], ex["op"], not ex["high"], ex["outputs"], ex["after"])
    names = ex["fields"]
    correct = implementation(names, ex["op"], ex["high"], ex["outputs"], ex["after"])
    condition = f"not {names[2]} and not {names[3]} and {expression(names, ex['op'])} == {ex['after']['cut'] + 1}"
    wrong = ex["outputs"][int(ex["high"])]
    single = render(names, f"{wrong!r} if {condition} else ({correct.split('return ', 1)[1].strip()})")
    row = dict(ex, wrong_direction=inverse, one_sided=single)
    for source in ("candidate_code", "missing_guard", "other_missing_guard", "wrong_direction", "one_sided"):
        regression, _ = inspect(row, source)
        if source == "wrong_direction" and len(regression) not in (25, 26):
            raise ValueError("unexpected off-boundary domain")
        if source == "one_sided" and len(regression) not in (1, 2):
            raise ValueError("unexpected narrow defect")
        yield row, source, bool(regression)


def audit(directory, reserved=False):
    batch = prompts(reserved=reserved)
    all_ids = [p["id"] for p in batch]
    if len(set(all_ids)) != len(all_ids):
        raise ValueError("repeated request set")
    answers = {}
    for arm in ("base", "adapter"):
        predictions = read(directory / (arm + ".jsonl"))
        if [a["id"] for a in predictions] != all_ids:
            raise ValueError("mismatched or missing outputs")
        answers[arm] = {a["id"]: a["raw"] for a in predictions}
    out = {"prompt_sha256": key(batch)}
    for name in ("reserved",) if reserved else ("field", "fresh"):
        scores = defaultdict(lambda: defaultdict(lambda: defaultdict(Counter)))
        comparisons = defaultdict(Counter)
        for ex in cohort(name):
            other, _ = repeat(ex)
            extension = across(ex)
            for row, source, broken in variants(ex):
                for arm, predictions in answers.items():
                    results = {}
                    methods = ["three", "four", "lookup", "six", "paired", "staged"]
                    if reserved:
                        methods.append("rotate")
                    for method in methods:
                        next_row = other if method in ("three", "four", "lookup") else extension
                        second = predictions[next_row["id"]]
                        if method == "rotate":
                            second = [predictions[item["id"]] for item in rotations(row)]
                        status, claims = review(row, source, predictions[ex["id"]], second, method)
                        result = tally(row, broken, status, claims)
                        if method in ("paired", "staged", "rotate"):
                            first_status, initial = review(row, source, predictions[ex["id"]], None, "lookup")
                            result["additional_calls"] = (3 if method == "rotate" else 1) * int(
                                first_status == "valid" and not any(c["report"] for c in initial)
                            )
                        scores[source][arm][method].update(result)
                        results[method] = result["clean_verdicts"]
                    if source == "other_missing_guard":
                        change = results["four"] - results["three"]
                        comparisons[arm][{-1: "lost", 0: "same", 1: "gained"}[change]] += 1
        out[name] = {"scores": scores, "paired_removed": comparisons}
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument("--reserved", action="store_true")
    args = cli.parse_args()
    sys.stdout.write(json.dumps(audit(args.directory, args.reserved), indent=2) + "\n")
