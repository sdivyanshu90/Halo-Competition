"""Compare repair decisions using the original blind teacher answers, without any new requests."""

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from .generation import generate_challenge
from .oracle import reference
from .partner_audit import MODELS, canonical, prediction_map, read
from .probes import public_domain
from .specification import Program


def numeric_revision(public):
    """Strong shortcut when a known-good program and the two policies differ by just one integer."""
    before = canonical(public["old_spec"])
    after = canonical(public["revised_spec"])
    changed = set(re.findall(r"\b\d+\b", before)) - set(re.findall(r"\b\d+\b", after))
    supplied = set(re.findall(r"\b\d+\b", after)) - set(re.findall(r"\b\d+\b", before))
    if len(changed) != 1 or len(supplied) != 1:
        return None
    old, new = changed.pop(), supplied.pop()
    pattern = rf"\b{old}\b"
    if re.sub(pattern, new, before) != after or not re.search(pattern, public["original_code"]):
        return None
    domain = public_domain(public)
    names = tuple(f.name for f in domain.fields)
    proposed = Program.parse(re.sub(pattern, new, public["original_code"]), names)
    candidate = Program.parse(public["candidate_code"], names)
    runs = 0
    found = None
    for value in domain:
        expected = proposed(value)
        actual = candidate(value)
        runs += 2
        if found is None and expected != actual:
            found = {"inputs": value, "expected": expected, "actual": actual}
    return {"program_calls": runs, "first_mismatch": found}


def contradicts(fields, inputs, rule):
    """Heuristic for positive exception keys. No attempt to interpret general rule prose."""
    for field in fields:
        name = field["name"]
        if field["type"] == "bool" and rule == name and inputs[name] is False:
            return True
        if field["type"] == "str" and rule in field["choices"] and rule != inputs[name]:
            return True
    return False


def decisions(directory):
    cases = read(directory / "cases.jsonl")
    public = {t.id: t.materialize()[1] for _, t in generate_challenge(41621, 12)}
    runs = {mode: prediction_map(read(directory / (mode + ".jsonl"))) for mode in MODELS}
    if any(set(log) != set(prediction_map(cases)) for log in runs.values()):
        raise ValueError("incomplete set of partner replies")
    for case in cases:
        cid = case["id"]
        candidate = public[cid.split("/")[0]]
        if case["input"]["rules"] != candidate["revised_spec"]:
            raise ValueError("wrong policy revision")
        inputs = case["input"]["inputs"]
        reply = {}
        for k, run in runs.items():
            if run[cid]["model"].casefold() != MODELS[k][1].casefold():
                raise ValueError("model mismatch")
            payload = run[cid]["prediction"]
            reply[k] = payload if isinstance(payload, dict) else {}
        votes = [reply[k].get("accept") for k in ("review_gpt", "review_gemma")]
        gpt, gemma = [v if type(v) is bool else None for v in votes]
        clash = contradicts(candidate["valid_inputs"], inputs, case["assertion"][1])
        # A True value sends the item to the independent correction.
        routes = {
            "original": False,
            "always": True,
            "gpt": gpt is not True,
            "gemma": gemma is not True,
            "consensus": gpt is not True or gemma is not True,
            "conflict": clash,
            "gpt_checked": clash or gpt is not True,
            "consensus_checked": clash or gpt is not True or gemma is not True,
        }
        yield {
            **case,
            "votes": [gpt, gemma],
            "clash": clash,
            "routes": routes,
            "correction": reply["repair"].get("answer"),
            "tokens": {k: run[cid]["usage"] for k, run in runs.items()},
        }


def audit(directory):
    rows = list(decisions(directory))
    output = {}
    for mode in rows[0]["routes"]:
        metrics = Counter()
        group_gain = defaultdict(int)
        for row in rows:
            base = canonical(row["assertion"]) == canonical(row["oracle"])
            teacher = canonical(row["correction"]) == canonical(row["oracle"])
            route = row["routes"][mode]
            action = teacher if route else base
            metrics["n"] += 1
            metrics["correct"] += action
            metrics["fixed"] += not base and action
            metrics["lost"] += base and not action
            metrics["uses_correction"] += route
            group_gain[row["group"]] += int(action) - int(base)
            if route:
                u = row["tokens"]["repair"]
                metrics["selected_teacher_tokens"] += u["prompt_tokens"] + u["completion_tokens"]
        metrics["groups"] = len(group_gain)
        metrics["improved_groups"] = sum(v > 0 for v in group_gain.values())
        metrics["worse_groups"] = sum(v < 0 for v in group_gain.values())
        output[mode] = dict(metrics)
    return output


def selector_effect(public, scored):
    """Replay only a filter on issued assertions. It cannot manufacture new tests or outputs."""
    totals = Counter()
    for row in scored:
        fields = public[row["id"]]["valid_inputs"]
        keep = []
        for assertion in row["slots"]:
            if contradicts(fields, assertion["inputs"], assertion["claimed_requirement"]):
                totals["removed"] += 1
            else:
                keep.append(assertion)
        totals["detected"] += row["detected"]
        totals["faults"] += not row["correct"]
        totals["controls"] += row["correct"]
        totals["false_accusations"] += row["correct"] and row["accused"]
        totals["filtered_detected"] += any(s["status"] == "verified_witness" for s in keep)
        totals["filtered_false_accusations"] += row["correct"] and bool(keep)
    return dict(totals)


def legacy(directory):
    """Re-evaluate the step-216 sample and the separate transfer families on recorded rows."""
    results = {}
    for label, seed, count in (("original", 41621, 12), ("transfer", 581037, 8)):
        out = directory / label
        tasks = {t.id: t for _, t in generate_challenge(seed, count, transfer=label == "transfer")}
        public = {id_: t.materialize()[1] for id_, t in tasks.items()}
        if public != {r["id"]: r["problem"] for r in read(out / "problems.jsonl")}:
            raise ValueError("public tasks changed")
        results[label] = {}
        for policy in ("original", "change"):
            for arm in ("base", "adapter"):
                records = []
                for trial in (73, 193, 911):
                    rr = read(out / f"ledger-{arm}-{trial}-{policy}.jsonl")
                    if len(rr) != len(public) or {r["id"] for r in rr} != set(public):
                        raise ValueError("incomplete legacy predictions")
                    records.extend(rr)
                results[label][arm + "-" + policy] = selector_effect(public, records)
        literal = Counter()
        verdicts = {r["id"]: r for r in records}
        for case_id, problem in public.items():
            outcome = numeric_revision(problem)
            clean = verdicts[case_id]["correct"]
            literal["faults"] += not clean
            literal["controls"] += clean
            if outcome is None:
                literal["abstained"] += 1
                continue
            literal["program_calls"] += outcome["program_calls"]
            mismatch = outcome["first_mismatch"]
            if mismatch is not None:
                task = tasks[case_id]
                truth, _ = reference(task.family, task.revised_cutoff, mismatch["inputs"])
                if truth != mismatch["expected"] or mismatch["actual"] == truth:
                    raise ValueError("the numerical shortcut raised an unverified alarm")
            literal["detected"] += not clean and mismatch is not None
            literal["false_alarms"] += clean and mismatch is not None
        results[label]["numeric_change"] = dict(literal)
    return results


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("records", type=Path)
    cli.add_argument("--legacy", type=Path)
    args = cli.parse_args()
    answer = {"review": audit(args.records)}
    if args.legacy:
        answer["legacy"] = legacy(args.legacy)
    sys.stdout.write(json.dumps(answer, indent=2) + "\n")
