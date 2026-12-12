"""Rebuild the step-216 review sample from its original predictions, without API calls."""

import argparse
import json
import shutil
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

from . import partner_audit, partner_report, transfer
from .probe_benchmark import evaluate


def routing(directory):
    decisions = list(partner_report.decisions(directory))
    if len(decisions) != 45 or len({x["group"] for x in decisions}) != 24:
        raise ValueError("incomplete audit")
    by_family = defaultdict(lambda: defaultdict(Counter))
    api = defaultdict(Counter)
    overlap = Counter()
    for item in decisions:
        family = item["group"].split("/")[0]
        oracle = item["oracle"]
        for name, usage in item["tokens"].items():
            api[name].update(
                requests=1, prompt_tokens=usage["prompt_tokens"], completion_tokens=usage["completion_tokens"]
            )
            if usage["cost"] is not None:
                api[name].update(nanodollars=round(1e9 * usage["cost"]))
        # No answers are sent during this replay. Verify the shape of the recorded request.
        for name in partner_audit.MODELS:
            content = json.loads(partner_audit.input_for(item, name)[1]["content"])
            expected = {"rules", "inputs", "output_type"}
            if name != "repair":
                expected.add("assertion")
            if set(content) != expected:
                raise ValueError("unexpected fields in provider request")
        if item["votes"] == [True, True] and item["assertion"] != oracle:
            overlap["false_acceptances"] += 1
            overlap["caught_by_guard"] += item["clash"]
            overlap["fixed_by_guard_and_correction"] += item["clash"] and item["correction"] == oracle
        for rule, route in item["routes"].items():
            good = item["assertion"] == oracle
            new = item["correction"] == oracle if route else good
            by_family[family][rule].update(
                total=1, correct=new, fixed=new and not good, lost=good and not new, selected=route
            )
    return {"review": partner_report.audit(directory), "by_family": by_family, "overlap": overlap, "requests": api}


def verify(artifacts, *, include_transfer=False):
    result = routing(artifacts / "partner-audit")
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "paired"
        transfer.prepare(out)
        suite = out / "original"
        frozen = artifacts / "anonymous-replay" / "adapter" / "predictions-73.jsonl"
        ledger = out / "source.jsonl"
        evaluate(
            SimpleNamespace(
                bundle=suite,
                plan=suite / "original.jsonl",
                predictions=frozen,
                details=ledger,
                split="challenge",
                features=True,
                ensure_change=False,
            )
        )
        selection = partner_audit.prepare(suite / "problems.jsonl", ledger)
        if selection != partner_audit.read(artifacts / "partner-audit" / "cases.jsonl"):
            raise ValueError("the 45 assertions differ from the original selection")
        result["confirmed_source_rows"] = len(selection)
        if include_transfer:
            for arm in ("base", "adapter"):
                for seed in transfer.SEEDS:
                    name = f"{arm}-{seed}.jsonl"
                    shutil.copyfile(artifacts / "contracts" / "legacy" / name, out / name)
            transfer.score(out)
            result["legacy"] = partner_report.legacy(out)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    cli.add_argument("--include-transfer", action="store_true")
    args = cli.parse_args()
    sys.stdout.write(json.dumps(verify(args.artifacts, include_transfer=args.include_transfer), indent=2) + "\n")
