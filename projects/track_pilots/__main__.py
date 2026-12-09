"""Generate paired development fixtures and score JSON predictions against their oracles."""

import argparse
import base64
import json
from pathlib import Path

from . import counterproof, effectledger, looptutor, rewind, visualdelta
from .cases import canonical

TASKS = {
    "ft-gpt-oss": counterproof,
    "ft-gemma": effectledger,
    "ft-inkling": looptutor,
    "ft-meta": visualdelta,
    "ft-nemotron": rewind,
}


def generate(track, start, count, out, mode, relational=False):
    if relational and track != "ft-gpt-oss":
        raise ValueError("relational claims apply to ft-gpt-oss")
    if start < 0 or count < 1:
        raise ValueError("choose a nonnegative start and a positive world count")
    out.mkdir(parents=True, exist_ok=False)
    with (
        (out / "prompts.jsonl").open("w") as prompts,
        (out / "oracle.jsonl").open("w") as keys,
    ):
        for world in range(start, start + count):
            task = TASKS[track]
            cases = (
                task.cases(world, out / "images")
                if task is visualdelta
                else task.cases(world)
            )
            if relational:
                cases = counterproof.relational_cases(world)
            for case in cases:
                content = case.prompt
                if case.images:
                    content = [
                        {
                            "type": "image",
                            "base64": base64.b64encode(
                                (out / path).read_bytes()
                            ).decode(),
                        }
                        for path in case.images
                    ]
                    content.append({"type": "text", "text": case.prompt})
                messages = [{"role": "user", "content": content}]
                if mode == "sft":
                    answer = canonical(case.answers[0])
                    target = (
                        [{"type": "text", "text": answer}] if case.images else answer
                    )
                    messages.append({"role": "assistant", "content": target})
                print(canonical({"id": case.id, "messages": messages}), file=prompts)
                print(
                    canonical(
                        {"id": case.id, "group": case.group, "answers": case.answers}
                    ),
                    file=keys,
                )


def indexed(path):
    rows = {}
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            if row["id"] in rows:
                raise ValueError("duplicate record ID")
            rows[row["id"]] = row
    return rows


def score(oracle, predictions):
    keys, observed = indexed(oracle), indexed(predictions)
    if not keys or observed.keys() - keys.keys():
        raise ValueError("empty oracle or unexpected prediction IDs")
    correct, groups = 0, {}
    for task_id, reference in keys.items():
        prediction = observed.get(task_id, {}).get("answer")
        passed = canonical(prediction) in {canonical(a) for a in reference["answers"]}
        correct += passed
        groups.setdefault(reference["group"], []).append(passed)
    return {
        "correct": correct,
        "total": len(keys),
        "missing": len(keys.keys() - observed.keys()),
        "groups_correct": sum(all(result) for result in groups.values()),
        "groups": len(groups),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    build = commands.add_parser(
        "generate", help="Use disjoint world ranges for pilot SFT and evaluation."
    )
    build.add_argument("track", choices=TASKS)
    build.add_argument("output", type=Path)
    build.add_argument("--worlds", type=int, default=8)
    build.add_argument("--start", type=int, default=0)
    build.add_argument("--mode", choices=["eval", "sft"], default="eval")
    build.add_argument(
        "--relational",
        action="store_true",
        help="Use the two-input GPT-OSS claim family.",
    )
    measure = commands.add_parser(
        "score", help="Predictions are JSONL records with id and parsed answer."
    )
    measure.add_argument("oracle", type=Path)
    measure.add_argument("predictions", type=Path)
    args = parser.parse_args()
    if args.action == "score":
        print(canonical(score(args.oracle, args.predictions)))
    else:
        generate(
            args.track, args.start, args.worlds, args.output, args.mode, args.relational
        )


if __name__ == "__main__":
    main()
