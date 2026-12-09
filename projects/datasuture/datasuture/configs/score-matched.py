"""Score the matched experiment's combined development and transfer predictions."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

from datasuture.dataset import load_bundle
from datasuture.evaluation import score
from datasuture.io import read_rows
from datasuture.transfer import cases, score_case


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--challenge", type=Path, required=True)
    parser.add_argument("--transfer-only", action="store_true")
    args = parser.parse_args()
    rows = list(read_rows(args.predictions))
    responses = {row["id"]: row["response"] for row in rows}
    results = []
    if not args.transfer_only:
        for bundle, split in ((args.pilot, "dev"), (args.challenge, "challenge")):
            tasks = [t for t in load_bundle(bundle) if t.pipeline.split == split]
            groups = sorted({t.group for t in tasks})[:3]
            selected = [t for t in tasks if t.group in groups]
            with ThreadPoolExecutor(max_workers=4) as pool:
                scored = list(pool.map(lambda t: score(t, responses[t.id]), selected))
            for item in scored:
                results.append(dict(item, split=split))
    for case in cases():
        domain, name, _, status = case
        identifier = f"{domain}-{name}"
        results.append({"id": identifier, "split": "transfer", "expected_status": status,
                        "success": score_case(case, responses[identifier])})
    if len(results) != len(rows) or len(responses) != len(rows):
        raise ValueError("unexpected prediction count or duplicate identifiers")
    totals = Counter((r["split"], r["expected_status"]) for r in results)
    wins = Counter((r["split"], r["expected_status"]) for r in results if r["success"])
    summary = {f"{s}/{action}": [wins[s, action], n] for (s, action), n in totals.items()}
    print(json.dumps({"summary": summary, "cases": results}, indent=2))


if __name__ == "__main__":
    main()
