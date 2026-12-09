"""A fixed, narrow arithmetic retention probe scored outside the SQL benchmark."""
import argparse
import json
from pathlib import Path
import re
from random import Random

from .io import read_rows, write_rows


def cases():
    rng = Random(589701)
    for i in range(30):
        a, b, c = rng.randrange(12, 99), rng.randrange(3, 24), rng.randrange(7, 37)
        problems = [(f"{a} * {b} - {c}", a*b-c),
                    (f"({a} - {b}) * {c}", (a-b)*c),
                    (f"{a} + {b} * {c}", a+b*c)]
        expr, answer = problems[i % 3]
        yield {"id": f"arith-{i}", "messages": [
            {"role": "system", "content": "Return only the integer answer, without explanation."},
            {"role": "user", "content": f"Calculate {expr}."},
        ]}, answer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prompts", "evaluate"))
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    if args.action == "prompts":
        write_rows(args.path, (p for p, _ in cases()))
        return
    rows = list(read_rows(args.path))
    answers = {p["id"]: a for p, a in cases()}
    if len(rows) != len(answers) or {r["id"] for r in rows} != answers.keys():
        raise ValueError("arithmetic predictions do not match the frozen cases")
    valid = correct = 0
    for row in rows:
        value = row["response"].strip()
        if re.fullmatch(r"-?[0-9]{1,12}", value):
            valid += 1
            correct += int(value) == answers[row["id"]]
    print(json.dumps({"correct": correct, "valid": valid, "total": len(rows)}))


if __name__ == "__main__":
    main()
