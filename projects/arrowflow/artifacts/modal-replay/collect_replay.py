"""Collect a previously submitted call from a new Modal client."""

import argparse
import json
import os
import tempfile
from pathlib import Path

import modal


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ticket", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh output path")
    call = modal.FunctionCall.from_id(args.ticket.read_text().strip())
    result = call.get()
    if result["call"] != call.object_id:
        raise ValueError("Result belongs to a different call")
    with tempfile.NamedTemporaryFile(
        mode="w", dir=args.output.parent, delete=False
    ) as f:
        try:
            json.dump(result, f, indent=2)
            f.flush()
            os.link(f.name, args.output)
        finally:
            os.unlink(f.name)
    print(call.object_id, list(result["arms"]), flush=True)


if __name__ == "__main__":
    main()
