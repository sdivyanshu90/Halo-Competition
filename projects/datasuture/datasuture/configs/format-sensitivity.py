"""Secondary diagnostic: tolerate a single Markdown fence and JSON string line breaks."""
import argparse
import json
from pathlib import Path
import re

from datasuture.io import read_rows, write_rows


def unique_fields(pairs):
    if len({key for key, _ in pairs}) != len(pairs):
        raise ValueError("duplicate field")
    return dict(pairs)


def normalize(row):
    text = row["response"].strip()
    fenced = re.fullmatch(r"```(?:json)?\s*\n(.*?)\n```", text, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        text = fenced[1]
    try:
        value = json.loads(text, strict=False, object_pairs_hook=unique_fields)
    except (ValueError, RecursionError):
        return row
    return {**row, "response": value}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    write_rows(args.destination, (normalize(row) for row in read_rows(args.source)))
