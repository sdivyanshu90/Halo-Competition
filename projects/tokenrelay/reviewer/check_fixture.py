"""Check the reviewer's development fixture against the pinned native tokenizer."""

import argparse
import hashlib
import json
from pathlib import Path

from tokenizers import Tokenizer


def verify(path):
    fixture = json.loads(Path(__file__).with_name("fixture.json").read_text())
    if hashlib.sha256(path.read_bytes()).hexdigest() != fixture["tokenizer_sha256"]:
        raise ValueError("Tokenizer hash differs from the fixture revision")
    tokenizer = Tokenizer.from_file(str(path))
    for index, (text, ids) in enumerate(
        zip(fixture["texts"], fixture["expected"], strict=True)
    ):
        observed = tokenizer.encode(text, add_special_tokens=False).ids
        if ids != observed:
            raise ValueError(
                f"Token IDs differ at fixture row {index}: {ids} versus {observed}"
            )
    change = fixture["change"]
    replacement = tokenizer.encode(" or", add_special_tokens=False).ids
    if (
        replacement != [change["id"]]
        or fixture["expected"][change["row"]][change["position"]] == change["id"]
    ):
        raise ValueError("Negative control must change exactly one valid token ID")
    print(f"{len(fixture['texts'])} native encodings and the substitution ID verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokenizer_json", type=Path)
    verify(parser.parse_args().tokenizer_json)
