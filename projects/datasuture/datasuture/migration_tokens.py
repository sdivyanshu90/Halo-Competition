"""Check rendering, assistant boundaries and tokenizer sensitivity using only pinned public assets."""

import argparse
import hashlib
import json
from pathlib import Path

import transformers
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

from .migration_run import MODEL, REVISION
from .migrations import demonstrations, evaluation, training


def compare(rows, tokenizers, train):
    lengths = []
    label_lengths = []
    changed = 0
    changed_text = 0
    incompatible = 0
    fingerprints = [hashlib.sha256() for _ in tokenizers]
    for messages in rows:
        rendered = []
        tokens = []
        for tokenizer, h in zip(tokenizers, fingerprints, strict=True):
            text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=not train)
            ids = tokenizer(text, add_special_tokens=False)["input_ids"]
            rendered.append(text)
            tokens.append(ids)
            h.update((json.dumps(ids, separators=(",", ":")) + "\n").encode())
        changed_text += len(set(rendered)) > 1
        changed += tokens[0] != tokens[1]
        lengths.append(len(tokens[0]))
        if train:
            prefix = tokenizers[0].apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True)
            prefix_ids = tokenizers[0](prefix, add_special_tokens=False)["input_ids"]
            labels = tokens[0][len(prefix_ids) :]
            answer = tokenizers[0].decode(labels, skip_special_tokens=True)
            label_lengths.append(len(labels))
            incompatible += (
                tokens[0][: len(prefix_ids)] != prefix_ids
                or answer.strip() != messages[-1]["content"].strip()
                or not prefix.rstrip().endswith("[/INST]")
                or len(tokens[0]) > 1280
            )
        else:
            incompatible += not rendered[0].rstrip().endswith("[/INST]")
    report = {
        "rows": len(lengths),
        "max_tokens": max(lengths),
        "min_tokens": min(lengths),
        "changed_strings": changed_text,
        "changed_sequences": changed,
        "invalid_boundaries_or_overflow": incompatible,
        "default_sha256": fingerprints[0].hexdigest(),
        "regex_option_sha256": fingerprints[1].hexdigest(),
    }
    if label_lengths:
        report["shortest_completion"] = min(label_lengths)
        report["longest_completion"] = max(label_lengths)
    return report


def main(output):
    folder = snapshot_download(
        MODEL, revision=REVISION, token=False, allow_patterns=["*.json", "*.jinja", "*.txt", "*.model"]
    )
    base = AutoTokenizer.from_pretrained(folder)
    changed = AutoTokenizer.from_pretrained(folder, fix_mistral_regex=True)
    tok = (base, changed)
    result = {
        "transformers": transformers.__version__,
        "model": MODEL,
        "revision": REVISION,
        "class": type(base).__name__,
        "tokenizer_json_sha256": hashlib.sha256((Path(folder) / "tokenizer.json").read_bytes()).hexdigest(),
    }
    for n in (256, 384):
        train = training(n, mixed=True, propose=True, varied=True, enriched=n == 384)
        result["train_" + str(n)] = compare((r["messages"] for r in train), tok, True)
    demos = demonstrations()
    for label, split, n, seeds in [
        ("audit", "audit", 8, None),
        ("release", "release", 8, None),
        ("witness", "handover", 4, [125129, 128131, 133153]),
    ]:
        cases = evaluation(split, n, mixed=True, propose=True, seeds=seeds)
        for count, prefix in [(0, []), (3, demos)]:
            rows = ([*prefix, {"role": "user", "content": case["prompt"]}] for case in cases)
            result[f"{label}_{count}"] = compare(rows, tok, False)
    output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("output", type=Path)
    main(cli.parse_args().output)
