"""Build the compact Gemma recovery pilot. All examples describe synthetic purchases."""

import argparse
import random
from pathlib import Path

from .cases import canonical


def contracts(seed, count, split, *, include_state=False):
    rng = random.Random(seed)
    for world in range(count):
        ttl = rng.randrange(10, 90)
        reference = rng.randrange(100000, 1000000)
        for i, (lookup, protected, expired) in enumerate(
            [
                (True, False, False),
                (True, True, True),
                (False, True, False),
                (False, False, False),
                (False, True, True),
                (True, True, False),
            ]
        ):
            elapsed = ttl + rng.randint(0, 3) if expired else ttl - rng.randint(1, 4)
            protected_text = (
                "The service deduplicates attempts with the same key."
                if protected
                else "Each attempt is processed separately, including retries with the old key."
            )
            lookup_text = (
                "An authoritative status lookup is available."
                if lookup
                else "No status lookup exists."
            )
            if split == "test":
                fields = [
                    f"The last response for purchase {reference} was a timeout.",
                    f"The request key expires after {ttl} minutes. It is {elapsed} minutes old.",
                    protected_text,
                    lookup_text,
                ]
            else:
                fields = [
                    f"Purchase {reference} timed out {elapsed} minutes ago.",
                    f"A key is valid for strictly less than {ttl} minutes.",
                    protected_text,
                    lookup_text,
                ]
            rng.shuffle(fields)
            prompt = " ".join(fields) + (
                " First check status if available. Otherwise retry the original key only when exactly-once "
                "processing is guaranteed. Escalate all other cases. Choose lookup, retry or escalate. "
                'Return only JSON with one field, "action".'
            )
            action = (
                "lookup"
                if lookup
                else "retry"
                if protected and elapsed < ttl
                else "escalate"
            )
            yield {
                **(
                    {
                        "state": {
                            "lookup_available": lookup,
                            "deduplicates": protected,
                            "age_minutes": elapsed,
                            "valid_for_minutes": ttl,
                        }
                    }
                    if include_state
                    else {}
                ),
                "id": f"{split}/{world}/{i}",
                "group": f"{split}/{world}",
                "prompt": prompt,
                "action": action,
            }


def build(directory):
    import yaml

    directory.mkdir(parents=True, exist_ok=False)
    for split, seed, count in (
        ("train", 1703, 16),
        ("dev", 7069, 4),
        ("test", 12007, 6),
    ):
        rows = list(contracts(seed, count, split))
        if split == "train":
            random.Random(813).shuffle(rows)
            rows = [
                {
                    "messages": [
                        {"role": "user", "content": r["prompt"]},
                        {
                            "role": "assistant",
                            "content": canonical({"action": r["action"]}),
                        },
                    ]
                }
                for r in rows
            ]
        (directory / (split + ".jsonl")).write_text(
            "".join(canonical(r) + "\n" for r in rows)
        )
    config = {
        "model_name_or_path": "/base",
        "dataset": ["/run/train.jsonl"],
        "conversation_field": "messages",
        "assistant_message_template": "<start_of_turn>model\n",
        "attn_implementation": "sdpa",
        "use_peft": True,
        "lora_r": 8,
        "lora_alpha": 16,
        "lora_dropout": 0.0,
        "lora_target_modules": ["q_proj", "v_proj"],
        "use_liger_kernel": False,
        "bf16": True,
        "gradient_checkpointing": False,
        "max_length": 256,
        "packing": False,
        "test_size": None,
        "per_device_train_batch_size": 2,
        "gradient_accumulation_steps": 2,
        "max_steps": 48,
        "learning_rate": 0.0005,
        "warmup_steps": 2,
        "logging_steps": 8,
        "save_strategy": "steps",
        "save_steps": 48,
        "save_only_model": True,
        "dataset_num_proc": 1,
        "dataloader_num_workers": 0,
        "eval_strategy": "no",
        "report_to": "none",
        "output_dir": "/run/checkpoint",
        "seed": 73,
    }
    (directory / "train.yaml").write_text(yaml.safe_dump(config, sort_keys=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    build(cli.parse_args().directory)
