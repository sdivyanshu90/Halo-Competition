"""Choose a legal recovery action by Gemma likelihood, with an expiry-only execution guard."""

import argparse
import json
import sys
from pathlib import Path

from .cases import canonical
from .recovery_clock import clock_observation, with_clock
from .recovery_ordinals import normalize

ACTIONS = ("lookup", "retry", "escalate")


def choose(scores, status):
    if set(scores) != set(ACTIONS):
        raise ValueError("every legal action needs a model score")
    legal = [a for a in ACTIONS if not (a == "retry" and status == "expired")]
    return max(legal, key=scores.__getitem__)


class Policy:
    def __init__(self, base, adapter, representation):
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(base)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = AutoModelForCausalLM.from_pretrained(
            base,
            dtype=torch.bfloat16 if device == "cuda" else torch.float32,
            attn_implementation="sdpa",
        ).to(device)
        self.model = PeftModel.from_pretrained(model, adapter).eval()
        self.representation = representation
        # Each sequence represents one entire legal assistant turn, including its terminator.
        self.answers = [
            self.tokenizer.encode(
                canonical({"action": action}) + "<end_of_turn>",
                add_special_tokens=False,
            )
            for action in ACTIONS
        ]

    def evaluate(self, prompt):
        import torch

        tok = self.tokenizer
        text = (
            with_clock(prompt)
            if self.representation == "clock"
            else normalize(prompt)
            if self.representation == "ordinal"
            else prompt
        )
        chat = tok.apply_chat_template(
            [{"role": "user", "content": text}],
            tokenize=False,
            add_generation_prompt=True,
        )
        prefix = tok.encode(chat, add_special_tokens=False)
        width = max(map(len, self.answers))
        ids = torch.tensor(
            [prefix + a + [tok.pad_token_id] * (width - len(a)) for a in self.answers],
            device=self.model.device,
        )
        mask = torch.tensor(
            [
                [1] * (len(prefix) + len(a)) + [0] * (width - len(a))
                for a in self.answers
            ],
            device=self.model.device,
        )
        with torch.inference_mode():
            # The final prompt token predicts the first answer token.
            logits = (
                self.model(
                    input_ids=ids,
                    attention_mask=mask,
                    use_cache=False,
                    logits_to_keep=width + 1,
                )
                .logits[:, :width]
                .float()
            )
            all_scores = (
                logits.log_softmax(dim=-1)
                .gather(-1, ids[:, len(prefix) :, None])
                .squeeze(-1)
            )
            totals = (all_scores * mask[:, len(prefix) :]).sum(-1).tolist()
        scores = dict(zip(ACTIONS, totals, strict=True))
        status = clock_observation(prompt)
        return {
            "action": choose(scores, status),
            "unmasked": choose(scores, None),
            "clock": status,
            "log_likelihood": scores,
        }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--base", required=True)
    cli.add_argument("--adapter", required=True)
    cli.add_argument(
        "--representation", choices=("raw", "ordinal", "clock"), required=True
    )
    cli.add_argument("--split", type=Path)
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    if bool(args.split) != bool(args.output):
        cli.error("supply both --split and --output for evaluation")
    policy = Policy(args.base, args.adapter, args.representation)
    if args.split:
        with args.split.open() as rows, args.output.open("x") as out:
            for row in map(json.loads, rows):
                result = policy.evaluate(row["prompt"])
                print(
                    json.dumps(
                        {
                            "id": row["id"],
                            "group": row["group"],
                            "target": row["action"],
                            **result,
                        }
                    ),
                    file=out,
                    flush=True,
                )
    else:
        result = policy.evaluate(sys.stdin.read())
        print(canonical({"action": result["action"]}))
