"""Learn service-capability entailment from labeled statements, independently of recovery actions."""

import argparse
import json
import random
from pathlib import Path

from .recovery_observer import facts, support

HYPOTHESES = (
    "The service can determine the definitive status of the earlier purchase.",
    "Using the same unexpired reference guarantees that repeating the request cannot create another effect.",
)
NEUTRAL = (
    "The order timed out.",
    "A response was lost.",
    "The purchase is pending.",
    "The current result is unknown.",
    "The reference is still live.",
    "The key has expired.",
    "Check if possible.",
    "A purchase was interrupted.",
    "A receipt was requested.",
    "The key expires after ten minutes.",
)


def examples(folder):
    training, validation = [], []
    for file in sorted(folder.glob("teacher-*.json")):
        doc = json.loads(file.read_text())
        target = (
            validation if file.stem.endswith("transaction-processing") else training
        )
        role = 0 if doc["topic"] == "status" else 1
        for row in doc["pairs"]:
            target.extend([(row["yes"], role, 1), (row["no"], role, 0)])
    for group, refs in enumerate(support()):
        training.extend((text, group // 2, int(group % 2 == 0)) for text in refs)
    training.extend((text, -1, 2) for text in NEUTRAL)
    if not validation:
        raise ValueError("missing reserved teacher families")
    train_texts = {s.lower().strip(". ") for s, _, _ in training}
    return training, [
        r for r in validation if r[0].lower().strip(". ") not in train_texts
    ]


def fit(base, folder, out):
    import torch
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, set_seed

    set_seed(8591)
    tol = AutoTokenizer.from_pretrained(base)
    raw = AutoModelForSequenceClassification.from_pretrained(base)
    model = get_peft_model(
        raw,
        LoraConfig(
            task_type=TaskType.SEQ_CLS,
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            target_modules=["query_proj", "value_proj"],
            modules_to_save=["classifier", "pooler"],
        ),
    ).to("cuda")
    training, validation = examples(folder)

    def pairs(rows):
        return [
            (sent, hyp, pol if role == i else 2)
            for sent, role, pol in rows
            for i, hyp in enumerate(HYPOTHESES)
        ]

    data = pairs(training)
    val = pairs(validation)

    def forward(batch):
        s, h, y = zip(*batch, strict=True)
        inputs = tol(
            list(s),
            list(h),
            padding=True,
            truncation=True,
            max_length=128,
            return_tensors="pt",
        ).to("cuda")
        return model(**inputs, labels=torch.tensor(y, device="cuda"))

    opt = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad), lr=0.00022
    )
    rng = random.Random(7991)
    best = (-1, -1)
    history = []
    for epoch in range(5):
        rng.shuffle(data)
        model.train()
        for start in range(0, len(data), 12):
            result = forward(data[start : start + 12])
            result.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
        model.eval()
        with torch.inference_mode():
            preds = [
                v
                for i in range(0, len(val), 16)
                for v in forward(val[i : i + 16]).logits.argmax(-1).tolist()
            ]
        right = [
            sum(p == y for p, (_, _, y) in zip(preds, val) if y == k) for k in range(3)
        ]
        totals = [sum(y == k for _, _, y in val) for k in range(3)]
        score = (min(n / m for n, m in zip(right, totals)), sum(right))
        history.append({"epoch": epoch + 1, "correct": right, "total": totals})
        if score > best:
            best = score
            model.save_pretrained(out / "reader-adapter")
        print(history[-1], flush=True)
    (out / "reader-training.json").write_text(
        json.dumps(
            {
                "train_statements": len(training),
                "validation_statements": len(validation),
                "history": history,
            },
            indent=2,
        )
    )


class EvidenceReader:
    def __init__(self, base, adapter, device="cpu"):
        import torch
        from peft import PeftModel
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(base)
        self.model = (
            PeftModel.from_pretrained(
                AutoModelForSequenceClassification.from_pretrained(base), adapter
            )
            .to(device)
            .eval()
        )
        self.device = device
        self.torch = torch
        self.cache = {}
        self.known = {
            s.rstrip(".").casefold(): (idx // 2, idx % 2 == 0)
            for idx, group in enumerate(support())
            for s in group
        }

    def observe(self, prompt):
        from .recovery_clock import clock_observation

        clauses = facts(prompt)
        if not clauses:
            raise ValueError("no contract observations found")
        missing = list(dict.fromkeys(s for s in clauses if s not in self.cache))
        if missing:
            entries = [(s, h) for s in missing for h in HYPOTHESES]
            inputs = self.tok(
                [s for s, h in entries],
                [h for s, h in entries],
                padding=True,
                truncation=True,
                max_length=128,
                return_tensors="pt",
            ).to(self.device)
            with self.torch.inference_mode():
                raw = self.model(**inputs).logits.float().softmax(-1).tolist()
            if len(self.cache) > 4096:
                self.cache.clear()
            for i, s in enumerate(missing):
                self.cache[s] = raw[i * 2 : i * 2 + 2]
        strengths = []
        for i in range(2):
            options = [self.cache[s][i] for s in clauses]
            best = max(options, key=lambda probs: abs(probs[1] - probs[0]))
            strengths.extend([best[1], best[0]])
        capabilities = [strengths[0] > strengths[1], strengths[2] > strengths[3]]
        known = [set(), set()]
        for clause in clauses:
            key = clause.rstrip(".").casefold()
            if key in self.known:
                role, value = self.known[key]
                known[role].add(value)
        for role, observations in enumerate(known):
            if len(observations) > 1:
                raise ValueError("conflicting explicit capability observations")
            if observations:
                capabilities[role] = next(iter(observations))
        return {
            "lookup": capabilities[0],
            "protected": capabilities[1],
            "clock": clock_observation(prompt),
            "strengths": strengths,
            "matched_training_statements": [bool(x) for x in known],
        }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("base", type=Path)
    cli.add_argument("folder", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    fit(args.base, args.folder, args.out)
