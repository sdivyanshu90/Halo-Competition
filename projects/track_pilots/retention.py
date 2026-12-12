"""An independently authored multiple-choice regression screen for a frozen adapter."""

import contextlib
import json
import math
import random

LABELS = "ABCD"
FACTS = (
    ("What is frozen water called?", "ice", "steam", "salt", "rain"),
    ("Which planet is closest to the Sun?", "Mercury", "Mars", "Earth", "Venus"),
    ("Where is the city of Madrid?", "Spain", "Portugal", "Italy", "Greece"),
    ("Which organ pumps blood?", "heart", "lung", "liver", "kidney"),
    ("What is the capital of Kenya?", "Nairobi", "Dakar", "Lagos", "Accra"),
    ("How many sides does a hexagon have?", "six", "five", "eight", "seven"),
    ("Which of these is a mammal?", "whale", "salmon", "frog", "snake"),
    (
        "Where does photosynthesis mainly occur in plants?",
        "leaves",
        "roots",
        "seeds",
        "fruit",
    ),
    ("What is the plural of mouse?", "mice", "mouses", "mouse", "moose"),
    ("Which metal has chemical symbol Au?", "gold", "silver", "copper", "zinc"),
    (
        "Who wrote Pride and Prejudice?",
        "Jane Austen",
        "Virginia Woolf",
        "Mark Twain",
        "Mary Shelley",
    ),
    (
        "Which language was the Iliad originally composed in?",
        "Greek",
        "Latin",
        "Italian",
        "English",
    ),
    (
        "Which instrument measures air pressure?",
        "barometer",
        "thermometer",
        "odometer",
        "compass",
    ),
    (
        "Which continent contains Peru?",
        "South America",
        "North America",
        "Europe",
        "Africa",
    ),
    ("How many minutes are in an hour?", "60", "100", "24", "30"),
    (
        "Which color results from mixing blue and yellow paint?",
        "green",
        "orange",
        "red",
        "purple",
    ),
)
TOOLS = (
    (
        "Find a meeting at 14:00",
        "calendar.find",
        "calendar.delete",
        "tasks.list",
        "mail.send",
    ),
    (
        "Add a reminder for tomorrow",
        "reminder.create",
        "weather.get",
        "calendar.search",
        "reminder.remove",
    ),
    (
        "Read the text of notes.txt",
        "file.read",
        "file.move",
        "folder.list",
        "file.write",
    ),
    (
        "Convert 10 miles to kilometers",
        "units.convert",
        "map.search",
        "route.plan",
        "currency.quote",
    ),
    (
        "Check the forecast for Oslo",
        "weather.forecast",
        "travel.book",
        "map.route",
        "timezone.now",
    ),
    (
        "Find the email titled Budget",
        "mail.search",
        "mail.send",
        "drive.search",
        "contact.find",
    ),
    (
        "Save the supplied text as a draft",
        "mail.draft",
        "mail.send",
        "mail.delete",
        "mail.search",
    ),
    (
        "Set the volume to 30 percent",
        "audio.set_volume",
        "audio.play",
        "device.status",
        "audio.pause",
    ),
    (
        "Count all records in the table",
        "table.count",
        "table.drop",
        "table.insert",
        "table.sort",
    ),
    (
        "Look up the city for a postal code",
        "postcode.lookup",
        "order.list",
        "address.change",
        "parcel.track",
    ),
    (
        "Get a train timetable",
        "rail.schedule",
        "rail.book",
        "flight.lookup",
        "route.walk",
    ),
    (
        "List the current running tasks",
        "task.list",
        "task.start",
        "task.stop",
        "job.create",
    ),
    (
        "Translate a sentence into French",
        "text.translate",
        "text.summarize",
        "speech.read",
        "text.spellcheck",
    ),
    (
        "Find the definition of orbit",
        "dictionary.define",
        "dictionary.synonyms",
        "wiki.edit",
        "text.translate",
    ),
    (
        "Read the status of an existing ticket",
        "ticket.get",
        "ticket.close",
        "ticket.create",
        "mail.read",
    ),
    (
        "List the names in this folder",
        "folder.list",
        "folder.create",
        "file.read",
        "storage.stats",
    ),
)


def items():
    rng = random.Random(429603)
    math_rows, follow_rows = [], []
    for i in range(16):
        a, b = rng.randint(13, 37), rng.randint(2, 8)
        op, result = [
            ("+", a + b),
            ("minus", a - b),
            ("times", a * b),
            ("plus twice", a + 2 * b),
        ][i % 4]
        math_rows.append((f"What is {a} {op} {b}?", *(str(result + d) for d in (0, 1, -2, 4))))
        colors = rng.sample(["red", "blue", "silver", "green", "purple", "black", "orange", "yellow"], 4)
        idx = i % 4
        question = (
            f"Select only the {('first', 'second', 'third', 'fourth')[idx]} word of this list: {', '.join(colors)}."
        )
        follow_rows.append((question, colors[idx], *(v for j, v in enumerate(colors) if j != idx)))
    for category, rows in (
        ("instructions", follow_rows),
        ("math", math_rows),
        ("facts", FACTS),
        ("tool_selection", TOOLS),
    ):
        order = list(LABELS * 4)
        rng.shuffle(order)
        for (question, right, *others), answer in zip(rows, order, strict=True):
            rng.shuffle(others)
            others.insert(LABELS.index(answer), right)
            if category == "tool_selection":
                question = f"Choose a tool to do this: {question}."
            prompt = question + "\n" + "\n".join(f"{k}. {v}" for k, v in zip(LABELS, others, strict=True))
            yield {
                "group": category,
                "prompt": prompt + "\nAnswer with the letter only.",
                "answer": answer,
            }


def prefix_and_options(tokenizer, prompt):
    variants = []
    for label in LABELS:
        messages = [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": label},
        ]
        # Some composite checkpoints keep the chat template on the image processor.
        if getattr(tokenizer, "chat_template", None):
            text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        else:
            text = prompt + "\nAnswer: " + label
        variants.append(tokenizer.encode(text, add_special_tokens=False))
    for j, ids in enumerate(zip(*variants, strict=False)):
        if len(set(ids)) == 4:
            if any(seq[:j] != variants[0][:j] for seq in variants):
                raise ValueError("answer choices changed the shared prefix")
            return variants[0][:j], list(ids)
    raise ValueError("four answer tokens are required")


def run(model, processor, output):
    import torch  # noqa: PLC0415 - questions are usable on CPU without the training stack

    tok = getattr(processor, "tokenizer", processor)
    rows = list(items())
    model.eval()
    device = next(model.parameters()).device
    for arm in ("base", "adapter"):
        cm = model.disable_adapter() if arm == "base" else contextlib.nullcontext()
        with cm, torch.inference_mode():
            for r in rows:
                prefix, ids = prefix_and_options(tok, r["prompt"])
                x = torch.tensor([prefix], device=device)
                scores = model(input_ids=x, attention_mask=torch.ones_like(x), use_cache=False).logits[0, -1, ids]
                logits = scores.float().cpu().tolist()
                if not all(math.isfinite(s) for s in logits):
                    raise ValueError("nonfinite general score")
                r[arm] = LABELS[max(range(4), key=logits.__getitem__)]
                r[arm + "_logits"] = logits
    result = {
        "template": "chat" if getattr(tok, "chat_template", None) else "plain",
        "questions": rows,
    }
    output.write_text(json.dumps(result, indent=2) + "\n")
