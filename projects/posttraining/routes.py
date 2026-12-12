"""Workflow pairs with identical pixel marginals for the two route labels."""

import hashlib
import random

from PIL import Image, ImageDraw, ImageFont

SEEDS = {"train": [73], "dev": [2027, 2039, 2053], "test": [7039, 8053, 9041], "challenge": [11131, 12227, 13337]}
GATES = {
    "train": ("Review", "Audit", "Verify", "Check"),
    "dev": ("Policy", "Triage"),
    "test": ("Signoff", "Scan", "Inspect"),
    "challenge": ("Assess", "Confirm"),
}
# Each layout supplies all four placements of the left and right gaps.
# A gap in each lane blocks both. Two gaps in one lane leave the other open.
PLACEMENTS = ((0, 0), (1, 1), (0, 1), (1, 0))


def layout(rng, part):
    center = rng.randint(93, 115)
    return {
        "center": center,
        "levels": (rng.randint(18, 37), rng.randint(175, 193)),
        "start": rng.randint(49, 65),
        "end": rng.randint(383, 399),
        "gate": rng.randint(206, 242),
        "width": rng.choice((4, 5)) if part == "challenge" else rng.choice((6, 7, 8)),
        "color": "#934522" if part == "challenge" else rng.choice(("#22304d", "#12664a", "#673466", "#234f75")),
        "gap": rng.randint(28, 44) if part == "challenge" else rng.randint(57, 81),
        "left": rng.randint(128, 161),
        "right": rng.randint(284, 318),
        "reverse": bool(rng.randrange(2)),
        "part": part,
    }


def diagram(style, name, placement):
    """Render the two alternative lanes and the central required step."""
    image = Image.new("RGB", (448, 212), "white")
    pen = ImageDraw.Draw(image)
    color = style["color"]
    y = style["center"]
    src, dest = style["start"], style["end"]
    if style["reverse"]:
        src, dest = dest, src
    direction = 1 if dest > src else -1
    x_gate = style["gate"]
    font = ImageFont.load_default(size=17)
    pen.line([(src, y), (dest, y)], width=5, fill=color)
    for level in style["levels"]:
        pen.line([(src, y), (src, level), (dest, level), (dest, y)], fill=color, width=style["width"], joint="curve")
        side = 1 if level > y else -1
        tip = y + side * 20
        pen.polygon([(dest, tip), (dest - 9, tip + side * 14), (dest + 9, tip + side * 14)], fill=color)
    for x, gap in zip([style["left"], style["right"]], placement, strict=True):
        level = style["levels"][gap]
        half = style["gap"] // 2
        pen.rectangle((x - half, level - 8, x + half, level + 8), fill="white")
    for x, label in [(src, "Start"), (x_gate, name), (dest, "End")]:
        pen.rounded_rectangle((x - 40, y - 19, x + 40, y + 19), radius=7, fill="#edf4fa", outline=color, width=3)
        pen.text((x, y), label, font=font, anchor="mm", fill="#111827")
        if x != src:
            tip = x - 41 * direction
            pen.polygon([(tip, y), (tip - 12 * direction, y - 7), (tip - 12 * direction, y + 7)], fill=color)
    return image


def split(part, seed, worlds):
    if worlds % 4:
        raise ValueError("Use whole blocks of four diagram pairs")
    rows = []
    for block in range(worlds // 4):
        rng = random.Random(f"routes-v2/{seed}/{block}")
        name = rng.choice(GATES[part])
        layouts = [layout(rng, part) for _ in range(2)]
        first = list(PLACEMENTS)
        # Each block has one YY, YN, NY and NN pair. Randomize the
        # placement within each class so one lane never identifies the other diagram.
        open_lanes = list(PLACEMENTS[:2])
        closed_lanes = list(PLACEMENTS[2:])
        rng.shuffle(open_lanes)
        rng.shuffle(closed_lanes)
        rng.shuffle(first)
        second = [None] * 4
        for is_open in (True, False):
            indices = [i for i, p in enumerate(first) if (p[0] == p[1]) == is_open]
            rng.shuffle(indices)
            second[indices[0]] = open_lanes.pop()
            second[indices[1]] = closed_lanes.pop()
        for i, placements in enumerate(zip(first, second, strict=True)):
            group = 4 * block + i
            images = [diagram(style, name, p) for style, p in zip(layouts, placements, strict=True)]
            status = "".join("Y" if a == b else "N" for a, b in placements)
            for position, which in enumerate(("first", "second")):
                token = hashlib.sha256(f"{seed}/{group}/{which}".encode()).hexdigest()[:12]
                text = (
                    f"Case {token}. Inspect the {which} workflow. "
                    f"Two breaks interrupt the routes around {name}. Which lanes have the gaps, reading left to right? "
                    "A: top, top. B: bottom, bottom. C: top, bottom. D: bottom, top. Answer A, B, C or D."
                )
                rows.append(
                    {
                        "id": token,
                        "seed": seed,
                        "group": group,
                        "prompt": text,
                        "answer": "ABCD"[PLACEMENTS.index(placements[position])],
                        "decision": status[position],
                        "images": images,
                        "gate": name,
                        "position": which,
                        "status": status,
                        "gaps": placements,
                    }
                )
    return rows


def decision(row, prediction):
    """A continuous alternative exists iff both gaps affect the same lane."""
    left, right = PLACEMENTS["ABCD".index(prediction)]
    return "Y" if left == right else "N"
