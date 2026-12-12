"""Directed process maps. The learner sees raster crops between adjacent nodes."""

import hashlib
import math
import random
from collections import deque

from draft import stroke
from PIL import Image, ImageDraw, ImageFont

SEEDS = {
    "train": [73],
    "dev": [2087, 3089, 4091],
    "test": [70297, 80537, 90971],
    "field": [8587, 8699, 8719],
    "challenge": [116147, 127157, 137177],
}
SEEDS["paired"] = SEEDS["test"] + SEEDS["challenge"]
FORWARD, REVERSE, BOTH, ABSENT = "ABCD"
INVERT = dict(zip("ABCD", "BACD", strict=True))
INK = {
    "train": ("#273c56", "#344c2e", "#522b4d", "#5e481d", "#22474d"),
    "dev": ("#243b80", "#921c3d"),
    "test": ("#773900", "#084a36", "#584f96"),
    "field": ("#384c5f", "#4d2431"),
    "challenge": ("#c6f1ee", "#f4dab3"),
}
PROMPT = (
    "Inspect this workflow connector. Which direction can a process travel? "
    "A: left to right. B: right to left. C: both directions. D: no arrow connecting the ends. "
    "Answer A, B, C or D."
)
TILE = (256, 112)


def check_fresh(seeds):
    fixed = {s for values in SEEDS.values() for s in values}
    if not seeds or len(set(seeds)) != len(seeds) or set(seeds) & fixed:
        raise ValueError("fresh seeds must be unique and different from every published split")


def arcs(label):
    return {"A": [(0, 1)], "B": [(1, 0)], "C": [(0, 1), (1, 0)], "D": []}[label]


def edges(contacts, labels):
    return {(pair[a], pair[b]) for pair, label in zip(contacts, labels, strict=True) for a, b in arcs(label)}


def certificate(links):
    """Construct a path from S to T with G removed, or a forward-closed set."""
    seen = {"S": ["S"]}
    todo = deque(["S"])
    while todo:
        node = todo.popleft()
        for source, target in sorted(links):
            if node == source and target != "G" and target not in seen:
                seen[target] = [*seen[source], target]
                todo.append(target)
    if "T" in seen:
        return {"path": seen["T"]}
    return {"cut": sorted(seen)}


def verify(proof, links):
    """Check a prediction against the original board without rerunning the search."""
    if "path" in proof:
        p = proof["path"]
        return p[0] == "S" and p[-1] == "T" and "G" not in p and all(e in links for e in zip(p, p[1:], strict=False))
    side = set(proof["cut"])
    return (
        "S" in side
        and "G" not in side
        and "T" not in side
        and all(b == "G" or b in side for a, b in links if a in side)
    )


def lattice(n):
    top = ["S", *(f"U{i}" for i in range(1, n)), "T"]
    low = [f"L{i}" for i in range(n + 1)]
    coords = {node: (i, j) for j, row in enumerate((top, low)) for i, node in enumerate(row)}
    contacts = [(row[i], row[i + 1]) for row in (top, low) for i in range(n)]
    contacts.extend(zip(top, low, strict=True))
    return coords, contacts


def board(rng, n, kind):
    """Reverse opposing arrows in two lanes, keeping the unoriented drawing fixed."""
    coords, contacts = lattice(n)
    for _ in range(5000):
        codes = rng.choices("ABCD", [5, 2, 1, 1], k=n * 2) + rng.choices("ABCD", [2, 2, 1, 2], k=n + 1)
        i = rng.randrange(n)
        codes[i], codes[i + n] = "A", "B"
        other = codes.copy()
        other[i], other[i + n] = "B", "A"
        views = [codes, other]
        paths = [certificate(edges(contacts, labels)).get("path", []) for labels in views]
        if kind == "both" and not all(paths):
            continue
        if kind == "neither" and any(paths):
            continue
        if kind in ("straight", "turn"):
            if sum(map(bool, paths)) != 1:
                continue
            turning = any(node.startswith("L") for p in paths for node in p)
            if turning != (kind == "turn"):
                continue
        rng.shuffle(views)
        return coords, contacts, views
    raise RuntimeError(f"failed to construct {kind} map")


def layout(part, key):
    rng = random.Random(f"layout/{part}/{key}")
    return {
        "fg": rng.choice(INK[part]),
        "bg": "#142334" if part == "challenge" else "#fcfcfa",
        "width": rng.randint(4, 8),
        "head": rng.randint(24, 36),
        "bend": rng.randint(-17, 17),
        "position": rng.randint(61, 92),
        "style": rng.choice(("open", "fill", "kite")),
        "dotted": rng.randrange(5) == 0,
        "tilt": rng.randint(-5, 5),
        "stubs": (rng.randint(15, 119), rng.randint(15, 119)),
    }


def strip(style, label):
    """Render a corridor at twice the output size, with shared style across edits."""
    w, h = TILE
    out = Image.new("RGB", (2 * w, 2 * h), style["bg"])
    pen = ImageDraw.Draw(out)
    ink, width = style["fg"], 2 * style["width"]
    points = [
        (0, h),
        (w // 3, h),
        (w // 2, h + style["bend"] * 2),
        (w * 3 // 2, h + style["bend"] * 2),
        (w * 5 // 3, h),
        (2 * w, h),
    ]
    if label == ABSENT:
        for shift, length in zip((0, 2 * w), style["stubs"], strict=True):
            pen.line([(shift, h), (shift + (length if not shift else -length), h)], fill=ink, width=width)
    else:
        if style["dotted"]:
            for (x, y), (xx, yy) in zip(points, points[1:], strict=False):
                length = math.hypot(xx - x, yy - y)
                for j in range(0, int(length), 32):
                    pen.line(
                        [(x + (xx - x) * t / length, y + (yy - y) * t / length) for t in (j, min(j + 19, length))],
                        fill=ink,
                        width=width,
                    )
        else:
            pen.line(points, fill=ink, width=width, joint="curve")
        for a, b in arcs(label):
            sign = b - a
            x = w + sign * (style["position"] - 22 + style["tilt"])
            y = h + 2 * style["bend"]
            size = style["head"]
            tip = (x + sign * size, y)
            rear = x - sign * size
            outline = [(rear, y - size), tip, (rear, y + size)]
            if style["style"] == "open":
                pen.line(outline, width=width + 2, fill=ink, joint="curve")
            else:
                if style["style"] == "kite":
                    outline.append((x - sign * size // 4, y))
                pen.polygon(outline, fill=ink)
    return out.resize(TILE, Image.Resampling.LANCZOS)


def centers(coords, flip):
    w = max(x for x, _ in coords.values())
    return {name: (96 + (w - x if flip else x) * 336, 260 + 336 * y) for name, (x, y) in coords.items()}


def box(points, pair):
    (x0, y0), (x1, y1) = (points[k] for k in pair)
    if x0 == x1 and y0 < y1:
        return (x0 - 56, y0 + 40, x0 + 56, y1 - 40), True, False
    if y0 == y1 and x0 != x1:
        return (min(x0, x1) + 40, y0 - 56, max(x0, x1) - 40, y0 + 56), False, x0 > x1
    raise ValueError("a corridor needs aligned node centers")


def render(part, key, points, contacts, labels):
    bg = layout(part, key)["bg"]
    fg = INK[part][0]
    w = max(x for x, _ in points.values()) + 96
    img = Image.new("RGB", (w, 692), bg)
    pen = ImageDraw.Draw(img)
    start, end = points["S"][0], points["T"][0]
    pen.line([(start, 260), (start, 85), (end, 85), (end, 260)], fill=fg, width=6)
    sign = 1 if end > start else -1
    for x in (start + sign * 188, end - sign * 188):
        pen.polygon([(x + 16 * sign, 85), (x - 16 * sign, 69), (x - 16 * sign, 101)], fill=fg)
    for i, (pair, label) in enumerate(zip(contacts, labels, strict=True)):
        region, vertical, reverse = box(points, pair)
        code = INVERT[label] if reverse else label
        if part in ("field", "challenge"):
            panel = stroke(f"{part}/{key}/{i}", code, bg, INK[part])
        else:
            panel = strip(layout(part, f"{key}/{i}"), code)
        img.paste(panel.transpose(Image.Transpose.ROTATE_270) if vertical else panel, region)
    font = ImageFont.load_default(size=29)
    for name, (x, y) in {**points, "G": (w // 2, 85)}.items():
        pen.ellipse((x - 40, y - 40, x + 40, y + 40), fill=fg if name == "G" else bg, outline=fg, width=6)
        pen.text((x, y), name, font=font, anchor="mm", fill=bg if name == "G" else fg)
    return img


def crops(image, points, contacts):
    """Extract every possible neighbor link from a raster and known node centers."""
    for pair in contacts:
        region, vertical, reverse = box(points, pair)
        tile = image.crop(region)
        if vertical:
            tile = tile.transpose(Image.Transpose.ROTATE_90)
        if reverse:
            tile = tile.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        yield tile


def sample(seed, group, image, answer, token):
    ident = hashlib.sha256(f"{seed}/{group}/{token}".encode()).hexdigest()[:12]
    return {
        "id": ident,
        "group": group,
        "seed": seed,
        "answer": answer,
        "images": [image],
        "prompt": f"Case {ident}. {PROMPT}",
    }


def maps(part, seed, worlds):
    if part == "paired":
        if seed not in SEEDS[part]:
            raise ValueError("expected a held-out seed")
        part = "test" if seed in SEEDS["test"] else "challenge"
    if worlds % 8:
        raise ValueError("each block has six discordant pairs and two unchanged controls")
    for group in range(worlds):
        key = f"{seed}/{group}"
        rng = random.Random(f"lattice/{key}")
        kind = ("straight", "turn", "straight", "turn", "straight", "turn", "both", "neither")[group % 8]
        n = rng.choice({"dev": (3, 4), "test": (4, 5, 6), "field": (3, 4), "challenge": (5, 6, 7)}[part])
        coords, contacts, views = board(rng, n, kind)
        points = centers(coords, bool(rng.randrange(2)))
        observed, diagrams = {}, []
        for idx, labels in enumerate(views):
            image = render(part, key, points, contacts, labels)
            refs = []
            for j, (tile, code) in enumerate(zip(crops(image, points, contacts), labels, strict=True)):
                # The same raster crop shared by both edits gets one classification.
                fingerprint = (j, tile.tobytes())
                if fingerprint not in observed:
                    observed[fingerprint] = sample(seed, group, tile, code, f"{idx}/{j}")
                row = observed[fingerprint]
                if row["answer"] != code:
                    raise ValueError("ambiguous raster")
                refs.append(row["id"])
            diagrams.append({"image": image, "refs": refs, "labels": labels})
        yield {
            "group": group,
            "kind": kind,
            "renderer": part,
            "contacts": contacts,
            "points": points,
            "views": diagrams,
            "cases": list(observed.values()),
            "seed": seed,
        }


def split(part, seed, worlds):
    if part != "train":
        return [row for graph in maps(part, seed, worlds) for row in graph["cases"]]
    rows = []
    seen = set()
    rng = random.Random(f"connector/{seed}")
    while len(rows) < worlds:
        i = rng.getrandbits(56)
        label = rng.choice("ABCD")
        image = strip(layout(part, i), label)
        digest = image.tobytes()
        if digest in seen:
            continue
        seen.add(digest)
        rows.append(sample(seed, len(rows), image, label, i))
    return rows
