"""Render paired workflow images. A bypass can remove an obligatory review step."""

import random
from pathlib import Path

from .cases import Case


def paths(edges, node="Start"):
    if node == "Ship":
        return [(node,)]
    return [(node, *tail) for a, b in edges if a == node for tail in paths(edges, b)]


def draw(destination, edges, positions):
    import math

    from PIL import Image, ImageDraw

    image = Image.new("RGB", (420, 220), "white")
    pen = ImageDraw.Draw(image)
    for a, b in edges:
        x, y = positions[a]
        end_x, end_y = positions[b]
        angle = math.atan2(end_y - y, end_x - x)
        dx, dy = math.cos(angle), math.sin(angle)
        start = (x + 34 * dx, y + 16 * dy)
        tip = (end_x - 35 * dx, end_y - 18 * dy)
        pen.line([start, tip], fill="black", width=2)
        pen.polygon(
            [
                tip,
                (tip[0] - 9 * dx + 4 * dy, tip[1] - 9 * dy - 4 * dx),
                (tip[0] - 9 * dx - 4 * dy, tip[1] - 9 * dy + 4 * dx),
            ],
            fill="black",
        )
    for node, (x, y) in positions.items():
        pen.rectangle((x - 30, y - 13, x + 30, y + 13), fill="#e3eff7", outline="black")
        pen.text((x, y), node, fill="black", anchor="mm")
    image.save(destination)


def cases(world, directory):
    rng = random.Random(world)
    base = [("Start", "Review"), ("Review", "Ship")]

    def layout():
        return {
            "Start": (50, rng.randrange(120, 159)),
            "Ship": (365, rng.randrange(120, 159)),
            "Review": (rng.randrange(155, 235), rng.randrange(35, 75)),
        }

    before, after = layout(), layout()
    directory = Path(directory)
    directory.mkdir(exist_ok=True)
    # Opaque names and balanced ordering keep edit labels out of model inputs.
    files = rng.sample(range(1000000), 3)
    previous = directory / f"{world}-{files[0]}.png"
    draw(previous, base, before)
    for i, edges in enumerate((base, [*base, ("Start", "Ship")])):
        following = directory / f"{world}-{files[i + 1]}.png"
        draw(following, edges, after)
        required = all("Review" in path for path in paths(edges))
        yield Case(
            f"visualdelta/{world}",
            "Before and after workflows are shown in order. In the second workflow, must "
            'every path from Start to Ship still pass Review? Return {"required":true} or {"required":false}.',
            [{"required": required}],
            (f"images/{previous.name}", f"images/{following.name}"),
        )
