"""Second renderer for the field controls. No coordinate or drawing code shared with training."""

import math
import random

from PIL import Image, ImageDraw


def stroke(key, direction, background, palette):
    rng = random.Random(f"stroke/{key}")
    img = Image.new("RGB", (768, 336), background)
    d = ImageDraw.Draw(img)
    color = rng.choice(palette)
    thickness = rng.randint(8, 18)
    height, slant = rng.uniform(-65, 65), rng.uniform(-33, 33)
    location = rng.uniform(0.18, 0.42)
    size = rng.randint(29, 55)
    hollow = rng.randrange(2)
    tip_angle = rng.uniform(0.44, 0.72)

    def curve(t):
        return 768 * t, 168 + math.sin(math.pi * t) * (height + slant * math.cos(math.pi * t))

    def arrow(t, sign):
        x, y = curve(t)
        dx, dy = curve(t + 0.001)
        angle = math.atan2(sign * (dy - y), sign * (dx - x))
        apex = (x + size * math.cos(angle), y + size * math.sin(angle))
        wings = [
            (apex[0] - 2 * size * math.cos(angle + r), apex[1] - 2 * size * math.sin(angle + r))
            for r in (-tip_angle, tip_angle)
        ]
        if hollow:
            d.line([wings[0], apex, wings[1]], width=thickness + 3, fill=color, joint="curve")
        else:
            d.polygon([wings[0], apex, wings[1]], fill=color)

    if direction == "D":
        for origin, sign in ((0, 1), (1, -1)):
            end = rng.randrange(12, 43)
            d.line([curve(origin + i * sign / 100) for i in range(end)], fill=color, width=thickness)
    else:
        d.line([curve(i / 200) for i in range(201)], fill=color, width=thickness, joint="curve")
        if direction in ("A", "C"):
            arrow(1 - location, 1)
        if direction in ("B", "C"):
            arrow(location, -1)
    return img.resize((256, 112), Image.Resampling.BICUBIC)
