"""Detect color-coded steps and cut horizontal and vertical connector images from a PNG.

The reader needs a rectangular grid of filled boxes, a fixed role palette and axis-aligned
links between neighbors. No graph, text label, node count or coordinates enter the reader.
"""

import hashlib
from pathlib import Path

import flow
import numpy as np
from map_palette import COLORS
from PIL import Image, ImageColor, ImageDraw


def _bands(active):
    transitions = np.flatnonzero(np.diff(np.r_[False, active, False]))
    return [(int(start), int(stop)) for start, stop in transitions.reshape(-1, 2) if stop - start >= 12]


def detect(image):
    rgb = np.asarray(image.convert("RGB"), dtype=np.int16)
    palette = list(COLORS)
    mask = np.zeros(rgb.shape[:2], np.uint8)
    for i, key in enumerate(palette, 1):
        color = np.array(ImageColor.getrgb(COLORS[key]), dtype=np.int16)
        mask[np.max(np.abs(rgb - color), axis=-1) <= 12] = i
    grid = []
    boxes = {}
    for top, bottom in _bands(np.count_nonzero(mask, axis=1) > 12):
        band = mask[top:bottom]
        line = []
        for left, right in _bands(np.count_nonzero(band, axis=0) > (bottom - top) // 2):
            patch = band[:, left:right]
            count = np.bincount(patch.ravel(), minlength=len(palette) + 1)
            role = int(np.argmax(count[1:])) + 1
            if count[role] < 0.6 * patch.size:
                raise ValueError("a step does not have one dominant fill")
            name = palette[role - 1]
            if name == "step":
                name = f"N{len(boxes) + 1}"
            if name in boxes:
                raise ValueError("duplicate role color")
            boxes[name] = (left, top, right, bottom)
            line.append(name)
        grid.append(line)
    if not {"S", "G", "T"} <= boxes.keys() or len(set(map(len, grid))) != 1 or not grid[0]:
        raise ValueError("expected one start, gate and finish on a rectangular grid")
    contacts = []
    for line in [*grid, *zip(*grid, strict=True)]:
        contacts.extend(zip(line, line[1:], strict=False))
    return boxes, contacts


def corridor(image, a, b):
    x, y, r, d = a
    u, v, p, q = b
    if abs(y + d - v - q) <= 6 and u - r > 16:
        offset = (y + d + v + q) // 4
        radius = round((u - r) * 0.26)
        patch = image.crop((r + 1, offset - radius, u - 1, offset + radius))
    elif abs(x + r - u - p) <= 6 and v - d > 16:
        offset = (x + r + u + p) // 4
        radius = round((v - d) * 0.26)
        patch = image.crop((offset - radius, d + 1, offset + radius, v - 1)).transpose(Image.Transpose.ROTATE_90)
    else:
        raise ValueError("two steps do not share an unobstructed axis")
    # Preserve endpoint arrows. Add 42 pixels of context on both sides of the strip.
    background = patch.getpixel((patch.width // 2, 0))
    tile = Image.new("RGB", flow.TILE, background)
    tile.paste(patch.resize((172, 90), Image.Resampling.LANCZOS), (42, 11))
    return tile


def read(directory):
    cases = {}
    boards = {}
    for path in sorted(Path(directory).glob("*.png")):
        with Image.open(path) as img:
            image = img.convert("RGB")
        boxes, contacts = detect(image)
        refs = []
        for a, b in contacts:
            tile = corridor(image, boxes[a], boxes[b])
            digest = hashlib.sha256(tile.tobytes()).hexdigest()
            key = digest[:12]
            if key in cases and tile.tobytes() != cases[key]["images"][0].tobytes():
                raise ValueError("image ID collision")
            if key not in cases:
                cases[key] = {
                    "id": key,
                    "seed": 0,
                    "group": 0,
                    "images": [tile],
                    "answer": None,
                    "prompt": f"Case {key}. {flow.PROMPT}",
                }
            refs.append(key)
        boards[path.stem] = {"boxes": boxes, "contacts": contacts, "refs": refs, "size": image.size}
    if not boards:
        raise ValueError("no PNG diagrams")
    return boards, cases


def blank(tile):
    pixels = np.asarray(tile, dtype=np.int16)
    return bool(np.abs(pixels - pixels[0, 0]).max() < 25)


def endpoints(tile):
    """A geometric control. Compare the ink above and below the shaft at both ends."""
    if blank(tile):
        return "D"
    rgb = np.asarray(tile, dtype=np.int16)
    spread = np.abs(rgb - rgb[0, 0]).max(axis=-1) > 48
    spread[50:62] = False
    left = int(spread[:, :108].sum())
    right = int(spread[:, 148:].sum())
    if min(left, right) >= 0.5 * max(left, right):
        return "C"
    return "A" if right > left else "B"


def round_nodes(image):
    """Locate the native 80-pixel circular symbols from four outer arcs per symbol.

    This template assumes an unscaled, lossless diagram, with the start and end symbols in the
    upper lane, the review above them and the step names in the original typeface.
    """
    rgb = np.asarray(image.convert("RGB"), dtype=np.int16)
    ink = np.abs(rgb - rgb[0, 0]).max(axis=-1) > 60
    radius = 40
    template = Image.new("L", (81, 81))
    ImageDraw.Draw(template).ellipse((0, 0, 80, 80), fill=1)
    outline = np.asarray(template).argmax(axis=0) - radius
    # Search all interior pixels. The four diagonal arcs avoid the connector ports at the axes.
    # The center may be blank. Start with upper-right rim hits, shifted back to candidate centers.
    y, x = np.where(ink)
    y = y - outline[65]
    x = x - 25
    inside = (y > radius) & (x > radius) & (y < ink.shape[0] - radius - 1) & (x < ink.shape[1] - radius - 1)
    y, x = y[inside], x[inside]
    for distance in (25, 32, 18, 27):
        for sx in (-1, 1):
            for sy in (-1, 1):
                cx = x + sx * distance
                cy = y + sy * outline[distance + radius]
                good = ink[cy, cx] & ~ink[cy - sy, cx]
                x, y = x[good], y[good]
    lines = {}
    for xv, yv in zip(x, y, strict=True):
        lines.setdefault(int(yv), []).append(int(xv))
    if len(lines) != 3:
        raise ValueError("expected a gate and two rows of round steps")
    gate_y, top, bottom = sorted(lines)
    first, second = sorted(lines[top]), sorted(lines[bottom])
    if len(lines[gate_y]) != 1 or first != second or len(first) < 2:
        raise ValueError("unexpected lane geometry")

    # The lower half of T has only a vertical stroke. S has a wider lower curve.
    def width(center):
        return int(ink[top + 3 : top + 17, center - 15 : center + 16].any(axis=0).sum())

    if width(first[0]) == width(first[-1]):
        raise ValueError("ambiguous entry and exit")
    if width(first[0]) < width(first[-1]):
        first.reverse()
    upper = ["S", *(f"U{i}" for i in range(1, len(first) - 1)), "T"]
    lower = [f"L{i}" for i in range(len(first))]
    points = {
        name: (px, py) for row, py in ((upper, top), (lower, bottom)) for name, px in zip(row, first, strict=True)
    }
    contacts = [pair for row in (upper, lower) for pair in zip(row, row[1:], strict=False)]
    contacts.extend(zip(upper, lower, strict=True))
    return points, contacts


def thickness(tile):
    """Estimate the extent of the widest ink column in each half of a cropped connector."""
    rgb = np.asarray(tile, dtype=np.int16)
    mask = np.abs(rgb - rgb[0, 0]).max(axis=2) > 45
    widths = mask.shape[0] - mask.argmax(axis=0) - mask[::-1].argmax(axis=0)
    widths[~mask.any(axis=0)] = 0
    return int(max(widths[:100])), int(max(widths[-100:]))


def direction(extents, threshold):
    a, b = extents
    if min(a, b) >= threshold * max(a, b):
        return "C"
    return "A" if b > a else "B"
