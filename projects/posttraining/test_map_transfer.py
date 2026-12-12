"""The renderer, label-free image reader and proof checker can be tested without a model."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import flow
import map_exports
import map_reader
import map_transfer
from map_palette import COLORS
from PIL import Image, ImageDraw


def four_boxes():
    im = Image.new("RGB", (340, 280), "white")
    draw = ImageDraw.Draw(im)
    for name, x, y in (("S", 24, 20), ("G", 210, 20), ("step", 24, 210), ("T", 210, 210)):
        draw.rounded_rectangle((x, y, x + 94, y + 39), radius=7, fill=COLORS[name])
    draw.line((120, 39, 209, 39), width=4, fill="black")
    draw.polygon(((180, 26), (209, 39), (180, 52)), fill="black")
    draw.line((257, 62, 257, 208), width=4, fill="black")
    draw.polygon(((242, 184), (257, 208), (272, 184)), fill="black")
    return im


class ScreenTest(unittest.TestCase):
    def test_only_pixels_are_needed(self):
        with TemporaryDirectory() as directory:
            four_boxes().save(Path(directory) / "blind.png")
            boards, cases = map_reader.read(directory)
            self.assertTrue(all(case["answer"] is None for case in cases.values()))
            result = map_transfer.predictions(boards, cases, {})["blind"]
            self.assertEqual(set(result["boxes"]), {"S", "G", "N3", "T"})
            self.assertEqual(result["contacts"], [("S", "G"), ("N3", "T"), ("S", "N3"), ("G", "T")])
            self.assertEqual(result["geometry"]["labels"], list("ADDA"))
            self.assertEqual(result["geometry"]["proof"], {"cut": ["S"]})
            with self.assertRaises(ValueError):
                map_transfer.predictions(boards, cases, {"adapter": {}})

    def test_orientation_and_color_rules(self):
        im = four_boxes()
        mirrored = im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        boxes, _ = map_reader.detect(mirrored)
        arrow = map_reader.corridor(mirrored, boxes["G"], boxes["S"])
        self.assertEqual(map_reader.endpoints(arrow), "B")
        self.assertFalse(map_reader.blank(arrow))
        with self.assertRaises(ValueError):
            map_reader.corridor(mirrored, boxes["S"], boxes["T"])
        with self.assertRaises(ValueError):
            map_reader.detect(im.convert("L").convert("RGB"))
        with self.assertRaises(ValueError):
            map_reader.detect(Image.new("RGB", (500, 500), COLORS["G"]))

    def test_one_reversal_preserves_the_underlying_network(self):
        for i, recipe in enumerate(map_exports.WORKFLOWS):
            for j in range(len(map_exports.THEMES)):
                a, b = [map_exports.graph(i, j, reverse)[1] for reverse in (False, True)]
                self.assertEqual(a["nodes"], b["nodes"])
                before, after = [set(map(tuple, r["edges"])) for r in (a, b)]
                self.assertEqual(len(before - after), 1)
                self.assertEqual(after - before, {(v, u) for u, v in before - after})
                truths = [flow.certificate(g) for g in (before, after)]
                self.assertEqual(sum("path" in t for t in truths), {"flip": 1, "both": 2, "neither": 0}[recipe[-1]])

    def test_circle_templates_recover_both_directions(self):
        graphs = list(flow.maps("test", flow.SEEDS["test"][0], 8))
        self.assertEqual({g["points"]["S"] < g["points"]["T"] for g in graphs}, {True, False})
        for graph in graphs:
            for view in graph["views"]:
                actual = map_reader.round_nodes(view["image"])
                self.assertEqual(actual, (graph["points"], graph["contacts"]))
        with self.assertRaises(ValueError):
            map_reader.round_nodes(four_boxes())


if __name__ == "__main__":
    unittest.main()
