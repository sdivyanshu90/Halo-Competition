"""Check diagram geometry, label balance and split independence without the model."""

import hashlib
import unittest
from collections import Counter

import numpy as np
import routes


class VisualDeltaProtocol(unittest.TestCase):
    def test_routes(self):
        seen = set()
        for split, worlds in (("train", 160), ("dev", 16), ("test", 32), ("challenge", 16)):
            for seed in routes.SEEDS[split]:
                rows = routes.split(split, seed, worlds)
                self.assertEqual(len(rows), worlds * 2)
                for start in range(0, len(rows), 8):
                    block = rows[start : start + 8]
                    self.assertEqual(
                        Counter(r["status"] for r in block[::2]), dict.fromkeys(("YY", "YN", "NY", "NN"), 1)
                    )
                    for idx in (0, 1):
                        sums = {"Y": np.zeros((212, 448, 3), dtype=int), "N": np.zeros((212, 448, 3), dtype=int)}
                        inks = set()
                        for r in block[idx::2]:
                            img = np.asarray(r["images"][idx])
                            digest = hashlib.sha256(img.tobytes()).digest()
                            self.assertNotIn(digest, seen)
                            seen.add(digest)
                            foreground = (img != 255).any(axis=-1)
                            inks.add(int(foreground.sum()))
                            sums[r["decision"]] += img
                            # The horizontal portion of an open lane must be
                            # continuous between both outer vertical strokes.
                            top = foreground[:52, 80:368].all(axis=1).any()
                            bottom = foreground[161:, 80:368].all(axis=1).any()
                            self.assertEqual("Y" if top or bottom else "N", r["decision"])
                            self.assertEqual(routes.decision({}, r["answer"]), r["decision"])
                            self.assertEqual(r["decision"], r["status"][idx])
                        self.assertEqual(len(inks), 1)
                        # Layout, text and ink color are fixed inside a block.
                        # Each pixel is either fixed or toggles white vs ink.
                        np.testing.assert_array_equal(sums["Y"], sums["N"])
