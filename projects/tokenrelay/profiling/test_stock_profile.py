import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from stock_profile import check_output, corpus, digest, observe


class ProfileTests(unittest.TestCase):
    def test_same_corpus_different_order(self):
        shuffled = corpus(1024, "shuffled")
        clustered = corpus(1024, "clustered")
        self.assertEqual(Counter(shuffled), Counter(clustered))
        self.assertEqual(shuffled, corpus(1024, "shuffled"))
        self.assertNotEqual(digest(shuffled), digest(clustered))
        self.assertNotEqual(digest(["ab", "c"]), digest(["a", "bc"]))

    def test_order_mask_eos_and_trailing_rows(self):
        native = SimpleNamespace(encode=lambda s, **_: SimpleNamespace(ids=[ord(s)]))
        texts = ["a", "", "b"]
        rows = [{"input_ids": [ord(c), 1], "attention_mask": [1, 1]} for c in "ab"]
        self.assertEqual(check_output(texts, rows, native, 1), (2, 4))
        for bad in (
            rows[::-1],
            rows[:1],
            rows * 2,
            [dict(rows[0], attention_mask=[1, 0]), rows[1]],
            [dict(rows[0], input_ids=[97, 2]), rows[1]],
        ):
            with self.assertRaises(ValueError):
                check_output(texts, bad, native, 1)

    def test_shards_and_errors(self):
        with tempfile.TemporaryDirectory() as folder:

            def write_shards():
                files = [Path(folder) / str(i) for i in range(2)]
                for file in files:
                    file.write_bytes(b"shard")
                return SimpleNamespace(
                    cache_files=[{"filename": str(p)} for p in files]
                )

            stages = {}
            observe(write_shards, "map", 2, stages)()
            self.assertEqual(len(stages["map"]["shard_last_write_s"]), 2)
            with self.assertRaises(ValueError):
                observe(write_shards, "map", 3, stages)()
            with self.assertRaises(ZeroDivisionError):
                observe(lambda: 1 / 0, "filter", 2, stages)()


if __name__ == "__main__":
    unittest.main()
