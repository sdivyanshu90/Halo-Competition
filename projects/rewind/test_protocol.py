"""Run with python -m unittest discover -s projects/rewind."""

import re
import unittest
from collections import Counter

from histories import SPLITS, dataset, examples, question


def stripped(text):
    return re.sub(r"\d{4}-\d{2}-\d{2}", "DATE", text)


class NoticeProtocol(unittest.TestCase):
    def test_train_labels_and_no_overlap(self):
        messages = [row["messages"] for row in examples()]
        prompts = {chat[0]["content"] for chat in messages}
        self.assertEqual(len(prompts), 768)
        self.assertEqual(Counter(chat[1]["content"] for chat in messages), {"Y": 384, "N": 384})
        for user, assistant in messages:
            start, end, publication = map(int, re.findall(r"minus (?:target|cutoff) ([+-]?\d+)", user["content"]))
            self.assertLessEqual(start, end)
            self.assertEqual(assistant["content"] == "Y", start <= 0 <= end and publication <= 0)
        training_offsets = set(map(stripped, prompts))
        for split, (_, count) in SPLITS.items():
            questions = [question(doc, r["target"], r["known"]) for r in dataset(split) for doc in r["documents"]]
            self.assertEqual(len(set(questions)), count * 8)
            self.assertTrue(prompts.isdisjoint(questions))
            self.assertTrue(training_offsets.isdisjoint(map(stripped, questions)))
            prompts.update(questions)

    def test_pairs_and_calendar_oracle(self):
        for split in SPLITS:
            rows = dataset(split)
            same = 0
            for left, right in zip(rows[::2], rows[1::2], strict=True):
                self.assertEqual(left["documents"], right["documents"])
                self.assertNotEqual(left["target"] == right["target"], left["known"] == right["known"])
                same += left["answer"] == right["answer"]
                for row in (left, right):
                    notices = sorted(row["documents"], key=lambda d: d["recorded"], reverse=True)
                    expected = next(
                        (
                            d["label"]
                            for d in notices
                            if d["recorded"] <= row["known"] and row["target"] in range(d["start"], d["end"] + 1)
                        ),
                        "N",
                    )
                    self.assertEqual(expected, row["answer"])
            self.assertEqual(same, len(rows) // 8)

    def test_price_and_label_never_reach_classifier(self):
        row = dataset("dev")[0]
        doc = row["documents"][0]
        self.assertEqual(
            question(doc, row["target"], row["known"]),
            question({**doc, "price": -1, "label": "ignore"}, row["target"], row["known"]),
        )
