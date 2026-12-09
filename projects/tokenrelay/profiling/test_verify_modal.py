import json
import tempfile
import unittest
from pathlib import Path

from verify_modal import FIELDS, ORDER, verify


class VerifyModalTests(unittest.TestCase):
    def test_rejects_changed_digest_and_incomplete_run(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            remote = root / "reports.jsonl"
            reports = []
            for index, distribution in enumerate(ORDER, 1):
                profile = dict.fromkeys(FIELDS, "fixture")
                profile["distribution"] = distribution
                prefix = root / f"{index}-{distribution}"
                prefix.with_suffix(".stdout").write_text(json.dumps(profile))
                prefix.with_suffix(".json").write_text(
                    json.dumps({"image": ["image"], "returncode": 0})
                )
                reports.append(dict(profile, image="image"))
            remote.write_text("\n".join(map(json.dumps, reports)))
            self.assertEqual(verify(root, remote), reports)
            reports[1]["output_sha256"] = "corrupt"
            remote.write_text("\n".join(map(json.dumps, reports)))
            with self.assertRaisesRegex(ValueError, "output_sha256"):
                verify(root, remote)
            remote.write_text(json.dumps(reports[0]))
            with self.assertRaisesRegex(ValueError, "four Modal passes"):
                verify(root, remote)
