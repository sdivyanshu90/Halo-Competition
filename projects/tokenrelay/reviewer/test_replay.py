import copy
import json
import unittest
from pathlib import Path

from check_replay import provenance_errors


class ProvenanceTests(unittest.TestCase):
    def test_detects_wrong_commit_workload_and_missing_control(self):
        original = json.loads(
            (
                Path(__file__).resolve().parents[1] / "research/arrowflow-original.json"
            ).read_text()
        )
        aa = copy.deepcopy(original)
        aa["head_commit"] = aa["base_commit"]
        replay = {
            "arms": {
                k: {"result": item, "returncode": 0, "report_code": 0}
                for k, item in (("aa", aa), ("candidate", copy.deepcopy(original)))
            }
        }
        self.assertEqual(provenance_errors(replay, original), [])
        candidate = replay["arms"]["candidate"]["result"]
        candidate["head_commit"] = "unexpected"
        candidate["data_sha256"] = {}
        del replay["arms"]["aa"]
        self.assertEqual(len(provenance_errors(replay, original)), 3)
