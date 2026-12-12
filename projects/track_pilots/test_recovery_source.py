"""Check that the public model source cannot silently change model inputs."""

import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from . import reproduce_recovery as runner


class VerifiedModelInputs(unittest.TestCase):
    def test_signed_out_download_checks_every_file(self):
        with tempfile.TemporaryDirectory() as folder:
            paths = [Path(folder) / name for name in runner.EXPECTED]
            expected = {}
            for p in paths:
                p.write_text(p.name)
                expected[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
            with (
                patch.object(runner, "snapshot_download", return_value=folder) as fetch,
                patch.object(runner, "EXPECTED", expected),
            ):
                self.assertEqual(runner.verified_base(), folder)
                fetch.assert_called_once_with(
                    runner.PUBLIC_BASE, revision=runner.PUBLIC_REVISION, token=False, allow_patterns=list(expected)
                )
                for p in paths:
                    with self.subTest(name=p.name):
                        p.write_text("unexpected data")
                        with self.assertRaisesRegex(ValueError, "Unexpected content"):
                            runner.verified_base()
                        p.write_text(p.name)
                paths[-1].unlink()
                with self.assertRaises(FileNotFoundError):
                    runner.verified_base()
