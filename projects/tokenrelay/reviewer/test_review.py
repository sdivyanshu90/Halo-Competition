"""Browser checks for review cases and paid-launch confirmation; uses no Modal compute."""

import json
import threading
import unittest
from unittest.mock import patch

from playwright.sync_api import sync_playwright
from review import ReviewServer


class ReviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ReviewServer(0, "unused")
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.playwright = sync_playwright().start()
        cls.browser = cls.playwright.chromium.launch()

    @classmethod
    def tearDownClass(cls):
        cls.browser.close()
        cls.playwright.stop()
        cls.server.shutdown()
        cls.server.server_close()

    def test_review(self):
        page = self.browser.new_page(viewport={"width": 390, "height": 844})
        self.addCleanup(page.close)
        errors = []
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.goto(f"http://127.0.0.1:{self.server.server_port}/")
        self.assertTrue(
            page.get_by_role("heading", name="Published ArrowFlow run").is_visible()
        )
        page.get_by_role("button", name="Scheduler decision").click()
        page.get_by_role("heading", name="Stop byte-balanced scheduling").wait_for(
            timeout=4000
        )
        page.get_by_role("button", name="Token integrity").click()
        page.get_by_text("Expected", exact=False).first.wait_for()
        with page.expect_download() as saved:
            page.get_by_role("button", name="Download evidence").click()
        record = json.loads(saved.value.path().read_text())
        self.assertEqual(
            record["first_difference"],
            {"row": 1, "position": 2, "expected": 326, "observed": 503},
        )
        page.get_by_role("button", name="Check clean control").click()
        self.assertTrue(
            page.get_by_role("heading", name="All token IDs match").is_visible()
        )
        page.get_by_role("button", name="Replay fixture").click()
        self.assertTrue(
            page.get_by_role("heading", name="Token mismatch located").is_visible()
        )
        self.assertTrue(
            page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        )
        self.assertEqual(errors, [])

    def test_launch_confirmation(self):
        page = self.browser.new_page()
        self.addCleanup(page.close)
        page.goto(f"http://127.0.0.1:{self.server.server_port}/")
        called = threading.Event()
        with patch.object(
            self.server, "run_case", side_effect=lambda case, run: called.set()
        ):
            page.get_by_role("button", name="Replay on Modal").click()
            self.assertTrue(page.get_by_text("One H100", exact=False).is_visible())
            page.get_by_role("button", name="Cancel").click()
            self.assertFalse(called.is_set())
            page.get_by_role("button", name="Replay on Modal").click()
            page.get_by_role("button", name="Launch replay").click()
            self.assertTrue(called.wait(3))
        self.server.state = {"phase": "idle"}


if __name__ == "__main__":
    unittest.main()
