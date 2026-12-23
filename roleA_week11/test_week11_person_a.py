"""
Unit tests verifying Role A (Data & Capture) deliverables for Week 11.
"""

import json
import unittest
from pathlib import Path

from data.freeze_data_and_splits import (
    FREEZE_MANIFEST_PATH,
    FROZEN_CAPTURE_SCRIPTS,
    check_no_new_collectors,
    verify_freeze_manifest,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Week11PersonATests(unittest.TestCase):
    def test_01_no_new_collectors(self):
        actual = check_no_new_collectors()
        self.assertEqual(actual, FROZEN_CAPTURE_SCRIPTS)

    def test_02_freeze_manifest_exists_and_verifies(self):
        self.assertTrue(FREEZE_MANIFEST_PATH.exists(), "Missing FREEZE_MANIFEST.json")
        res = verify_freeze_manifest()
        self.assertTrue(res["verified"])
        self.assertEqual(res["artifact_count"], 18)

    def test_03_freeze_status_is_frozen(self):
        with open(FREEZE_MANIFEST_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.assertEqual(data["status"], "frozen")
        self.assertEqual(data["week"], 11)


if __name__ == "__main__":
    unittest.main()
