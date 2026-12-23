"""
Unit tests verifying Role A (Data & Capture) deliverables for Week 12.
"""

import unittest
from pathlib import Path

from data.freeze_data_and_splits import verify_freeze_manifest

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Week12PersonATests(unittest.TestCase):
    def test_01_appendix_exists_and_discloses_untested_items(self):
        appendix = PROJECT_ROOT / "docs" / "report" / "Appendix_Data_and_Methodology.md"
        self.assertTrue(appendix.exists(), "Missing docs/report/Appendix_Data_and_Methodology.md")
        text = appendix.read_text(encoding="utf-8")
        self.assertIn("What Was NOT Tested", text)
        self.assertIn("Live eBPF Kernel Testbed Capture", text)
        self.assertIn("Friends' Devices", text)
        self.assertIn("NF-UNSW-NB15-v2", text)
        self.assertIn("ToN-IoT", text)
        self.assertIn("uncalibrated", text.lower())

    def test_02_week11_freeze_remains_intact_after_week12_docs(self):
        res = verify_freeze_manifest()
        self.assertTrue(res["verified"])
        self.assertEqual(res["artifact_count"], 18)


if __name__ == "__main__":
    unittest.main()
