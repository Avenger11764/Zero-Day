"""
Unit tests verifying Role A (Data & Capture) deliverables for Week 10.
"""

import unittest

from capture.live_capture_gate import (
    is_live_capture_approved,
    load_approval_status,
    resolve_capture_source,
)


class Week10PersonATests(unittest.TestCase):
    def test_01_live_capture_unapproved_by_default(self):
        status = load_approval_status()
        self.assertFalse(status["live_capture_permitted"])
        self.assertEqual(status["active_source"], "recorded_replay_only")
        self.assertFalse(is_live_capture_approved("ebpf_live_testbed", status))
        self.assertFalse(is_live_capture_approved("friends_devices_network_capture", status))

    def test_02_live_mode_raises_permission_error(self):
        with self.assertRaises(PermissionError):
            resolve_capture_source("live")

    def test_03_auto_mode_enforces_replay_only(self):
        res = resolve_capture_source("auto")
        self.assertEqual(res["mode"], "recorded_replay_only")
        self.assertTrue(res["replay_only"])
        self.assertEqual(res["replay_path"], "data/replay/host_attack_replay.jsonl")


if __name__ == "__main__":
    unittest.main()
