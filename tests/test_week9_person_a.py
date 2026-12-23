"""
Unit tests verifying Role A (Data & Capture) deliverables for Week 9.
"""

import unittest

from capture.validate_replay_conformance import (
    run_week9_conformance_audit,
    verify_ebpf_hooks,
)


class Week9PersonATests(unittest.TestCase):
    def test_01_both_t1055_008_hooks_present(self):
        hooks = verify_ebpf_hooks()
        self.assertTrue(hooks["ptrace_hooked"])
        self.assertTrue(hooks["process_vm_readv_hooked"])
        self.assertTrue(hooks["both_t1055_008_hooks_present"])

    def test_02_replay_and_evasion_variants_conform_to_v2_schema(self):
        audit = run_week9_conformance_audit()
        self.assertEqual(audit["schema_version"], "2.0-frozen")
        self.assertTrue(audit["all_conformant"])
        self.assertEqual(audit["replay_conformance"]["data_replay"]["ptrace_count"], 5)
        self.assertGreater(
            audit["replay_conformance"]["variant_padding"]["record_count"],
            audit["replay_conformance"]["story_trace"]["record_count"],
        )
        self.assertEqual(
            audit["replay_conformance"]["variant_timing"]["record_count"],
            audit["replay_conformance"]["story_trace"]["record_count"],
        )


if __name__ == "__main__":
    unittest.main()

