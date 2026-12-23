"""
freeze_code.py -- Week 11 code freeze for the harness, alert API and dashboard
=============================================================================
Role D: Adversarial Eval & Delivery (Person D - Avinash)

Pins a SHA-256 for every harness script, dashboard file and measured result that
the report quotes. Person A's data/freeze_data_and_splits.py covers data, splits,
schemas and collectors; this covers the code that runs on them.

Line endings are normalised before hashing, so the check gives the same answer
on Windows and Linux checkouts.

    python harness/freeze_code.py            # verify
    python harness/freeze_code.py --write    # re-freeze, only after team agreement
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
MANIFEST = REPO_ROOT / "harness" / "CODE_FREEZE_MANIFEST.json"
PATTERNS = ("harness/*.py", "dashboard/*.py", "dashboard/*.js", "dashboard/*.html",
            "dashboard/*.css")
RESULTS = ("harness/results/host_evasion_results.csv",
           "harness/results/host_evasion_lstm.json",
           "harness/results/week9_network.json")


def checksums() -> dict[str, str]:
    files = {p for pattern in PATTERNS for p in REPO_ROOT.glob(pattern)}
    files |= {REPO_ROOT / r for r in RESULTS}
    return {p.relative_to(REPO_ROOT).as_posix():
            hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for p in sorted(files)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--write", action="store_true", help="replace the manifest")
    args = ap.parse_args()
    now = checksums()
    if args.write:
        MANIFEST.write_text(json.dumps({
            "title": "Week 11 code freeze: harness, alert API, dashboard",
            "owner": "Person D (Avinash)",
            "policy": "Bug fixes only, by team agreement. Re-freeze with --write.",
            "sha256_checksums": now,
        }, indent=2) + "\n", encoding="utf-8")
        print(f"Froze {len(now)} files in {MANIFEST.relative_to(REPO_ROOT).as_posix()}")
        return 0

    frozen = json.loads(MANIFEST.read_text(encoding="utf-8"))["sha256_checksums"]
    problems = ([f"changed: {f}" for f in frozen if f in now and now[f] != frozen[f]]
                + [f"missing: {f}" for f in frozen if f not in now]
                + [f"new: {f}" for f in now if f not in frozen])
    print("\n".join(problems) or f"Freeze intact: {len(frozen)} files")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
