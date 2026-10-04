"""One-off: dedupe E67's checkpoint in place.

The original resume check in exp_e67_crossday.py tested a string key against
state["cells"], which is a LIST OF DICTS, so it never matched. Every cell re-ran
and re-appended on each launch, leaving 60 entries for 30 unique cells.

Values are seeded and therefore identical between duplicates, so no reported
number was wrong -- but the compute was doubled and any count taken from
len(cells) was inflated twofold (144 gap triples instead of 72). This removes the
duplicates and records the fact in the file's own metadata.

    python experiments/E67_all_arms_crossday/dedupe_checkpoint.py
"""

from __future__ import annotations

import json
from pathlib import Path

P = Path(__file__).resolve().parent / "exp_e67_crossday.json"


def key(c: dict) -> str:
    return f"{c['arm']}|{c['kind']}|{c['train_day']}|{c['seed']}"


def main() -> int:
    if not P.exists():
        print(f"{P.name} not found -- nothing to dedupe")
        return 1
    d = json.loads(P.read_text(encoding="utf-8"))
    before = len(d["cells"])
    seen, out = set(), []
    for c in d["cells"]:
        k = key(c)
        if k in seen:
            continue
        seen.add(k)
        out.append(c)
    d["cells"] = out
    d.setdefault("meta", {})["n_cells"] = len(out)
    d["_dedupe_note"] = (
        f"Held {before} cell entries for {len(out)} unique "
        "(arm, kind, train day, seed) cells. The original resume check tested a "
        "string against a list of dicts and never matched, so every cell re-ran "
        "on each launch. Duplicates were value-identical (all arms are seeded), so "
        "no number changed, but counts derived from len(cells) were 2x too high. "
        "Resume now uses a proper key set.")
    P.write_text(json.dumps(d, indent=1), encoding="utf-8")
    print(f"  {before} -> {len(out)} cells")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())