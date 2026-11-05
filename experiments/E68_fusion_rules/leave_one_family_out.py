"""E68b: leave-one-family-out check on the fusion rule.

E68 found that `mean` beats the best single arm (0.9296 vs 0.9182) and that the
shipped OPT2 `max` rule is the worst sensible one (0.9164). But `mean` was chosen
by looking at which rule won, across 13 rules on 8 families. That is the same
selection error that produced the E60/E62 retractions, so the claim is not
established until the rule survives being chosen on data it is not scored on.

Leave-one-family-out, which is the cheapest honest version of that:

    for each held-out family F:
        choose the rule that wins on the OTHER 7 families
        report that rule's score on F
        compare against the best SINGLE arm's score on F

If `mean` still wins when it was not chosen using F, the advantage is real. If the
selected rule varies wildly by fold, then `mean`'s win was fitted to these 8
families and the honest conclusion is that no rule generalises.

Also reports the per-fold selection, because "which rule gets picked" is itself
the diagnostic: a stable pick is a finding, an unstable one is a warning.

    python experiments/E68_fusion_rules/leave_one_family_out.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SRC = json.loads((HERE / "exp_e68_rules.json").read_text(encoding="utf-8"))
OUT = HERE / "exp_e68b_lofo.json"
PROTO = "wwrank"          # E43's shipped protocol


def main() -> int:
    rows = SRC[PROTO]
    table: dict[str, dict[str, float]] = {}
    for k, v in rows.items():
        rule, fam = k.rsplit("|", 1)
        table.setdefault(fam, {})[rule] = v["mean"]
    fams = sorted(table)
    rules = sorted(next(iter(table.values())))
    singles = [r for r in rules if r.startswith("single_")]
    fused = [r for r in rules if not r.startswith("single_")]
    print(f"protocol {PROTO}, {len(fams)} families, {len(rules)} rules")

    picks, wins, losses = [], 0, 0
    detail = []
    for held in fams:
        others = [f for f in fams if f != held]
        best_rule = max(fused,
                        key=lambda r: np.mean([table[f][r] for f in others]))
        best_single = max(singles,
                          key=lambda r: np.mean([table[f][r] for f in others]))
        got = table[held][best_rule]
        base = table[held][best_single]
        picks.append(best_rule)
        wins += got > base
        losses += got < base
        detail.append({"held_out": held, "selected_rule": best_rule,
                       "selected_single": best_single,
                       "rule_score": got, "single_score": base,
                       "delta": round(got - base, 4),
                       "rule_wins": bool(got > base)})
        print(f"  held out {held:<12s} picked {best_rule:<14s} "
              f"{got:.4f}  vs best single {best_single:<14s} {base:.4f}  "
              f"delta {got - base:+.4f}  {'WIN' if got > base else 'loss'}")

    uniq = sorted(set(picks))
    print(f"\n  rule chosen on the other 7 families: {len(set(picks))} "
          f"distinct pick(s) across {len(fams)} folds -> {uniq}")
    print(f"  held-out wins {wins}, losses {losses}, ties "
          f"{len(fams) - wins - losses}")
    deltas = [d["delta"] for d in detail]
    print(f"  mean held-out delta {np.mean(deltas):+.4f}  "
          f"(min {min(deltas):+.4f}, max {max(deltas):+.4f})")

    res = {"protocol": PROTO, "folds": detail, "distinct_picks": uniq,
           "held_out_wins": wins, "held_out_losses": losses,
           "mean_delta": round(float(np.mean(deltas)), 4),
           "min_delta": round(float(min(deltas)), 4),
           "max_delta": round(float(max(deltas)), 4),
           "verdict": ("rule generalises -- selected rule wins held-out"
                       if wins > losses and len(uniq) == 1 else
                       "NOT established -- selection is unstable across folds"
                       if len(uniq) > 1 else
                       "selection stable but does not beat the single arm")}
    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"\n  VERDICT: {res['verdict']}")
    print(f"-> {OUT.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())