"""E93: does k=30 survive a different training day? The one untested assumption in E92.

THE RISK E92 CARRIED
--------------------
E92 shipped Botnet 0.7200 -> 0.9645 from k=30 + mean_m5a_rep, and named the residual
risk plainly: neither k nor the operator has been validated outside CICIDS2017, and the
k=5 -> k=30 choice rests on CICIDS alone. Single-dataset tuning is the exact failure
mode this project has avoided everywhere else, so it deserves a direct test rather than
a caveat.

WHAT THIS DOES
--------------
E89's graph arm is trained on MONDAY benign every single time (E43's convention, and
E86/E87/E89 all followed it). So k=30 has only ever been fitted in one training
configuration. If the +0.24 gain survives retraining on Tuesday, Wednesday and
Thursday benign, it is a property of the representation. If it evaporates, Monday was
special and the headline is partly a training-day artefact.

This is WITHIN-CICIDS cross-day validation, which is weaker than validating on CTU-13
-- it holds the dataset, the labelling and the attack families fixed, varying only the
benign training distribution. But it is a real generalisation test and it is available
today; a CTU-13 operator arm is not, because CTU-13 has no seq-AE (m5a) and no
reputation arm, both of which the fusion operators require.

DESIGN
------
Identical to E89 in every respect -- E17's 400-epoch last-20%-windows val holdout, the
same Monday-family operators imported from E74 unchanged, the same M5A checkpoints --
except the benign training day varies. Reported as the paired per-seed difference
`mean_m5a_rep` - `repfuse`, which is the quantity E92 established as the operator
decision, so a stable difference across training days means the operator choice
generalises too and not just the k value.

CAVEAT MARKED IN THE OUTPUT
---------------------------
E65 found Thursday has only 23 attack-free graphs of 486, so a Thursday-trained arm
cannot be evaluated on Thursday's own families (Infiltration, WebAttacks) -- it would be
scoring families present in its own training data. Those cells are printed but flagged
INVALID rather than silently averaged in.

    python experiments/E93_cross_day_k30/exp_e93_crossday.py --ks 30 --seeds 0 1 2
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "detection"))
sys.path.insert(0, str(ROOT / "experiments" / "E43_fusion_rule"))
sys.path.insert(0, str(ROOT / "experiments" / "E74_edge_level_rule"))
sys.path.insert(0, str(ROOT / "experiments" / "E88_fused_k"))

import exp_e43_fusion_rules as E43                                       # noqa: E402
from exp_e74_edge import operators                                      # noqa: E402
from detection.graph_builder import (build_graphs as _real,              # noqa: E402
                                     normalize_columns, read_flows)
from exp_e88_fused import train_e17, load_m5a                           # noqa: E402

OUT = Path(__file__).resolve().parent / "exp_e93_crossday.json"
CLEAN = ROOT / "data" / "CICIDS2017_improved"
# A family whose attacks live in this file is INVALID for an arm trained on that day.
FAM_DAY = {"Botnet": "friday", "PortScan": "friday", "DDoS": "friday",
           "Infiltration": "thursday", "WebAttacks": "thursday"}


def benign(day):
    d = normalize_columns(read_flows(CLEAN / f"{day}.csv"))
    d = d[d["label"].astype(str).str.strip().str.upper() == "BENIGN"]
    return d[d["src_ip"].map(lambda v: isinstance(v, str))
             & d["dst_ip"].map(lambda v: isinstance(v, str))]


def patch_k(k):
    E43.build_graphs = lambda df, window_seconds, feature_set: _real(
        df, window_seconds=window_seconds, feature_set=feature_set, k=k)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ks", type=int, nargs="*", default=[30])
    ap.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2])
    ap.add_argument("--days", nargs="*",
                    default=["monday", "tuesday", "wednesday", "thursday"])
    a = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    band = ROOT / "experiments" / "E21_band"
    for s in range(8):
        p = band / f"m5a_revived_improved_s{s}.pt"
        if s not in E43.M5A and p.exists():
            E43.M5A[s] = p

    res: dict = {"cells": {}}
    if OUT.exists():
        try:
            res["cells"] = json.loads(OUT.read_text(encoding="utf-8")).get("cells", {})
            print(f"resuming -- cached: {sorted(res['cells'])}")
        except json.JSONDecodeError:
            pass

    for k in a.ks:
        patch_k(k)
        for day in a.days:
            ck = res["cells"].setdefault(f"{day}_k{k}", {})
            if all(str(s) in ck for s in a.seeds):
                print(f"  {day} k={k} cached")
                continue
            gs = _real(benign(day), window_seconds=60, feature_set="v2", k=k)
            print(f"\n{day} k={k}: {len(gs)} benign graphs, mean edges "
                  f"{np.mean([g.edge_index.shape[1] for g in gs]):.0f}")
            for sd in a.seeds:
                if str(sd) in ck:
                    continue
                torch.manual_seed(sd)
                m5b, sc_b, best, ntr, nva = train_e17(gs, sd, device)
                rev, ra = load_m5a(sd, device)
                row = {}
                for fam in E43.FAMS:
                    recs = E43.run_family(fam, m5b, sc_b, rev, ra, device)
                    r = operators(recs)
                    r["_invalid"] = FAM_DAY[fam] == day
                    row[fam] = r
                    tag = "  INVALID (arm trained on this family\'s own day)" \
                        if r["_invalid"] else ""
                    print(f"    seed {sd} {fam:13s} m5b {r['single_m5b']:.4f} "
                          f"repfuse {r['repfuse']:.4f} "
                          f"mean_m5a_rep {r['mean_m5a_rep']:.4f}{tag}", flush=True)
                    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
                ck[str(sd)] = row
                OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")

    print(f"\n{'=' * 78}\nPAIRED mean_m5a_rep - repfuse, by training day (k in {a.ks})\n"
          f"{'=' * 78}")
    print(f"{'train day':<14s}{'Botnet':>20s}{'4 non-Botnet':>22s}")
    for day in a.days:
        for k in a.ks:
            ck = res["cells"].get(f"{day}_k{k}", {})
            if not ck:
                continue
            # Seeds come from argparse as ints but JSON keys are strings; the first
            # version of this block tested `str(s) in ck` and then indexed `ck[s]`,
            # so it raised KeyError: 0 after every cell was already computed.
            S = [str(s) for s in a.seeds if str(s) in ck]
            if not S:
                continue
            db = [ck[s]["Botnet"]["mean_m5a_rep"] - ck[s]["Botnet"]["repfuse"]
                  for s in S]
            oth = []
            for s in S:
                per = [ck[s][f]["mean_m5a_rep"] - ck[s][f]["repfuse"]
                       for f in E43.FAMS if f != "Botnet" and not ck[s][f]["_invalid"]]
                if per:
                    oth.append(sum(per) / len(per))
            bs = f"{sum(db)/len(db):+.4f}"
            if len(db) > 1:
                bs += f" sd {np.std(db, ddof=1):.4f}"
            os_ = f"{sum(oth)/len(oth):+.4f}" if oth else "n/a (all invalid)"
            if len(oth) > 1:
                os_ += f" sd {np.std(oth, ddof=1):.4f}"
            print(f"{day:<14s}{bs:>20s}{os_:>22s}")

    print("\nA difference that keeps its sign and rough size across training days means")
    print("the operator choice and the k value are properties of the representation,")
    print("not of Monday. A difference that only appears for monday does not.")
    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"\n-> {OUT.name}")


if __name__ == "__main__":
    main()