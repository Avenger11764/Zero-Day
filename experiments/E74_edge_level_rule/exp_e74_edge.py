"""E74: does max -> mean hold in E43's OWN edge-level pipeline?

WHY THIS IS THE EXPERIMENT THAT MATTERS
---------------------------------------
E68 found that the shipped rank-**max** operator is the worst sensible fusion rule
and that rank-**mean** beats it. But that was measured on E65/E67's NODE-level
harness (v2 host aggregates, per-day pooled). E43 -- the experiment that actually
chose OPT2 -- works at EDGE level over per-flow scores, with a real reputation
arm, and its numbers are the ones the archive quotes.

So every number so far is from a parallel pipeline. This runs the decisive test on
the real one.

METHOD: reuse, do not reimplement
---------------------------------
E43's `run_family` returns per-edge records with the arms already scored (m5b, m5a,
rep_fuse, and the persistence variants) plus `win` for grouping. This imports it and
changes NOTHING about how those scores are produced -- it only evaluates extra
fusion operators over the same records, using the same within-window rank then pool
metric. So any difference between the two harnesses is the harness, not the arms.

Operators compared, on identical arm scores:
  noisyor      1-(1-r_m5b)(1-r_m5a)          E21's control
  max2         max(r_m5b, r_m5a)              <- what E68 says is worst
  mean2        (r_m5b + r_m5a)/2              <- what E68 says is best
  max3         max(r_m5b, r_m5a, r_rep)       with reputation
  mean3        mean of the three              with reputation
  singles      each arm alone

Bands over the seeds both pillars have, and reports per family, so it lines up with
E43's table row for row.

    python experiments/E74_edge_level_rule/exp_e74_edge.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "detection"))
sys.path.insert(0, str(ROOT / "experiments" / "E43_fusion_rule"))

import exp_e43_fusion_rules as E43        # noqa: E402
from exp_e43_fusion_rules import FAMS     # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

OUT = Path(__file__).resolve().parent / "exp_e74_edge.json"


def r01(x):
    return E43.r01(x)


def operators(recs):
    """Fusion operators over E43's own arm scores, same within-window rank.

    ORDER OF OPERATIONS MATTERS AND THIS IS THE SECOND VERSION. The first built
    rep_fuse as (rank(rep_b) + rank(rep_a)) / 2. E43 does the opposite:
    r["rep_fuse"] = (r["rep_b"] + r["rep_a"]) / 2.0 on the RAW values, and only
    THEN ranks it. Rank-then-average and average-then-rank are different
    operators, and the difference is why this first version reported Botnet repfuse
    at 0.526 against E43's 0.709 -- i.e. it misrepresented E43's own number rather
    than reproducing it. Fixed to match E43's main() exactly, including inserting
    the column before the DataFrame is built.
    """
    for r in recs:
        r["rep_fuse"] = (r["rep_b"] + r["rep_a"]) / 2.0
    R = pd.DataFrame(recs).reset_index(drop=True)
    E43.require_window_groups(R["win"].to_numpy(), len(R),
                              context="E74 rank groups")
    rk = lambda c: R.groupby("win")[c].transform(          # noqa: E731
        lambda s: r01(s.to_numpy()))
    m5b, m5a = rk("m5b"), rk("m5a")
    rep = rk("rep_fuse")
    y = R["y"].to_numpy()
    out = {
        "single_m5b": m5b.to_numpy(),
        "single_m5a": m5a.to_numpy(),
        "noisyor": (1 - (1 - m5b) * (1 - m5a)).to_numpy(),
        "max2": np.maximum(m5b, m5a).to_numpy(),
        "mean2": ((m5b + m5a) / 2).to_numpy(),
        "min2": np.minimum(m5b, m5a).to_numpy(),
        "max3": np.maximum(np.maximum(m5b, m5a), rep).to_numpy(),
        "mean3": ((m5b + m5a + rep) / 3).to_numpy(),
        "max2_rep": np.maximum((m5b + m5a) / 2, rep).to_numpy(),
        "mean_m5b_rep": ((m5b + rep) / 2).to_numpy(),
        "mean_m5a_rep": ((m5a + rep) / 2).to_numpy(),
        "repfuse": rep.to_numpy(),
    }
    res = {}
    for k, v in out.items():
        if len(np.unique(y)) < 2:
            continue
        res[k] = float(roc_auc_score(y, v))
    res["_n_atk"] = int(y.sum())
    res["_n"] = int(len(y))
    return res


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = sorted(set(E43.M5B) & set(E43.M5A))
    print(f"E74  seeds {seeds}  device {device}")
    print("reusing E43.run_family -- arm scores are produced by E43 unchanged")

    from detection.gnn_model import GraphAutoencoder, NodeScaler
    from exp_m5a_revival import (build_ctx, flow_matrix, MinMax, CtxScaler,
                                 RevivedAE)

    per_seed = {fam: {} for fam in FAMS}
    for sd in seeds:
        gb = torch.load(E43.DET / E43.M5B[sd] if isinstance(E43.M5B[sd], str)
                        else E43.M5B[sd], map_location="cpu", weights_only=True)
        m5b = GraphAutoencoder(in_dim=19)
        m5b.load_state_dict(gb["model"])
        m5b.eval().to(device)
        sc_b = NodeScaler().load_state_dict(gb["scaler"])
        b = torch.load(E43.M5A[sd] if isinstance(E43.M5A[sd], (str, Path))
                       else E43.M5A[sd], map_location="cpu", weights_only=False)
        rev = RevivedAE(b["input_dim"])
        rev.load_state_dict(b["state_dict"])
        rev.eval().to(device)
        ra = {"canon": b["canonical"], "fmm": MinMax(), "csc": CtxScaler()}
        # E43 constructs these then assigns .lo/.hi; MinMax takes no ctor args
        ra["fmm"].lo, ra["fmm"].hi = b["flow_lo"], b["flow_hi"]
        ra["csc"].lo, ra["csc"].hi = b["ctx_lo"], b["ctx_hi"]
        for fam in FAMS:
            recs = E43.run_family(fam, m5b, sc_b, rev, ra, device)
            per_seed[fam][sd] = operators(recs)
            print(f"  seed {sd} {fam:<13s} "
                  + " ".join(f"{k}={v:.3f}" for k, v in per_seed[fam][sd].items()
                             if not k.startswith("_")), flush=True)

    keys = [k for k in per_seed[FAMS and list(FAMS)[0]][seeds[0]]
            if not k.startswith("_")]
    band = {}
    print("\n" + "=" * 96)
    print("E43'S OWN EDGE-LEVEL PIPELINE -- fusion operator, mean +- sd over seeds")
    print("=" * 96)
    hdr = "".join(f"{f[:12]:>16s}" for f in FAMS)
    print(f"{'operator':<16s}{hdr}")
    rows = {}
    for k in keys:
        cells = ""
        vals = []
        for fam in FAMS:
            v = [per_seed[fam][sd][k] for sd in seeds if k in per_seed[fam][sd]]
            if v:
                vals.append(float(np.mean(v)))
                cells += f"{np.mean(v):>10.3f}+-{np.std(v, ddof=1) if len(v)>1 else 0:.3f}"
            else:
                cells += f"{'-':>16s}"
        rows[k] = float(np.mean(vals)) if len(vals) == len(FAMS) else None
        print(f"{k:<16s}{cells}")
    print(f"\n  {'operator':<16s}{'mean over families':>20s}")
    for k in sorted(keys, key=lambda x: -(rows[x] or -1)):
        if rows[k] is not None:
            print(f"  {k:<16s}{rows[k]:>20.4f}")
    OUT.write_text(json.dumps({"per_seed": {f: {str(s): v for s, v in d.items()}
                                            for f, d in per_seed.items()},
                               "family_means": rows, "seeds": seeds},
                              indent=1), encoding="utf-8")
    print(f"\n-> {OUT.name}")


if __name__ == "__main__":
    main()