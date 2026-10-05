"""E83: noise floor and timescale sweep on the one sound target.

WHERE WE STAND
--------------
E80 proved CICIDS's Botnet ceiling is its mislabelled target (perfect per-flow
detector = 0.5169). E81/E82 retracted the CTU-13 host-level 0.9973 because one
integer -- n_flows -- scores 0.9998 on its own. That leaves exactly ONE sound
measurement in the project:

    CTU-13, edge level, 100% label purity, cross-family:  0.6264 / 0.6299

Two things make it useless for progress as it stands.

1. NO NOISE FLOOR. Every number this session has been a single seed. Differences
   below roughly 0.005 are not resolvable, so a +0.003 'gain' is indistinguishable
   from seed luck -- and one result this session was retracted for reading too
   well. Establishing the floor is a precondition for believing anything else.

2. AN UNTESTED TIMESCALE. C2 beaconing is periodic by construction. 60 s windows
   were chosen back on CICIDS for a different dataset and never swept. If the
   signal is periodic, window size is not a hyperparameter, it IS the hypothesis:
   match the window to the beacon period and the signal should appear. E75 ruled
   periodicity out on CICIDS but had only 736 flows; CTU-13 has 23,521 and can
   actually resolve it.

DESIGN
------
Train on Neris benign, test on Rbot botnet. Cross-family and cross-capture, edge
level, within-window rank then pooled (E43's metric) -- which also means the
ranking has already removed raw volume, so a gain here is not another n_flows.

Grid: window_seconds x seed. Reports mean +/- sd over seeds, plus the sd as the
noise floor, so single-run comparisons elsewhere in the archive can be judged.

    python experiments/E83_window_seed_sweep/exp_e83_sweep.py --windows 60 --seeds 0
    python experiments/E83_window_seed_sweep/exp_e83_sweep.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "detection"))
sys.path.insert(0, str(ROOT / "experiments" / "E79_ctu13_transfer"))

from detection.graph_builder import build_graphs                # noqa: E402
from detection.gnn_model import train as ae_train                 # noqa: E402
from exp_e79_transfer import load                                # noqa: E402
from sklearn.metrics import roc_auc_score                        # noqa: E402

OUT = Path(__file__).resolve().parent / "exp_e83_sweep.json"
TR, TE = "Neris", "Rbot"
EPOCHS = 60
# Chosen to span one order of magnitude around the untested 60 s default, and to
# straddle plausible C2 beacon intervals (30 s-300 s is the usual operational band).
DEFAULT_WINDOWS = [10, 30, 60, 120, 300]


def edge_records(model, scaler, d, device, window):
    """Per-edge (y, window) scores. No host-level collapse -- E76's bug."""
    bad = set(d.loc[d["label"] == "Botnet", "src_ip"])
    d = d.copy()
    d["_w"] = (d["_t"] // window).astype(int)
    rows = []
    for i, (_, w) in enumerate(d.groupby("_w")):
        gs = build_graphs(w, window_seconds=window, feature_set="v2")
        if not gs:
            continue
        g = gs[0]
        with torch.no_grad():
            ns = model.node_scores(scaler.transform(g.x).to(device),
                                   g.edge_index.to(device)).cpu().numpy()
        src = np.array([str(h) for h in g.hosts])
        ei = g.edge_index.cpu().numpy()
        rows.append(pd.DataFrame({"y": np.isin(src[ei[0]], list(bad)).astype(int),
                                 "s": ns[ei[0]], "w": i}))
    return pd.concat(rows, ignore_index=True) if rows else None


def edge_auc(R):
    """Within-window rank, then pooled. Tie-safe: rank(pct=True), NOT a double
    argsort -- E78 found exp_e43_fusion_rules.r01 breaks ties by position."""
    if R is None or R["y"].nunique() < 2:
        return None, 0
    rk = R.groupby("w")["s"].rank(pct=True)
    return float(roc_auc_score(R["y"], rk)), int(R["y"].sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", type=int, nargs="*", default=DEFAULT_WINDOWS)
    ap.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2])
    a = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tr, te = load(TR), load(TE)
    ben = tr[tr["label"] == "BENIGN"]
    print(f"train {TR}: {len(ben)} benign flows")
    print(f"test  {TE}: {len(te)} flows, "
          f"{int((te['label']=='Botnet').sum())} botnet")

    res: dict = {"cells": {}, "noise_floor": None}
    if OUT.exists():
        try:
            prev = json.loads(OUT.read_text(encoding="utf-8"))
            res["cells"] = prev.get("cells", {})
            print(f"resuming -- {len(res['cells'])} window size(s) already done")
        except json.JSONDecodeError:
            pass

    for w in a.windows:
        cached = res["cells"].get(str(w), {}).get("aucs", [])
        # Skip only if every requested seed is already present. A weaker guard
        # (all-values-non-None) skipped 60s forever after its first single-seed
        # run, leaving the reference window -- the one every other experiment
        # cites -- without a band.
        if len(cached) >= len(a.seeds):
            print(f"  window {w:>4}s  cached MEAN {res['cells'][str(w)]['mean']} "
                  f"from {len(cached)} seeds")
            continue
        gs = build_graphs(ben, window_seconds=w, feature_set="v2")
        aucs, npos = [], 0
        for sd in a.seeds:
            torch.manual_seed(sd)
            model, scaler, _ = ae_train(gs, epochs=EPOCHS, lr=0.01, device=device,
                                        quiet=True, seed=sd)
            auc, npos = edge_auc(edge_records(model, scaler, te, device, w))
            aucs.append(auc)
            print(f"  window {w:>4}s seed {sd}  AUC {auc:.4f}  "
                  f"(graphs {len(gs)}, pos edges {npos})")
            # Checkpoint after EVERY cell: one cell is 266 s and this box restarts
            # roughly hourly, so a long sweep must never lose completed work.
            res["cells"].setdefault(str(w), {"aucs": []})["aucs"].append(
                None if auc is None else round(auc, 4))
            OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
        arr = np.array([x for x in aucs if x is not None])
        res["cells"][str(w)]["mean"] = round(float(arr.mean()), 4)
        res["cells"][str(w)]["sd"] = (round(float(arr.std(ddof=1)), 4)
                                      if len(arr) > 1 else None)
        OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
        print(f"  window {w:>4}s  MEAN {arr.mean():.4f}  sd "
              f"{arr.std(ddof=1) if len(arr) > 1 else float('nan'):.4f}")

    sds = [c["sd"] for c in res["cells"].values() if c["sd"] is not None]
    if sds:
        res["noise_floor"] = round(float(np.mean(sds)), 4)
        print(f"\nNOISE FLOOR (mean within-cell sd across window sizes): "
              f"{res['noise_floor']:.4f}")
        print("Differences below this between single runs are seed luck.")
    best = max(res["cells"].items(), key=lambda kv: kv[1]["mean"])
    print(f"\nbest window {best[0]}s  mean {best[1]['mean']:.4f} "
          f"(sd {best[1]['sd']})")
    if res["noise_floor"] and best[1]["mean"] <= 0.6264 + res["noise_floor"]:
        print("  -> no window beats the 60 s default beyond the noise floor")
    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"-> {OUT.name}")


if __name__ == "__main__":
    main()