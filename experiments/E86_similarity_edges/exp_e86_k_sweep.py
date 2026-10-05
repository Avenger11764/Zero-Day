"""E86: switch on the similarity edges. Never run in any experiment to date.

THE GAP
-------
`build_graph(window_df, k=0, ...)` and `build_graphs(df, window_seconds=60, k=0,
...)` both default to k=0, and E43 -- the shipped pipeline -- calls
`build_graphs(w, window_seconds=60, feature_set="v2")` without `k`. So
`add_sim_edges`, the k-nearest-neighbour auxiliary-edge constructor documented in
graph_builder, has NEVER been exercised by a single experiment in this project.

Why it might matter here specifically: the graph arm scores 0.442 on CICIDS2017
Botnet, i.e. BELOW CHANCE (E77), and E85 showed all 19 v2 features are weak
individually (best sign-corrected 0.6979) while untrained aggregates are below
chance. Auxiliary edges change the STRUCTURE an autoencoder reconstructs without
changing any feature, which is the one axis the representation work has never
touched: E71 swept capacity, E72/E73 swept features, E83 swept the timescale.
Structure is the remaining one.

Method: each node additionally connects to its k most cosine-similar peers on
log1p-normalised node features, bidirectionally. Intuition is that a host whose
behaviour vector matches nothing in the benign training set gains few or poor
similarity edges, so reconstruction error rises -- and that is a relational signal
no single feature can express.

DESIGN
------
Train the graph arm on Monday benign, test on Friday Botnet at EDGE level with
within-window rank then pooled (E43's metric). Four k values x 3 seeds.

The k=0 cell is measured IN THIS RUN with this code, so it is the baseline and the
deltas are internally consistent whatever tie-handling convention is used -- which
matters because E78 found exp_e43_fusion_rules.r01 breaks ties by row position.
This script uses rank(pct=True), which does not. Comparing k=0 here against the
0.442 quoted from E43 would mix conventions; comparing k>0 against k=0 here does
not.

    python experiments/E86_similarity_edges/exp_e86_k_sweep.py --seeds 0 1 2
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

from detection.graph_builder import build_graphs, normalize_columns     # noqa: E402
from detection.gnn_model import train as ae_train                        # noqa: E402
from sklearn.metrics import roc_auc_score                               # noqa: E402

OUT = Path(__file__).resolve().parent / "exp_e86_k_sweep.json"
CLEAN = ROOT / "data" / "CICIDS2017_improved"
W, EPOCHS = 60, 60
KS = [0, 1, 3, 5]
FLOOR = 0.0165   # E83's noise floor, cross-family CTU-13. Same order of magnitude;
                 # used only to decide what counts as a delta worth reporting.


def load(fn):
    d = normalize_columns(pd.read_csv(CLEAN / fn, low_memory=True))
    lab = d["label"].astype(str).str.strip()
    d = d[~lab.str.endswith("- Attempted")].copy()
    d = d.assign(_lab=lab)
    ts = pd.to_datetime(d["timestamp"], errors="coerce", format="mixed")
    return d.assign(_t=(ts - ts.min()).dt.total_seconds()).sort_values("_t")


def edge_auc(model, scaler, d, device, k):
    """m5b alone, at edge level. y = source host is one of Friday's infected hosts,
    which is the SAME positive class E80 measured at 0.57% purity. Deliberately
    reproduced rather than replaced -- the whole question is whether structure can
    move an arm that currently sits below chance on this exact target."""
    pos = set(d.loc[d["_lab"] == "Botnet", "src_ip"])
    d = d.assign(_w=(d["_t"] // W).astype(int))
    rows = []
    for i, (_, w) in enumerate(d.groupby("_w")):
        gs = build_graphs(w, window_seconds=W, feature_set="v2", k=k)
        if not gs:
            continue
        g = gs[0]
        with torch.no_grad():
            ns = model.node_scores(scaler.transform(g.x).to(device),
                                   g.edge_index.to(device)).cpu().numpy()
        src = np.array([str(h) for h in g.hosts])
        ei = g.edge_index.cpu().numpy()
        rows.append(pd.DataFrame({"y": np.isin(src[ei[0]], list(pos)).astype(int),
                                 "s": ns[ei[0]], "w": i}))
    R = pd.concat(rows, ignore_index=True)
    rk = R.groupby("w")["s"].rank(pct=True)
    return float(roc_auc_score(R["y"], rk)), int(R["y"].sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2])
    ap.add_argument("--ks", type=int, nargs="*", default=KS)
    a = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mon, fri = load("monday.csv"), load("friday.csv")
    ben = mon[~mon["_lab"].eq("Botnet")]
    print(f"train: Monday benign, {len(ben)} flows")
    print(f"test : Friday, {len(fri)} flows, "
          f"{fri.loc[fri['_lab']=='Botnet','src_ip'].nunique()} infected hosts")

    res: dict = {"cells": {}, "note": "k=0 measured in-run as the baseline"}
    if OUT.exists():
        try:
            res["cells"] = json.loads(OUT.read_text(encoding="utf-8")).get("cells", {})
            print(f"resuming -- {len(res['cells'])} k value(s) cached")
        except json.JSONDecodeError:
            pass

    for k in a.ks:
        cell = res["cells"].setdefault(str(k), {"aucs": []})
        if len(cell["aucs"]) >= len(a.seeds):
            print(f"  k={k}  cached mean {cell['mean']}")
            continue
        gs = build_graphs(ben, window_seconds=W, feature_set="v2", k=k)
        n_aux = sum(max(0, int(g.edge_index.shape[1])
                        - int(g.edge_index.shape[1] > 0)) for g in gs[:1])
        print(f"\nk={k}: {len(gs)} training graphs, "
              f"mean nodes {np.mean([len(g.hosts) for g in gs]):.0f}, "
              f"mean edges {np.mean([g.edge_index.shape[1] for g in gs]):.0f}")
        for sd in a.seeds:
            torch.manual_seed(sd)
            model, scaler, _ = ae_train(gs, epochs=EPOCHS, lr=0.01, device=device,
                                        quiet=True, seed=sd)
            auc, npos = edge_auc(model, scaler, fri, device, k)
            cell["aucs"].append(round(auc, 4))
            cell["pos_edges"] = npos
            print(f"  k={k} seed {sd}  m5b AUC {auc:.4f}")
            OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
        arr = np.array(cell["aucs"])
        cell["mean"] = round(float(arr.mean()), 4)
        cell["sd"] = round(float(arr.std(ddof=1)), 4) if len(arr) > 1 else None

    base = res["cells"].get("0", {}).get("mean")
    print(f"\n{'k':>3s}{'mean':>10s}{'sd':>10s}{'delta vs k=0':>15s}   verdict")
    for k in a.ks:
        c = res["cells"].get(str(k))
        if not c or c.get("mean") is None:
            continue
        dl = c["mean"] - base if base is not None else float("nan")
        if base is None or k == 0:
            v = "baseline"
        elif abs(dl) < FLOOR:
            v = f"below noise floor ({FLOOR})"
        elif dl > 0:
            v = "REAL GAIN"
        else:
            v = "REAL REGRESSION"
        print(f"{k:>3d}{c['mean']:>10.4f}{(c['sd'] if c['sd'] is not None else float('nan')):>10.4f}"
              f"{dl:>15.4f}   {v}")
    print(f"\nE43's k=0 graph arm on this target was 0.442 -- BELOW chance.")
    print("An arm at chance cannot contribute to fusion, so any move off the floor")
    print("is a gain regardless of how small.")
    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"\n-> {OUT.name}")


if __name__ == "__main__":
    main()