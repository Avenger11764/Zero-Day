"""E90: is it similarity, or is it just density? A random-edge control at matched k.

THE QUESTION THIS FORCES
------------------------
E86's k sweep is monotone upward and has NOT turned over: m5b goes 0.4663 (k=0) ->
0.8929 (k=5) -> 0.9143 (k=15), with mean edges rising 149 -> 832 -> 2165 over ~137
nodes. Every README so far credits "similarity": a host whose behaviour vector matches
nothing in benign training should gain few or poor nearest-neighbour edges, so its
reconstruction error should rise.

That story has a competing explanation it was never tested against. Adding k edges per
node makes the graph denser and more uniform, and a graph autoencoder reconstructs
dense uniform graphs WELL. So the gain might be density, not similarity -- in which
case the mechanism claim is wrong even though the number is right.

The control is exact and cheap: build the auxiliary edges RANDOMLY instead of by
cosine similarity, at the SAME k, so edge count is identical and only the choice rule
differs. Matched k, matched seed, matched everything else.

  similarity beats random  ->  the mechanism is neighbour selection; the claim holds
  random ~= similarity     ->  the mechanism is density; every README above must be
                              corrected, and k should be treated as a density knob

A third outcome is possible and would be the most interesting: similarity could WIN at
small k and LOSE at large k, which would mean both mechanisms are real and the honest
description is a density term plus a similarity term that density eventually swamps.

WHY THIS MATTERS FOR THE SHIPPED RESULT
---------------------------------------
E89 ships k=5 with Botnet repfuse 0.7200 -> 0.9203. That number is solid regardless --
k=0 reproduces published values, k was chosen on non-Botnet families, sd collapsed to
~0.00. But if the mechanism is density, then the correct description of the change is
"added edges", not "added similarity", and k is an untuned density knob sitting at an
arbitrary point on an unturned curve. Both facts should be in the writeup.

    python experiments/E90_random_edge_control/exp_e90_control.py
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
sys.path.insert(0, str(ROOT / "experiments" / "E86_similarity_edges"))

import detection.graph_builder as GB                                       # noqa: E402
from detection.gnn_model import train as ae_train                          # noqa: E402
from exp_e86_k_sweep import load, edge_auc, W, EPOCHS               # noqa: E402
from sklearn.metrics import roc_auc_score                                 # noqa: E402

OUT = Path(__file__).resolve().parent / "exp_e90_control.json"
MODE = {"aux": None}       # None = library's own cosine add_sim_edges


_RNG_CALLS = {"n": 0}


def random_sim_edges(g, k):
    """Drop-in replacement for add_sim_edges: same signature and same edge count,
    but neighbours chosen uniformly instead of by cosine similarity.

    Same bidirectionality, same no-self-loops, same k -- so the ONLY difference from
    the shipped behaviour is which neighbours get picked.

    The RNG is seeded from a call counter rather than the global NumPy generator, so
    the graph set is reproducible for a given build order and the random condition is
    as deterministic as the cosine one. Without that, the control would carry extra
    untracked variance and the gap could not be read cleanly.
    """
    n = int(g.x.shape[0])
    if n < 2 or k <= 0:
        return g
    rng = np.random.default_rng(_RNG_CALLS["n"])
    _RNG_CALLS["n"] += 1
    src, dst = [], []
    for i in range(n):
        cand = np.delete(np.arange(n), i)
        pick = rng.choice(cand, size=min(k, len(cand)), replace=False)
        src += [i] * len(pick)
        dst += list(pick)
    # Build both directions from the ORIGINAL lists. An earlier version assigned
    # src = src + dst first and then computed dst + src from the already-doubled
    # array, which raises a broadcast error on any graph with edges.
    fwd = np.array(src, dtype=np.int64)
    bwd = np.array(dst, dtype=np.int64)
    s_arr = np.concatenate([fwd, bwd])       # bidirectional, like the original
    d_arr = np.concatenate([bwd, fwd])
    m = s_arr != d_arr
    e = torch.from_numpy(np.vstack([s_arr[m], d_arr[m]]))
    return GB.Data(x=g.x, edge_index=e, edge_attr=torch.zeros(e.shape[1], 2),
                   y=g.y, hosts=g.hosts)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2])
    ap.add_argument("--ks", type=int, nargs="*", default=[5, 15])
    a = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    mon, fri = load("monday.csv"), load("friday.csv")
    ben = mon[~mon["_lab"].eq("Botnet")]
    real = GB.add_sim_edges
    res: dict = {"cells": {}}
    if OUT.exists():
        try:
            res["cells"] = json.loads(OUT.read_text(encoding="utf-8")).get("cells", {})
        except json.JSONDecodeError:
            pass

    for k in a.ks:
        print(f"\n{'=' * 70}\nk={k}: cosine-similar vs random neighbours\n{'=' * 70}")
        for mode in ("cosine", "random"):
            GB.add_sim_edges = real if mode == "cosine" else random_sim_edges
            gs = GB.build_graphs(ben, window_seconds=W, feature_set="v2", k=k)
            ne = float(np.mean([g.edge_index.shape[1] for g in gs]))
            print(f"  {mode:7s} {len(gs)} graphs, mean edges {ne:.0f}")
            cell = res["cells"].setdefault(f"{k}_{mode}", {"aucs": []})
            if len(cell["aucs"]) >= len(a.seeds):
                # A run that crashed after checkpointing aucs but before writing
                # the summary leaves a cell with no 'mean'. Recompute instead of
                # KeyError-ing on a half-written cache entry.
                if "mean" not in cell:
                    arr0 = np.array(cell["aucs"])
                    cell["mean"] = round(float(arr0.mean()), 4)
                    cell["sd"] = (round(float(arr0.std(ddof=1)), 4)
                                  if len(arr0) > 1 else None)
                print(f"    cached mean {cell['mean']}")
                continue
            for sd in a.seeds:
                torch.manual_seed(sd)
                model, scaler, _ = ae_train(gs, epochs=EPOCHS, lr=0.01,
                                            device=device, quiet=True, seed=sd)
                auc, npos = edge_auc(model, scaler, fri, device, k)
                cell["pos_edges"] = npos
                cell["aucs"].append(round(auc, 4))
                print(f"    {mode:7s} seed {sd}  AUC {auc:.4f}", flush=True)
                OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
            arr = np.array(cell["aucs"])
            cell["mean"] = round(float(arr.mean()), 4)
            cell["sd"] = round(float(arr.std(ddof=1)), 4) if len(arr) > 1 else None
            cell["mean_edges"] = round(ne, 1)
        GB.add_sim_edges = real

    print(f"\n{'k':>4s}{'cosine':>12s}{'random':>12s}{'gap':>10s}   verdict")
    for k in a.ks:
        c = res["cells"].get(f"{k}_cosine", {})
        r = res["cells"].get(f"{k}_random", {})
        if c.get("mean") is None or r.get("mean") is None:
            continue
        gap = c["mean"] - r["mean"]
        v = ("SIMILARITY MATTERS" if gap > 0.0165 else
             "DENSITY, NOT SIMILARITY - every mechanism claim must be corrected"
             if gap > -0.0165 else "RANDOM IS BETTER - claim inverted")
        print(f"{k:>4d}{c['mean']:>12.4f}{r['mean']:>12.4f}{gap:>10.4f}   {v}")
    print("\nGap threshold is E83's 0.0165 noise floor. Edge counts are matched by")
    print("construction, so any gap is attributable to WHICH neighbours are chosen.")
    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"\n-> {OUT.name}")


if __name__ == "__main__":
    main()