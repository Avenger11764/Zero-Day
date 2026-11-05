"""E91: AUC as a function of EDGE COUNT, cosine vs random. The clean version of E90.

WHAT E90 LEFT UNRESOLVED
------------------------
E90 replaced cosine neighbour selection with uniform-random selection at matched k and
found no advantage for cosine (k=5: cosine 0.8929 vs random 0.9081; k=15: 0.9143 vs
0.9096). That suggests the gain from auxiliary edges is DENSITY, not similarity.

But E90's control was confounded, in a way its own README records: cosine at k=5
produced 832 mean edges and random at k=5 produced 1367, because cosine's mutual
selections collide (A picks B and B picks A is one undirected edge counted twice) while
random picks rarely do. Random received ~1.6x and ~1.9x the edges and still matched, so
the conclusion points the right way -- but it is not a matched comparison and E90 says so.

THE EXPERIMENT THAT FIXES IT
---------------------------
Stop matching on k and match on the quantity that plausibly matters: EDGE COUNT. Sweep
both selection rules over a wide range, record the MEAN EDGE COUNT each configuration
actually produces, then compare the two rules AT equal edge count.

  curves coincide  ->  only density matters; k is a proxy for it and the correct
                      knob is edge count. The similarity framing is fully retired.
  cosine above      ->  neighbour selection matters after all, and E90's confound was
                      hiding a real effect
  random above      ->  selection is worse than arbitrary, which would be a surprise
                      worth chasing

This also finds the optimum the k sweep could not resolve: E86's k=5 vs k=15 gap was
+0.021 against sds of 0.011-0.045, so k is not a usable axis. Edge count is denser and
better sampled, so the curve should be much better determined.

RANDOM k VALUES ARE DELIBERATELY SMALLER THAN COSINE'S. Random needs fewer k to reach a
given edge count (it collides less), so pairing equal k would systematically give random
more edges -- exactly E90's confound. The pairing here is by measured edge count
instead, and the recorded `mean_edges` is what the comparison is made on.

    python experiments/E91_edge_count_sweep/exp_e91_sweep.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "detection"))
sys.path.insert(0, str(ROOT / "experiments" / "E86_similarity_edges"))
sys.path.insert(0, str(ROOT / "experiments" / "E90_random_edge_control"))

import detection.graph_builder as GB                                       # noqa: E402
from detection.gnn_model import train as ae_train                          # noqa: E402
from exp_e86_k_sweep import load, edge_auc, W, EPOCHS                     # noqa: E402
from exp_e90_control import random_sim_edges                         # noqa: E402
from sklearn.metrics import roc_auc_score                                 # noqa: E402

OUT = Path(__file__).resolve().parent / "exp_e91_sweep.json"

# k ranges chosen so the two rules OVERLAP in edge count. E90 measured cosine k=5 ->
# 832 edges and random k=5 -> 1367, so random's k ladder is shifted down by ~2-3x.
COSINE_KS = [1, 2, 3, 5, 8, 12, 20, 30]
RANDOM_KS = [1, 2, 3, 4, 6, 9, 14, 22]


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mon, fri = load("monday.csv"), load("friday.csv")
    ben = mon[~mon["_lab"].eq("Botnet")]
    real = GB.add_sim_edges
    res: dict = {"cells": {}}
    if OUT.exists():
        try:
            res["cells"] = json.loads(OUT.read_text(encoding="utf-8")).get("cells", {})
            print(f"resuming -- {len(res['cells'])} cell(s) cached")
        except json.JSONDecodeError:
            pass

    for mode, ks in (("cosine", COSINE_KS), ("random", RANDOM_KS)):
        GB.add_sim_edges = real if mode == "cosine" else random_sim_edges
        for k in ks:
            ck = res["cells"].setdefault(f"{mode}_{k}", {"aucs": []})
            gs = GB.build_graphs(ben, window_seconds=W, feature_set="v2", k=k)
            ne = float(np.mean([g.edge_index.shape[1] for g in gs]))
            ck["mean_edges"] = round(ne, 1)
            if len(ck["aucs"]) >= 2:
                print(f"  {mode:6s} k={k:<3d} edges {ne:6.0f}  cached "
                      f"{ck['mean']}")
                continue
            for sd in (0, 1):
                torch.manual_seed(sd)
                model, scaler, _ = ae_train(gs, epochs=EPOCHS, lr=0.01,
                                            device=device, quiet=True, seed=sd)
                auc, _ = edge_auc(model, scaler, fri, device, k)
                ck["aucs"].append(round(auc, 4))
                OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
            arr = np.array(ck["aucs"])
            ck["mean"] = round(float(arr.mean()), 4)
            ck["sd"] = (round(float(arr.std(ddof=1)), 4) if len(arr) > 1 else None)
            print(f"  {mode:6s} k={k:<3d} edges {ne:6.0f}  AUC {ck['mean']:.4f} "
                  f"+- {ck['sd']}", flush=True)
    GB.add_sim_edges = real

    cos = sorted([(v["mean_edges"], v["mean"], k) for kk, v in res["cells"].items()
                  if kk.startswith("cosine") and v.get("mean") is not None])
    rnd = sorted([(v["mean_edges"], v["mean"], k) for kk, v in res["cells"].items()
                  if kk.startswith("random") and v.get("mean") is not None])

    print(f"\nAUC vs EDGE COUNT  (Botnet, graph arm, 2 seeds)\n")
    print(f"{'edges':>8s}{'cosine':>18s}{'random':>18s}")
    edge_grid = sorted({e for e, _, _ in cos} | {e for e, _, _ in rnd})
    for e in edge_grid:
        c = next(((a, k) for ee, a, k in cos if abs(ee - e) < 0.05 * e), None)
        r = next(((a, k) for ee, a, k in rnd if abs(ee - e) < 0.05 * e), None)
        cs = f"{c[0]:.4f} (k={c[1]})" if c else "-"
        rs = f"{r[0]:.4f} (k={r[1]})" if r else "-"
        gap = ""
        if c and r:
            g = c[0] - r[0]
            gap = f"   gap {g:+.4f}"
        print(f"{e:>8.0f}{cs:>18s}{rs:>18s}{gap}")

    if cos:
        print(f"\ncosine: best {max(a for _, a, _ in cos):.4f} at "
              f"{max(cos)[0]:.0f} edges (k={max(cos)[2]})")
    if rnd:
        print(f"random: best {max(a for _, a, _ in rnd):.4f} at "
              f"{max(rnd)[0]:.0f} edges (k={max(rnd)[2]})")

    if cos and rnd:
        # Compare at matched edge counts by interpolating each curve onto the other's
        # grid. A positive mean gap means cosine wins after density is accounted for.
        ce = np.array([e for e, _, _ in cos], dtype=float)
        ca = np.array([a for _, a, _ in cos])
        re = np.array([e for e, _, _ in rnd], dtype=float)
        ra = np.array([a for _, a, _ in rnd])
        lo = max(ce.min(), re.min())
        hi = min(ce.max(), re.max())
        grid = np.linspace(lo, hi, 7)
        gi = np.interp(grid, ce, ca) - np.interp(grid, re, ra)
        res["matched_gap"] = {"grid_edges": [round(float(x), 1) for x in grid],
                              "gap": [round(float(x), 4) for x in gi],
                              "mean_gap": round(float(gi.mean()), 4)}
        # The MEAN gap is reported for completeness but MUST NOT be threshold-tested
        # on its own. The first version printed "DENSITY ALONE" because the mean,
        # -0.0109, sat inside the 0.0165 noise floor -- but that mean is a -0.14 effect
        # in the sparse regime cancelling a +0.021 effect in the dense regime. The
        # effect is not small, it reverses sign. So report it per region and let the
        # sign structure decide.
        regions = ((250, 600), (600, 1000), (1000, 1600), (1600, 2500), (2500, 4200))
        res["matched_gap"]["by_region"] = []
        print(f"\nMATCHED-EDGE-COUNT gap BY REGION (cosine - random):")
        for lo, hi in regions:
            g = np.linspace(lo, hi, 5)
            rg = float(np.mean(np.interp(g, ce, ca) - np.interp(g, re, ra)))
            who = "random AHEAD" if rg < 0 else "cosine AHEAD"
            res["matched_gap"]["by_region"].append(
                {"lo": lo, "hi": hi, "gap": round(rg, 4), "ahead": who})
            print(f"  {lo:>5}-{hi:<5} edges  gap {rg:+.4f}   {who}")
        signs = {r["ahead"] for r in res["matched_gap"]["by_region"]}
        if len(signs) > 1:
            print("\n  -> SIGN REVERSAL. Both mechanisms are real and they oppose each")
            print("     other: the selection rule matters, and which rule wins depends")
            print("     on edge budget. Neither 'similarity' nor 'density alone' holds.")
        elif signs == {"random AHEAD"}:
            print("\n  -> RANDOM WINS EVERYWHERE. Selection is worse than arbitrary.")
        else:
            print("\n  -> COSINE WINS EVERYWHERE. Selection matters; E90's confound")
            print("     was hiding a real effect.")
    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"\n-> {OUT.name}")


if __name__ == "__main__":
    main()