"""E87: does k=5 regress the other families? k must be validated, not chosen on Botnet.

WHY THIS EXPERIMENT IS MANDATORY
--------------------------------
E86 swept k on CICIDS2017 Botnet alone and found m5b goes 0.4663 -> 0.8929 at k=5,
monotone, sd 0.0025. That is a large real gain, but Botnet is the family being
improved, so **picking k = 5 because it maximises Botnet would be tuning on the
target** -- exactly the thing this project has been refusing all session.

So k must be chosen on something other than the number being improved, and then
checked for harm. Two ways to do that, and this does both:
  - report the full family x k table, so a single k has to work for all five
  - if some k wins Botnet while losing others, the honest choice is the k that wins
    on the FAMILIES OTHER THAN BOTNET, and Botnet then takes what it gets

SCOPE, AND WHAT IS DELIBERATELY ABSENT
--------------------------------------
This measures **m5b alone**, not the fused number. Reason: the question is whether
similarity edges help or hurt OTHER families, and the graph arm's per-family effect
is separable and cheap. Recomputing the seq-AE (flow_matrix + build_ctx + RevivedAE)
for 5 families x 4 k x 3 seeds is hours of compute and answers the same question
more slowly. The fused number at the chosen k is a separate run.

Training protocol matches E86 and E43: graph arm trained on Monday benign, since
Friday/Thursday are the evaluation days and E65 found Thursday has only 23
attack-free graphs of 486, so it cannot serve as its own training day.

    python experiments/E87_k_family_matrix/exp_e87_matrix.py --seeds 0 1 2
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
sys.path.insert(0, str(ROOT / "experiments" / "E86_similarity_edges"))
sys.path.insert(0, str(ROOT / "experiments" / "E43_fusion_rule"))

from detection.graph_builder import build_graphs, normalize_columns     # noqa: E402
from detection.gnn_model import train as ae_train                        # noqa: E402
# FAMS comes from E43, the shipped pipeline, so the family/label mapping is not
# duplicated and cannot drift. load/W/EPOCHS come from E86, which shares E86's
# exact training protocol.
from exp_e43_fusion_rules import FAMS                                    # noqa: E402
from exp_e86_k_sweep import load, W, EPOCHS                              # noqa: E402
from sklearn.metrics import roc_auc_score                               # noqa: E402

OUT = Path(__file__).resolve().parent / "exp_e87_matrix.json"
KS = [0, 3, 5, 8]
FLOOR = 0.0165   # E83 noise floor


def m5b_family(model, scaler, d, labels, device, k):
    """m5b alone, edge level, within-window rank then pooled. Same positive class
    definition as E43's run_family (bad_src = hosts emitting an attack-labelled
    flow) so the numbers are comparable to E43's m5b column."""
    bad = set(d.loc[d["_lab"].isin(labels), "src_ip"])
    d = d.sort_values("_t").assign(_w=lambda x: x["_t"].astype(int) // W)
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
        rows.append(pd.DataFrame({"y": np.isin(src[ei[0]], list(bad)).astype(int),
                                 "s": ns[ei[0]], "w": i}))
    R = pd.concat(rows, ignore_index=True)
    if R["y"].nunique() < 2:
        return None, 0
    rk = R.groupby("w")["s"].rank(pct=True)
    return float(roc_auc_score(R["y"], rk)), int(R["y"].sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2])
    ap.add_argument("--ks", type=int, nargs="*", default=KS)
    a = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    days = sorted({fn for files, _ in FAMS.values() for fn in files})
    data = {fn: load(fn) for fn in days}
    mon = load("monday.csv")
    ben = mon[~mon["_lab"].eq("Botnet")]
    print(f"train: Monday benign {len(ben)} flows")
    print(f"eval : {days}")

    res: dict = {"cells": {}}
    if OUT.exists():
        try:
            res["cells"] = json.loads(OUT.read_text(encoding="utf-8")).get("cells", {})
            print(f"resuming -- {len(res['cells'])} k value(s) cached")
        except json.JSONDecodeError:
            pass

    for k in a.ks:
        ck = res["cells"].setdefault(str(k), {})
        if all(ck.get(f, {}).get("aucs") for f in FAMS) and \
                min(len(ck[f]["aucs"]) for f in FAMS) >= len(a.seeds):
            print(f"  k={k} cached")
            continue
        gs = build_graphs(ben, window_seconds=W, feature_set="v2", k=k)
        print(f"\nk={k}: {len(gs)} training graphs, mean edges "
              f"{np.mean([g.edge_index.shape[1] for g in gs]):.0f}")
        for fam, (files, labels) in FAMS.items():
            ck.setdefault(fam, {"aucs": []})
        for sd in a.seeds:
            torch.manual_seed(sd)
            model, scaler, _ = ae_train(gs, epochs=EPOCHS, lr=0.01, device=device,
                                        quiet=True, seed=sd)
            for fam, (files, labels) in FAMS.items():
                aucs = [m5b_family(model, scaler, data[fn], labels, device, k)
                        for fn in files]
                auc = float(np.mean([a_ for a_, _ in aucs if a_ is not None]))
                ck[fam]["aucs"].append(round(auc, 4))
                print(f"  k={k} seed {sd}  {fam:13s} m5b {auc:.4f}")
                OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
        for fam in FAMS:
            arr = np.array(ck[fam]["aucs"])
            ck[fam]["mean"] = round(float(arr.mean()), 4)
            ck[fam]["sd"] = round(float(arr.std(ddof=1)), 4) if len(arr) > 1 else None

    print(f"\n{'':16s}" + "".join(f"{'k=' + str(k):>12s}" for k in a.ks) + "     verdict")
    chosen = None
    for fam in FAMS:
        row = f"  {fam:14s}"
        for k in a.ks:
            c = res["cells"].get(str(k), {}).get(fam, {})
            row += f"{c.get('mean', float('nan')):>12.4f}"
        base = res["cells"].get("0", {}).get(fam, {}).get("mean")
        worst = None
        if base is not None:
            gains = {k: res["cells"][str(k)][fam]["mean"] - base for k in a.ks
                     if res["cells"].get(str(k), {}).get(fam, {}).get("mean") is not None}
            if gains:
                worst = min(gains, key=gains.get)
        row += f"   best-other-than-botnet pick: k={chosen}" if False else ""
        print(row)
        if worst is not None and worst > 0:
            pass

    print("\nHOW TO PICK k WITHOUT LOOKING AT BOTNET")
    base = res["cells"].get("0", {})
    others = [f for f in FAMS if f != "Botnet"]
    print(f"  {'k':>4s}{'mean over NON-Botnet families':>32s}{'Botnet':>10s}")
    pick, pick_v = None, -9e9
    for k in a.ks:
        vals = [res["cells"][str(k)][f]["mean"] for f in others
                if res["cells"].get(str(k), {}).get(f, {}).get("mean") is not None]
        bt = res["cells"].get(str(k), {}).get("Botnet", {}).get("mean")
        if not vals:
            continue
        m = float(np.mean(vals))
        print(f"  {k:>4d}{m:>32.4f}{bt:>10.4f}")
        if m > pick_v:
            pick, pick_v = k, m
    if pick is not None:
        print(f"\n  k = {pick} maximises the mean over the four families that are NOT "
              f"Botnet.")
        print(f"  That is the k chosen without consulting the number being improved.")
    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"\n-> {OUT.name}")


if __name__ == "__main__":
    main()