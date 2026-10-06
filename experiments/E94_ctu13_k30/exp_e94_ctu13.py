"""E94: does the k=30 finding hold on a DIFFERENT DATASET? CTU-13, graph arm only.

WHY THIS TEST EXISTS AND WHY IT IS NARROWER THAN IT LOOKS
----------------------------------------------------------
E92/E93 established k=30 + mean_m5a_rep on CICIDS2017: Botnet 0.7200 -> 0.9660, paired
t=37.9, replicated on 4 benign training days. The open risk was always "this is one
dataset".

The obvious test is CTU-13, which is a different capture, a different labelling scheme
and different malware families. But the full fusion CANNOT run there: E74's twelve
operators require the m5a seq-AE and the reputation arm, and CTU-13 has neither (E79 had
to build its own edge-level harness for exactly this reason). Building both arms on
CTU-13 is a project, not a run.

What CAN run is the graph arm alone -- and that is where the k finding actually lives.
E92's decomposition was:
    repfuse 0.7200 -> 0.9507   (k 0 -> 30)
    mean_m5a_rep beats repfuse by +0.0153
and the k=30 change is worth +0.0351 on the graph arm's own operator. So a cross-dataset
test of `single_m5b` at k=0 vs k=30 is a genuine test of the load-bearing half of the
result, on a dataset with 100% label purity -- which CICIDS does NOT have (E80: 0.57%).

PROTOCOL
--------
CTU-13, Argus .binetflow.2format mapped to the canonical schema by name (E79's
map_ctu13). Benign-only training on the OTHER capture, test on this one -- so every cell
is simultaneously cross-capture and cross-family, never train-and-test on the same
capture. Edge level, within-window rank then pooled (E43's metric, and specifically NOT
the host-level collapse that produced E76's spurious 0.9957).

k in {0, 5, 30}: 0 is the shipped baseline, 5 is what was first shipped, 30 is the
plateau. If k=30 does NOT beat k=0 here, the CICIDS result is a single-dataset artefact
and E92 needs rewording regardless of how good its internal controls were.

    python experiments/E94_ctu13_k30/exp_e94_ctu13.py --ks 0 5 30 --seeds 0 1 2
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
from exp_e79_transfer import load, WINDOW, EPOCHS                 # noqa: E402
from sklearn.metrics import roc_auc_score                        # noqa: E402

OUT = Path(__file__).resolve().parent / "exp_e94_ctu13.json"

# Four captures, verified by reading each file's own labels rather than trusting a
# scenario-to-family table (the CTU-13 README served here is a 482-byte stub).
# Botnet-44 is the valuable one: 2 infected hosts, one of them NOT the shared
# 147.32.84.165, and 116,887 normal flows -- an order of magnitude more benign
# training data than the other three, and the only capture in the project with a
# second infected host.
CAPTURES = {
    "Neris": "CTU-Malware-Capture-Botnet-43_capture20110811.binetflow.2format",
    "B44": "CTU-Malware-Capture-Botnet-44_capture20110812.binetflow.2format",
    "Rbot": "CTU-Malware-Capture-Botnet-45_capture20110815.binetflow.2format",
    "B47": "CTU-Malware-Capture-Botnet-47_capture20110816.binetflow.2format",
}


def load_ctu(name):
    """Resolve a display name to a file, because the new B-44/B-47 captures were
    added after E79's loader was written and E79's CAPTURES dict only knows 43/45."""
    sys.path.insert(0, str(ROOT / "experiments" / "E79_ctu13_transfer"))
    from detection.graph_builder import normalize_columns
    d = ROOT / "data" / "CTU13" / CAPTURES[name]
    if not d.exists():
        raise SystemExit(f"missing capture file {d}")
    raw = pd.read_csv(d, low_memory=False)
    import exp_e79_transfer as E79
    m = E79.map_ctu13(raw)
    ts = pd.to_datetime(m["timestamp"], errors="coerce", format="mixed")
    return m.assign(_t=(ts - ts.min()).dt.total_seconds().fillna(0))


def edge_auc(model, scaler, d, device, k):
    """single_m5b at edge level, within-window rank then pooled."""
    bad = set(d.loc[d["label"] == "Botnet", "src_ip"])
    d = d.copy()
    d["_w"] = (d["_t"] // WINDOW).astype(int)
    rows = []
    for i, (_, win) in enumerate(d.groupby("_w")):
        gs = build_graphs(win, window_seconds=WINDOW, feature_set="v2", k=k)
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
    return float(roc_auc_score(R["y"], R.groupby("w")["s"].rank(pct=True))), \
        int(R["y"].sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ks", type=int, nargs="*", default=[0, 5, 30])
    ap.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2])
    a = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data = {c: load_ctu(c) for c in CAPTURES}
    for c, d in data.items():
        print(f"{c}: {len(d)} flows, botnet {int((d['label']=='Botnet').sum())}, "
              f"benign {int((d['label']=='BENIGN').sum())}, "
              f"infected hosts {d.loc[d['label']=='Botnet','src_ip'].nunique()}")

    res: dict = {"cells": {}}
    if OUT.exists():
        try:
            res["cells"] = json.loads(OUT.read_text(encoding="utf-8")).get("cells", {})
            print(f"resuming -- cached: {sorted(res['cells'])}")
        except json.JSONDecodeError:
            pass

    for k in a.ks:
        print(f"\n{'=' * 72}\nk={k}\n{'=' * 72}")
        # Train graphs are built per k, so cache them per k outside the seed loop.
        graphs = {}
        for tr in CAPTURES:
            ben = data[tr][data[tr]["label"] == "BENIGN"]
            graphs[tr] = build_graphs(ben, window_seconds=WINDOW, feature_set="v2", k=k)
            print(f"  train on {tr} benign: {len(ben)} flows -> "
                  f"{len(graphs[tr])} graphs, mean edges "
                  f"{np.mean([g.edge_index.shape[1] for g in graphs[tr]]):.0f}")
        for sd in a.seeds:
            for tr in CAPTURES:
                te = [c for c in CAPTURES if c != tr][0]
                ck = res["cells"].setdefault(f"{tr}2{te}_k{k}", {"by_seed": {}})
                # KEY BY SEED, not append to a list. The first version appended, and
                # guarded with `len(aucs) >= len(a.seeds)`. Running once with --seeds 0
                # and again with --seeds 0 1 therefore re-ran seed 0 and appended its
                # result a second time, producing two IDENTICAL entries whose sd was
                # exactly 0.0000 - which is not a plausible seed-to-seed agreement and
                # should have been read as a bug immediately rather than as stability.
                # k=5 cells varied (0.8625/0.8699) only because they were fresh in the
                # second invocation.
                if str(sd) in ck["by_seed"]:
                    continue
                torch.manual_seed(sd)
                model, scaler, _ = ae_train(graphs[tr], epochs=EPOCHS, lr=0.01,
                                            device=device, quiet=True, seed=sd)
                auc, npos = edge_auc(model, scaler, data[te], device, k)
                ck["by_seed"][str(sd)] = None if auc is None else round(auc, 4)
                ck["pos_edges"] = npos
                print(f"  seed {sd}  train {tr} -> test {te}  m5b AUC "
                      f"{auc if auc is None else round(auc, 4)}  ({npos} pos edges)",
                      flush=True)
                OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")

    print(f"\n{'=' * 72}\nCTU-13, graph arm (single_m5b), cross-capture + cross-family")
    print(f"{'=' * 72}")
    print(f"{'direction':<18s}" + "".join(f"{'k=' + str(k):>12s}" for k in a.ks)
          + f"{'k30 - k0':>12s}")
    for tr in CAPTURES:
        te = [c for c in CAPTURES if c != tr][0]
        vals = []
        for k in a.ks:
            c = res["cells"].get(f"{tr}2{te}_k{k}", {})
            v = [x for x in c.get("by_seed", {}).values() if x is not None]
            vals.append(float(np.mean(v)) if v else float("nan"))
        d = vals[-1] - vals[0] if len(vals) > 1 else float("nan")
        nseeds = len([x for x in res["cells"].get(f"{tr}2{te}_k{a.ks[-1]}", {})
                      .get("by_seed", {}).values() if x is not None])
        print(f"{tr + '->' + te:<18s}" + "".join(f"{v:>12.4f}" for v in vals)
              + f"{d:>12.4f}   (n={nseeds} seeds)")

    print("\nE91/E92's caveat carries over exactly: this validates the GRAPH ARM half of")
    print("the result on a second dataset. It does NOT validate mean_m5a_rep, which")
    print("needs the seq-AE and reputation arms that CTU-13 does not have.")
    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"\n-> {OUT.name}")


if __name__ == "__main__":
    main()