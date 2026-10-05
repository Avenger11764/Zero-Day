"""E88: the fused number with k=5, through E43's own shipped pipeline.

E87 established that similarity edges lift m5b on all five families (Botnet
0.4663 -> 0.8929, Infiltration 0.5780 -> 0.8849, WebAttacks 0.4907 -> 0.8251) and
that k=5 is chosen by the mean over the four non-Botnet families, never by Botnet.

But E87 measured m5b in isolation. What ships is E43's OPT2 fused rule --
rank-max of repfuse and noisyor -- and a better single arm does not automatically
give a better fusion. This measures the fused number, which is the only number that
matters for the deliverable.

WHAT IS AND IS NOT TOUCHED
-------------------------
Only two things change versus E43:
  1. the graph arm is retrained per k on Monday benign (E43 ships a checkpoint
     trained the same way, at k=0)
  2. `E43.build_graphs` is monkeypatched to pass k through

Everything else is E43's own code, including its `r01` rank function. That is
deliberate: E78 found r01 breaks ties by row position, but E43's published numbers
were produced with it, so keeping it means the k=0 cell here should REPRODUCE E43's
published values. That reproduction is the harness check -- if k=0 does not match,
this script is wrong and its k=5 numbers mean nothing.

    python experiments/E88_fused_k/exp_e88_fused.py --seeds 0 --ks 0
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
sys.path.insert(0, str(ROOT / "experiments" / "E86_similarity_edges"))

import exp_e43_fusion_rules as E43                                       # noqa: E402
from detection.graph_builder import (build_graphs as _real_build_graphs,   # noqa: E402
                                     normalize_columns)
from detection.gnn_model import GraphAutoencoder, NodeScaler, train as ae_train  # noqa: E402
from exp_m5a_revival import MinMax, CtxScaler, RevivedAE                  # noqa: E402
from exp_e86_k_sweep import load, EPOCHS                                  # noqa: E402

OUT = Path(__file__).resolve().parent / "exp_e88_fused.json"
BEN = "monday.csv"

# E43's PUBLISHED per-arm Botnet numbers, from the table in E43/README.md:
#   Family | m5b   | m5a   | noisyor | repfuse | OPT1   | OPT2   | OPT3
#   Botnet | 0.442 | 0.586 | 0.504   | 0.709   | 0.638  | 0.543  | 0.453
#
# THE FIRST VERSION OF THIS FILE recorded {"Botnet": 0.709} as the published OPT2
# and reported a harness MISMATCH at 0.5394 vs 0.7090. The harness was fine; the
# constant was mislabelled. 0.709 is repfuse, not OPT2, and E43's own OPT2 on Botnet
# is 0.543 -- which is what this harness reproduced (0.5394) at the first attempt.
#
# THE PRODUCTION RULE IS repfuse, per E43's README: "E21 chose `repfuse` as the
# production fusion rule." repfuse fuses the two reputation views and never touches
# m5b, so the shipped Botnet number is independent of the graph arm. That reframes
# E86/E87 entirely -- see the README.
E43_PUB = {"Botnet": {"m5b": 0.442, "m5a": 0.586, "noisyor": 0.504,
                      "repfuse": 0.709, "opt2_rankmax": 0.543}}
E43_PUB_BOTNET_OPT2 = 0.543


def patch_k(k: int):
    """Inject k into E43's graph construction without editing E43."""
    def patched(df, window_seconds, feature_set):
        return _real_build_graphs(df, window_seconds=window_seconds,
                                  feature_set=feature_set, k=k)
    E43.build_graphs = patched


def train_e17(graphs, seed, device, epochs=400, val_frac=0.2, lr=0.01):
    """Faithful replication of E17's val-holdout training loop.

    WHY NOT gnn_model.train: E43's shipped checkpoint was produced by
    exp_e17_retrain_improved.py, whose metadata reads epochs=400, val_frac=0.2.
    With val_frac>0 E17 does NOT call gnn_model.train at all -- it runs its own
    loop: hold out the LAST 20% of windows, MSELoss, Adam, keep the best-val epoch.

    The first version of this script used gnn_model.train(epochs=60) and produced
    Botnet OPT2 0.5583 against E43's published 0.7090. That gap was entirely this
    training-procedure difference, so it is replicated rather than approximated.
    """
    from torch import nn
    import copy
    n_val = max(1, int(len(graphs) * val_frac))
    tr, va = graphs[:-n_val], graphs[-n_val:]
    scaler = NodeScaler(log=True).fit(tr)
    model = GraphAutoencoder(in_dim=tr[0].x.shape[1]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    lf = nn.MSELoss()
    best, best_state = float("inf"), None
    for ep in range(epochs):
        model.train()
        for g in tr:
            x = scaler.transform(g.x).to(device)
            loss = lf(model(x, g.edge_index.to(device)), x)
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = float(np.mean([
                lf(model(scaler.transform(g.x).to(device),
                         g.edge_index.to(device)),
                   scaler.transform(g.x).to(device)).item() for g in va]))
        if vl < best:
            best, best_state = vl, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    model.eval()
    return model, scaler, best, len(tr), len(va)


def load_m5a(sd, device):
    b = torch.load(E43.M5A[sd] if isinstance(E43.M5A[sd], (str, Path)) else E43.M5A[sd],
                   map_location="cpu", weights_only=False)
    rev = RevivedAE(b["input_dim"])
    rev.load_state_dict(b["state_dict"])
    rev.eval().to(device)
    ra = {"canon": b["canonical"], "fmm": MinMax(), "csc": CtxScaler()}
    ra["fmm"].lo, ra["fmm"].hi = b["flow_lo"], b["flow_hi"]
    ra["csc"].lo, ra["csc"].hi = b["ctx_lo"], b["ctx_hi"]
    return rev, ra


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2])
    ap.add_argument("--ks", type=int, nargs="*", default=[0, 5])
    a = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Monday benign, selected EXACTLY as E17 does it: label uppercase-equals
    # "BENIGN" and both endpoints parse as strings. E86/E87 used
    # `label != "Botnet"`, which is a different set and part of why their
    # absolute numbers differ from E43's.
    def _e17_benign():
        from detection.graph_builder import read_flows
        d = normalize_columns(read_flows(ROOT / "data" / "CICIDS2017_improved" / BEN))
        d = d[d["label"].astype(str).str.strip().str.upper() == "BENIGN"]
        return d[d["src_ip"].map(lambda v: isinstance(v, str))
                 & d["dst_ip"].map(lambda v: isinstance(v, str))]

    res: dict = {"cells": {}, "e43_published_opt2": E43_PUB}
    if OUT.exists():
        try:
            res["cells"] = json.loads(OUT.read_text(encoding="utf-8")).get("cells", {})
            print(f"resuming -- k values cached: {list(res['cells'])}")
        except json.JSONDecodeError:
            pass

    for k in a.ks:
        ck = res["cells"].setdefault(str(k), {})
        print(f"\n{'=' * 74}\nk={k}\n{'=' * 74}")
        patch_k(k)
        graphs = _real_build_graphs(_e17_benign(), window_seconds=60,
                                    feature_set="v2", k=k)
        print(f"k={k}: {len(graphs)} Monday benign graphs, mean edges "
              f"{np.mean([g.edge_index.shape[1] for g in graphs]):.0f}")
        for sd in a.seeds:
            if str(sd) in ck:
                print(f"  seed {sd} cached")
                continue
            torch.manual_seed(sd)
            m5b, sc_b, best, ntr, nva = train_e17(graphs, sd, device)
            print(f"  seed {sd} trained: {ntr} train / {nva} val windows, "
                  f"best val {best:.6f}")
            rev, ra = load_m5a(sd, device)
            row = {}
            for fam in E43.FAMS:
                recs = E43.run_family(fam, m5b, sc_b, rev, ra, device)
                for r in recs:
                    r["rep_fuse"] = (r["rep_b"] + r["rep_a"]) / 2.0
                row[fam] = E43.evaluate(recs)
                v = row[fam]
                print(f"  seed {sd} {fam:13s} m5b {v['m5b']:.4f} | repfuse "
                      f"{v['repfuse']:.4f} | noisyor {v['noisyor']:.4f} | OPT2 "
                      f"{v['opt2_rankmax']:.4f}", flush=True)
                OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
            ck[str(sd)] = row
            OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")

    ARMS = ["m5b", "repfuse", "noisyor", "opt2_rankmax"]
    print(f"\n{'family':14s}{'arm':14s}" + "".join(f"{'k=' + str(k):>11s}" for k in a.ks)
          + f"{'delta':>11s}")
    for fam in E43.FAMS:
        for arm in ARMS:
            vals = []
            for k in a.ks:
                cells = res["cells"].get(str(k), {})
                v = [cells[s][fam][arm] for s in cells if fam in cells[s]]
                vals.append(float(np.mean(v)) if v else float("nan"))
            d = vals[-1] - vals[0] if len(vals) > 1 and vals[0] == vals[0] else float("nan")
            print(f"{fam:14s}{arm:14s}" + "".join(f"{v:>11.4f}" for v in vals)
                  + f"{d:>11.4f}")

    if "0" in res["cells"]:
        print("\nHARNESS CHECK vs E43's published Botnet row (E43/README.md):")
        cells = res["cells"]["0"]
        got = {arm: float(np.mean([cells[s]["Botnet"][arm] for s in cells]))
               for arm in E43_PUB["Botnet"]}
        for arm, pub in E43_PUB["Botnet"].items():
            g = got[arm]
            print(f"  {arm:14s} here {g:.4f}   E43 {pub:.3f}   "
                  f"{'MATCH' if abs(g - pub) <= 0.03 else 'MISMATCH'}")
        allok = all(abs(got[a_] - p) <= 0.03 for a_, p in E43_PUB["Botnet"].items())
        print(f"  harness {'VALIDATED' if allok else 'STILL WRONG'}")
    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"\n-> {OUT.name}")


if __name__ == "__main__":
    main()