"""E77: the same-day question, answered at EDGE level under E43's own metric.

WHAT E76 GOT WRONG, AND WHY THIS IS THE FIX
-------------------------------------------
E76's first run reported Botnet 0.9957 and appeared to confirm that a same-day
benign prefix explains the gap. It does not. That harness collapsed the evaluation
to HOST level (mean score per host across the whole day) while E43/E74 score at
EDGE level with within-window ranking then pooling. At host level, raw flow count
alone scores 0.8727 on Friday, so the number measured "can we spot busy hosts".

The fix is not a new harness. E43.run_family already takes the graph model and its
scaler as arguments:

    run_family(fam, m5b, sc_b, rev, ra, device)

so retraining the graph arm on a different benign set and passing it in reuses
E43's ENTIRE scoring path unchanged -- same edge records, same within-window rank,
same evaluate. Only the training data of one arm varies. That is the injection
point E76 should have used from the start.

PROTOCOLS, identical scoring, only the graph arm's training data changes
----------------------------------------------------------------------
  cross_day      Monday benign only                    (what we ship, 0.709)
  same_day_prefix Friday benign strictly BEFORE the first Botnet flow
                 -- the discipline the botnet literature uses ([7], CTU-13)
  same_day_all   all Friday benign, attack-adjacent included

Also measured, because it decides whether "same-day" is even a fair description of
the literature: how much of each same-day set overlaps the test window range.

    python experiments/E77_botnet_sameday_edge/exp_e77_edge.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
for sub in ("", "detection", "experiments/E43_fusion_rule"):
    sys.path.insert(0, str(ROOT / sub))

import exp_e43_fusion_rules as E43                       # noqa: E402
from exp_e43_fusion_rules import CLEAN, r01             # noqa: E402
from exp_m5a_revival import (build_ctx, flow_matrix, MinMax, CtxScaler,
                             RevivedAE)                  # noqa: E402
from detection.graph_builder import build_graphs, normalize_columns  # noqa: E402
from detection.gnn_model import GraphAutoencoder, NodeScaler, train as ae_train  # noqa: E402
from sklearn.metrics import roc_auc_score                # noqa: E402

OUT = Path(__file__).resolve().parent / "exp_e77_edge.json"
BT = {"Botnet"}
EPOCHS = 60


def load(fn):
    d = normalize_columns(pd.read_csv(CLEAN / fn, low_memory=True))
    lab = d["label"].astype(str).str.strip()
    d = d[~lab.str.endswith("- Attempted")].copy()
    d = d.assign(_lab=lab)
    ts = pd.to_datetime(d["timestamp"], errors="coerce", format="mixed")
    return d.assign(_t=(ts - ts.min()).dt.total_seconds()).sort_values("_t")


def train_graph_arm(benign_df, seed, device):
    """Retrain M5b on the given benign flows. Returns (model, scaler)."""
    gs = build_graphs(benign_df, window_seconds=60, feature_set="v2")
    if not gs:
        raise SystemExit("no graphs in training set")
    torch.manual_seed(seed)
    return ae_train(gs, epochs=EPOCHS, lr=0.01, device=device, quiet=True,
                    seed=seed)[:2]


def edge_auc(recs):
    """E43's own operator set, on E43's own records. No host-level collapse."""
    for r in recs:
        r["rep_fuse"] = (r["rep_b"] + r["rep_a"]) / 2.0
    R = pd.DataFrame(recs).reset_index(drop=True)
    E43.require_window_groups(R["win"].to_numpy(), len(R),
                              context="E77 rank groups")
    rk = lambda c: R.groupby("win")[c].transform(          # noqa: E731
        lambda s: r01(s.to_numpy()))
    m5b, m5a, rep = rk("m5b"), rk("m5a"), rk("rep_fuse")
    y = R["y"].to_numpy()
    out = {"m5b": m5b.to_numpy(), "m5a": m5a.to_numpy(),
           "repfuse": rep.to_numpy(),
           "mean3": ((m5b + m5a + rep) / 3).to_numpy(),
           "max2": np.maximum(m5b, m5a).to_numpy()}
    return {k: (float(roc_auc_score(y, v)) if len(np.unique(y)) > 1
                else None) for k, v in out.items()}


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = sorted(set(E43.M5B) & set(E43.M5A))
    fri, mon = load("friday.csv"), load("monday.csv")
    first_bt = fri.loc[fri["_lab"] == "Botnet", "_t"].min()
    prefix = fri[fri["_t"] < first_bt]
    assert set(prefix["_lab"].unique()) == {"BENIGN"}, "prefix not pure benign"
    sets = {
        "cross_day": (mon[mon["_lab"] == "BENIGN"], "Monday benign (SHIPPED)"),
        "same_day_prefix": (prefix, "Friday benign before first Botnet flow"),
        "same_day_all": (fri[fri["_lab"] == "BENIGN"], "Friday all benign"),
    }
    print(f"first Botnet flow {first_bt:.0f}s = window {first_bt/60:.0f}")
    for k, (df, d) in sets.items():
        print(f"  {k:<16s} {len(df):>7d} flows  span {df['_t'].min():.0f}-"
              f"{df['_t'].max():.0f}s  {d}")

    # how much of each training set lies in the same window range as the test?
    print("\nOVERLAP: fraction of training flows inside Friday's window range "
          f"[0, {fri['_t'].max():.0f}]s")
    for k, (df, _) in sets.items():
        inside = float((df["_t"] <= fri["_t"].max()).mean())
        print(f"  {k:<16s} {inside:.3f}")

    res = {"overlap": {}, "botnet": {}}
    print("\n" + "=" * 74)
    print("BOTNET at EDGE level, E43's metric (mean over seeds)")
    print("=" * 74)
    for key, (df, desc) in sets.items():
        res["overlap"][key] = float((df["_t"] <= fri["_t"].max()).mean())
        per = []
        for sd in seeds:
            gb = torch.load(E43.DET / E43.M5B[sd] if isinstance(E43.M5B[sd], str)
                            else E43.M5B[sd], map_location="cpu",
                            weights_only=True)
            if key == "cross_day":
                m5b = GraphAutoencoder(in_dim=19)
                m5b.load_state_dict(gb["model"])
                m5b.eval().to(device)
                sc_b = NodeScaler().load_state_dict(gb["scaler"])
            else:
                m5b, sc_b = train_graph_arm(df, sd, device)
                m5b.eval()
            b = torch.load(E43.M5A[sd] if isinstance(E43.M5A[sd], (str, Path))
                           else E43.M5A[sd], map_location="cpu",
                           weights_only=False)
            rev = RevivedAE(b["input_dim"])
            rev.load_state_dict(b["state_dict"])
            rev.eval().to(device)
            ra = {"canon": b["canonical"], "fmm": MinMax(), "csc": CtxScaler()}
            ra["fmm"].lo, ra["fmm"].hi = b["flow_lo"], b["flow_hi"]
            ra["csc"].lo, ra["csc"].hi = b["ctx_lo"], b["ctx_hi"]
            recs = E43.run_family("Botnet", m5b, sc_b, rev, ra, device)
            per.append(edge_auc(recs))
        agg = {k: round(float(np.mean([p[k] for p in per
                                       if p[k] is not None])), 4)
               for k in per[0] if per[0][k] is not None}
        sd_ = {k: round(float(np.std([p[k] for p in per
                                      if p[k] is not None], ddof=1)), 4)
               for k in agg} if len(per) > 1 else {k: 0.0 for k in agg}
        res["botnet"][key] = {"desc": desc, "auc": agg, "sd": sd_}
        print(f"  {key:<16s} " + "  ".join(
            f"{k}={agg[k]:.4f}+-{sd_[k]:.4f}" for k in agg))

    ship = res["botnet"]["cross_day"]["auc"]
    print(f"\n  shipped cross-day repfuse      {ship['repfuse']:.4f}")
    for k in ("same_day_prefix", "same_day_all"):
        d_ = res["botnet"][k]["auc"]["repfuse"] - ship["repfuse"]
        print(f"  {k:<25s} {res['botnet'][k]['auc']['repfuse']:.4f}  "
              f"delta {d_:+.4f}")
    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"\n-> {OUT.name}")


if __name__ == "__main__":
    main()