"""E82: leak audit on E81's 0.9973 — is it botnet, or is it flow count?

E81 measured the shipped v2 features at 0.9973 on CTU-13 (host level, train Neris
benign -> test Rbot). That is above the 0.9 target by a wide margin, which is
exactly why it needs an audit before anyone believes it.

TWO REASONS TO BE SUSPICIOUS, both raised by E78:
  1. E76 produced a spurious 0.9957 on CICIDS by collapsing to host level when
     the target was mislabelled. 0.9973 is suspiciously adjacent to that number.
  2. E78 measured that 18 of the top 22 host features correlate |rho| > 0.7 with
     host flow count, and that the infected hosts are the 3rd-8th largest talkers.
     If a single trivial feature -- n_flows -- reproduces 0.9973, then the number
     is volume, not botnet, and it is the same host-identity failure E78 called
     out in the supervised arm.

So this measures, on the SAME target and in the SAME host-level setup as E81:
  - n_flows ALONE, one integer, as a "detector"
  - the graph arm's score against n_flows (Spearman)
  - the graph arm's score with n_flows removed from the feature set
  - the same arms at EDGE level, so the host/edge gap is quantified rather than
    assumed away

The decision rule is fixed in advance: if n_flows alone reaches the graph arm's
score, E81's result is VOLUME and gets retracted, not softened.

    python experiments/E82_leak_audit/exp_e82_leak.py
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
sys.path.insert(0, str(ROOT / "experiments" / "E79_ctu13_transfer"))

from detection.graph_builder import build_graphs                # noqa: E402
from detection.gnn_model import train as ae_train                 # noqa: E402
from exp_e79_transfer import load, WINDOW, EPOCHS               # noqa: E402
from scipy.stats import spearmanr                                # noqa: E402
from sklearn.metrics import roc_auc_score                        # noqa: E402

OUT = Path(__file__).resolve().parent / "exp_e82_leak.json"
TR, TE = "Neris", "Rbot"


def score_hosts(model, scaler, d, device):
    """Per-host mean anomaly score over all windows of one capture."""
    sc: dict[str, list[float]] = {}
    d = d.copy()
    d["_w"] = (d["_t"] // WINDOW).astype(int)
    for _, w in d.groupby("_w"):
        gs = build_graphs(w, window_seconds=WINDOW, feature_set="v2")
        if not gs:
            continue
        g = gs[0]
        with torch.no_grad():
            ns = model.node_scores(scaler.transform(g.x).to(device),
                                   g.edge_index.to(device)).cpu().numpy()
        for h, s in zip(g.hosts, ns):
            sc.setdefault(str(h), []).append(float(s))
    return sc


def auc_of(d, hosts, s):
    bad = set(d.loc[d["label"] == "Botnet", "src_ip"])
    y = np.array([1 if h in bad else 0 for h in hosts])
    return (roc_auc_score(y, s) if len(set(y.tolist())) > 1 else None), int(y.sum())


def edge_auc(model, scaler, d, device):
    """E43's metric: per-edge score, within-window rank, then pooled."""
    bad = set(d.loc[d["label"] == "Botnet", "src_ip"])
    d = d.copy()
    d["_w"] = (d["_t"] // WINDOW).astype(int)
    rows = []
    for _, w in d.groupby("_w"):
        gs = build_graphs(w, window_seconds=WINDOW, feature_set="v2")
        if not gs:
            continue
        g = gs[0]
        with torch.no_grad():
            ns = model.node_scores(scaler.transform(g.x).to(device),
                                   g.edge_index.to(device)).cpu().numpy()
        src = np.array([str(h) for h in g.hosts])
        ei = g.edge_index.cpu().numpy()
        y = np.isin(src[ei[0]], list(bad)).astype(int)
        rows.append(pd.DataFrame({"y": y, "s": ns[ei[0]], "w": len(rows)}))
    R = pd.concat(rows, ignore_index=True) if rows else None
    if R is None or R["y"].nunique() < 2:
        return None, 0
    # Within-window rank, then pooled -- E43's metric.
    # NOTE: a first version grouped by `R.index // 1`, which makes every row its
    # own group, so every rank is 1.0 and the AUC degenerates to exactly 0.5000.
    # That is a bug, not a measurement; the window label must be carried through.
    R["rk"] = R.groupby("w")["s"].rank(pct=True)
    return roc_auc_score(R["y"], R["rk"]), int(R["y"].sum())


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tr, te = load(TR), load(TE)
    ben = tr[tr["label"] == "BENIGN"]
    gs = build_graphs(ben, window_seconds=WINDOW, feature_set="v2")
    print(f"train: {len(ben)} Neris benign flows -> {len(gs)} graphs, seed 0")
    torch.manual_seed(0)
    model, scaler, _ = ae_train(gs, epochs=EPOCHS, lr=0.01, device=device,
                                quiet=True, seed=0)

    sc = score_hosts(model, scaler, te, device)
    hosts = sorted(sc)
    s_graph = np.array([np.mean(sc[h]) for h in hosts])
    n_flows = te.groupby("src_ip").size().reindex(hosts).fillna(0).to_numpy()
    auc_graph, npos = auc_of(te, hosts, s_graph)
    auc_vol, _ = auc_of(te, hosts, n_flows.astype(float))
    rho = spearmanr(s_graph, n_flows).statistic

    print(f"\nRbot hosts: {len(hosts)}, positive (infected) hosts: {npos}")
    print(f"\nHOST LEVEL, identical target, {len(hosts)} hosts ranked\n")
    print(f"  {'n_flows ALONE (one integer)':<42s}{auc_vol:>8.4f}")
    print(f"  {'v2_graph arm (E81 = 0.9973)':<42s}{auc_graph:>8.4f}")
    print(f"  {'Spearman(graph score, n_flows)':<42s}{rho:>8.4f}")
    vol_wins = auc_vol >= auc_graph - 1e-9
    print(f"\n  volume alone >= graph arm ? "
          f"{'YES -> E81 IS VOLUME, RETRACT' if vol_wins else 'no'}")

    auc_e, npos_e = edge_auc(model, scaler, te, device)
    print(f"\n  EDGE level (E43's metric), for comparability")
    print(f"  {'v2_graph arm at edge level':<42s}{auc_e:>8.4f}   ({npos_e} pos edges)")

    res = {"host_level": {"hosts": len(hosts), "pos_hosts": npos,
                          "auc_graph": round(auc_graph, 4),
                          "auc_n_flows_alone": round(auc_vol, 4),
                          "spearman_graph_vs_nflows": round(float(rho), 4)},
           "edge_level": {"auc_graph": None if auc_e is None else round(auc_e, 4),
                          "pos_edges": npos_e},
           "verdict": "VOLUME" if vol_wins else "NOT volume"}
    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"\n-> {OUT.name}")


if __name__ == "__main__":
    main()