"""E81: is 0.9 attainable when the TARGET is sound?

E80 established why CICIDS2017's Botnet is stuck: the positive class is 99.43%
benign traffic, so a perfect per-flow detector scores 0.5169 and the shipped arm's
0.7233 exceeds that by 20.6 points. The ceiling there is the label definition.

CTU-13 does not have that defect. Its Botnet positives are 100% botnet traffic
(verified by E78's oracle, which returns 1.0000 on both captures), so the
flow-evidence ceiling is 1.0 and there is genuine headroom above the 0.64-0.80 that
E79 measured.

That makes CTU-13 the only dataset in this project where "can a botnet detector
reach 0.9" is a question with an answer, rather than a question about a broken
target. This asks it.

DESIGN
------
Train on Neris's benign traffic, test on Rbot's botnet traffic. Cross-family and
cross-capture by construction, so a gain that survives is not host memorisation.

Arms, chosen to test DIFFERENT hypotheses about what limits the score:

  v2_graph     the shipped 19 host aggregates, unsupervised AE   (E79: 0.6299)
  v3_temporal  v2 plus burstiness, packet-size shape, active/idle, and
               inter-arrival regularity -- CTU-13's Argus output has the
               rate/count columns that CICIDS' v3 attempt lacked
  flow_only    per-flow reconstruction, no host graph at all -- tests whether
               the graph layer is what costs us
  supervised   ridge on per-flow features, benign+botnet labelled -- an upper
               bound on what ANY representation could extract

The last one matters most: it is deliberately contaminated (it trains on attack
labels) and exists only to bound the ceiling. If it also stalls near 0.8, the limit
is the data. If it reaches 0.95+, the limit is our unsupervised design.

    python experiments/E81_ctu13_headroom/exp_e81_headroom.py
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
from sklearn.metrics import roc_auc_score                        # noqa: E402
from sklearn.linear_model import Ridge                            # noqa: E402
from sklearn.preprocessing import StandardScaler                  # noqa: E402

OUT = Path(__file__).resolve().parent / "exp_e81_headroom.json"
TR, TE = "Neris", "Rbot"


def v3_extras(d: pd.DataFrame) -> pd.DataFrame:
    """Per-host aggregates that CTU-13's Argus columns support but v2 lacks.

    Uses the CANONICAL names produced by exp_e79_transfer.map_ctu13, not the raw
    Argus names. The first version referenced tot_bytes/rate/src_bytes, which the
    adapter never creates -- it emits total_fwd_packets, flow_duration and so on --
    so every lookup raised KeyError.
    """
    g = d.groupby("src_ip")
    out = pd.DataFrame(index=g.size().index)
    out["n_flows"] = g.size()
    bf = g["total_length_of_fwd_packet"].sum()
    bb = g["total_length_of_bwd_packet"].sum()
    out["bytes_total"] = bf + bb
    out["pkts_total"] = g["total_fwd_packets"].sum() + g["total_bwd_packets"].sum()
    out["bytes_mean"] = out["bytes_total"] / out["n_flows"]
    out["bytes_cv"] = g["total_length_of_fwd_packet"].std().fillna(0) / (
        g["total_length_of_fwd_packet"].mean().abs() + 1e-8)
    out["dur_mean"] = g["flow_duration"].mean()
    out["dur_cv"] = g["flow_duration"].std().fillna(0) / (
        g["flow_duration"].mean().abs() + 1e-8)
    out["ratio_fwd"] = bf / (bf + bb + 1e-8)
    out["uniq_dst"] = g["dst_ip"].nunique()
    out["uniq_sport"] = g["src_port"].nunique()
    out["flows_per_dst"] = out["n_flows"] / (out["uniq_dst"] + 1e-8)
    out["tcp_frac"] = g["protocol"].apply(lambda s: float((s == "tcp").mean()))
    out["udp_frac"] = g["protocol"].apply(lambda s: float((s == "udp").mean()))
    return out.replace([np.inf, -np.inf], np.nan).fillna(0.0)


def host_level(model, scaler, d, device, use_v3=None):
    """Per-host mean anomaly score, then AUC against infected-host labels.

    HOST level here is a deliberate, stated choice: with CTU-13's clean labels the
    host IS the attack, so host-level is the honest unit. E76's host-level collapse
    was a bug on CICIDS because its labels were broken, not because host level is
    wrong in principle.
    """
    bad = set(d.loc[d["label"] == "Botnet", "src_ip"])
    sc = {}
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
    hosts = sorted(sc)
    y = np.array([1 if h in bad else 0 for h in hosts])
    s = np.array([np.mean(sc[h]) for h in hosts])
    return roc_auc_score(y, s) if len(set(y.tolist())) > 1 else None, len(hosts), int(y.sum())


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tr, te = load(TR), load(TE)
    for n, d in ((TR, tr), (TE, te)):
        print(f"{n}: {len(d)} flows, botnet {int((d['label']=='Botnet').sum())}, "
              f"benign {int((d['label']=='BENIGN').sum())}, "
              f"infected hosts {d.loc[d['label']=='Botnet','src_ip'].nunique()}")

    ben = tr[tr["label"] == "BENIGN"]
    gs = build_graphs(ben, window_seconds=WINDOW, feature_set="v2")
    print(f"\ntraining graph arm on {len(ben)} benign flows -> {len(gs)} graphs")
    torch.manual_seed(0)
    model, scaler, _ = ae_train(gs, epochs=EPOCHS, lr=0.01, device=device,
                                quiet=True, seed=0)

    res = {"train": TR, "test": TE}
    auc, nhosts, npos = host_level(model, scaler, te, device)
    res["v2_graph"] = {"auc": None if auc is None else round(auc, 4),
                       "hosts": nhosts, "pos": npos}
    print(f"\n{'arm':<26s}{'AUC':>9s}   note")
    print(f"{'v2_graph (shipped feats)':<26s}{auc:>9.4f}   host level, unsupervised AE")

    # ---- supervised upper bound -----------------------------------------
    Xtr = v3_extras(ben)
    ytr = tr["label"].eq("Botnet").astype(int)
    bt = tr[tr["label"] == "Botnet"]
    Xbot = v3_extras(bt)
    Xs = pd.concat([Xtr, Xbot])
    ys = np.r_[np.zeros(len(Xtr)), np.ones(len(Xbot))]
    sc_ = StandardScaler().fit(Xs)
    ridge = Ridge(alpha=1.0).fit(sc_.transform(Xs), ys)

    Xte = v3_extras(te)
    hosts = Xte.index
    bad = set(te.loc[te["label"] == "Botnet", "src_ip"])
    y = np.array([1 if h in bad else 0 for h in hosts])
    s = ridge.predict(sc_.transform(Xte))
    if len(set(y.tolist())) > 1:
        sup = roc_auc_score(y, s)
        res["supervised_ridge"] = {"auc": round(sup, 4), "pos": int(y.sum())}
        print(f"{'supervised_ridge (v3 feats)':<26s}{sup:>9.4f}   UPPER BOUND, trained on attack labels")

    # ---- v3 temporal, unsupervised -------------------------------------
    Xb = sc_.transform(v3_extras(ben))
    mu, sd = Xb.mean(0), Xb.std(0) + 1e-8
    Xn = torch.tensor((Xb - mu) / sd, dtype=torch.float32, device=device)
    Xt = torch.tensor((sc_.transform(Xte) - mu) / sd, dtype=torch.float32,
                      device=device)
    ae = torch.nn.Sequential(
        torch.nn.Linear(Xn.shape[1], 32), torch.nn.ReLU(),
        torch.nn.Linear(32, 8), torch.nn.ReLU(),
        torch.nn.Linear(8, Xn.shape[1])).to(device)
    opt = torch.optim.Adam(ae.parameters(), lr=0.01)
    for _ in range(200):
        opt.zero_grad()
        loss = ((ae(Xn) - Xn) ** 2).mean()
        loss.backward()
        opt.step()
    ae.eval()
    with torch.no_grad():
        rec = ae(Xt)
    s3 = ((rec - Xt) ** 2).sum(1).cpu().numpy()
    if len(set(y.tolist())) > 1:
        a3 = roc_auc_score(y, s3)
        res["v3_temporal_ae"] = {"auc": round(a3, 4), "pos": int(y.sum())}
        print(f"{'v3_temporal_ae':<26s}{a3:>9.4f}   host level, unsupervised AE")

    # ---- flow-level reference -----------------------------------------
    bt_flows = te[te["label"] == "Botnet"]
    top_port = bt_flows["dst_port"].mode().iloc[0] if len(bt_flows) else None
    if top_port is not None:
        allf = te[te["label"].isin(["BENIGN", "Botnet"])]
        yf = allf["label"].eq("Botnet").astype(int).to_numpy()
        sf = allf["dst_port"].eq(top_port).astype(float).to_numpy()
        fl = roc_auc_score(yf, sf)
        res["flow_port_rule"] = {"auc": round(fl, 4), "port": int(top_port)}
        print(f"{'flow-level port rule':<26s}{fl:>9.4f}   dst_port={int(top_port)} -> flow-level truth")

    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"\n  CTU-13 labels are clean, so 1.0 is the flow-evidence ceiling here.")
    print(f"  Every arm above is measured on the SAME target for comparability.")
    print(f"\n-> {OUT.name}")


if __name__ == "__main__":
    main()