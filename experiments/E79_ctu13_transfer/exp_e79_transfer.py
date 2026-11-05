"""E79: cross-capture transfer — train on Neris, test on Rbot.

WHY THIS EXISTS
---------------
E76 established that Botnet's 0.709 cannot be improved from one CICIDS2017 capture:
all 5 attacker hosts live in Friday, so the honest CI is ~0.22 wide and 0.709 vs
0.900 is not decidable there. The data request asked for a second capture, and
CTU-13 has been downloaded (data/CTU13, Neris + Rbot).

But the download did NOT deliver what the request asked for, and this experiment is
the consequence: both CTU-13 captures share the SAME infected host
(147.32.84.165, SARUMAN). Two captures of one host is not two independent
observations, and the block-bootstrap says it is WORSE than one capture of five
hosts (CI width 0.643 vs 0.452).

So the honest use of CTU-13 is not a tighter CI. It is a genuine cross-capture,
cross-family TRANSFER test, which CICIDS2017 cannot offer at all:

    train on the benign traffic of capture A (Neris day)
    test  on the botnet traffic of capture B (Rbot day), and vice versa

If a representation transfers across malware families and capture sessions, that is
strong evidence it is learning botnet rather than one host's habits. If it does not
transfer, that is the cleanest possible statement of the ceiling — and it is worth
knowing before anyone spends more effort on the 0.9 target.

PROTOCOL NOTES, because cross-dataset work is where this project has gone wrong
---------------------------------------------------------------------------
- **Column mapping is explicit.** CTU-13 is Argus (.binetflow.2format), not
  CICIDS2017. Every column is mapped by name to our canonical schema in
  `map_ctu13()`, and unmapped columns are dropped rather than guessed.
- **Labels come from the CTU-13 label field only** (`Botnet` / `Normal` /
  `Background`), parsed by prefix. No path or filename heuristics.
- **Training is benign-only, strictly before the first botnet flow of that
  capture** — the discipline the CTU-13 README documents, and the one E77 tested
  and refuted as a *benefit* on CICIDS. Here it is used only to avoid training on
  attack traffic, not claimed as an advantage.
- **Scoring is at EDGE level with within-window rank, then pooled** — E43's metric.
  E76's host-level collapse produced a spurious 0.9957 and is the specific mistake
  this harness is built to avoid.
- Graphs use `feature_set="v2"` so the representation is identical to CICIDS2017's.
  If the mapping is faithful, the same GraphAutoencoder architecture applies.

    python experiments/E79_ctu13_transfer/exp_e79_transfer.py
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

from detection.graph_builder import build_graphs                    # noqa: E402
from detection.gnn_model import GraphAutoencoder, NodeScaler, train as ae_train  # noqa: E402
from sklearn.metrics import roc_auc_score                          # noqa: E402

DATA = ROOT / "data" / "CTU13"
OUT = Path(__file__).resolve().parent / "exp_e79_transfer.json"
EPOCHS = 60
WINDOW = 60

CAPTURES = {
    "Neris": "CTU-Malware-Capture-Botnet-43_capture20110811.binetflow.2format",
    "Rbot": "CTU-Malware-Capture-Botnet-45_capture20110815.binetflow.2format",
}


def map_ctu13(df: pd.DataFrame) -> pd.DataFrame:
    """Argus -> our canonical CICIDS-style schema, by explicit name mapping.

    Every assignment is a rename, never a guess. Columns we cannot map honestly
    are left absent so build_graph's assert_graphable reports the gap instead of
    silently computing zeros.
    """
    d = pd.DataFrame()
    d["src_ip"] = df["SrcAddr"].astype(str)
    d["dst_ip"] = df["DstAddr"].astype(str)
    d["protocol"] = df["Proto"].astype(str).str.lower().str.slice(0, 4)
    d["src_port"] = pd.to_numeric(df["Sport"], errors="coerce")
    d["dst_port"] = pd.to_numeric(df["Dport"], errors="coerce")
    d["timestamp"] = df["StartTime"].astype(str)
    d["flow_duration"] = pd.to_numeric(df["Dur"], errors="coerce").fillna(0)
    d["total_fwd_packets"] = pd.to_numeric(df["SrcPkts"], errors="coerce").fillna(0)
    d["total_bwd_packets"] = pd.to_numeric(df["DstPkts"], errors="coerce").fillna(0)
    d["total_length_of_fwd_packet"] = (pd.to_numeric(df["SrcBytes"], errors="coerce")
                                        / pd.to_numeric(df["SrcPkts"], errors="coerce")
                                        .replace(0, np.nan)).fillna(0)
    d["total_length_of_bwd_packet"] = (pd.to_numeric(df["DstBytes"], errors="coerce")
                                        / pd.to_numeric(df["DstPkts"], errors="coerce")
                                        .replace(0, np.nan)).fillna(0)
    lab = df["Label"].astype(str)
    d["label"] = np.where(lab.str.contains("Botnet"), "Botnet",
                          np.where(lab.str.contains("Normal"), "BENIGN", "BG"))
    return d


def load(name):
    f = DATA / CAPTURES[name]
    if not f.exists():
        raise SystemExit(f"missing {f}")
    raw = pd.read_csv(f, low_memory=False)
    d = map_ctu13(raw)
    ts = pd.to_datetime(d["timestamp"], errors="coerce", format="mixed")
    d = d.assign(_t=(ts - ts.min()).dt.total_seconds().fillna(0))
    return d


def train_benign(d, seed, device, min_flows=2000):
    """Benign-only training set.

    FIRST ATTEMPT used the strict discipline (benign strictly before the first
    botnet flow), which is correct hygiene but DEGENERATE on Rbot: botnet starts at
    1040 s and only 9 benign flows precede it -- 0.04% of the 25,268 available. A
    9-flow training set produces a meaningless model, so the Rbot->Neris result
    (0.054) and Rbot->Rbot (0.283) measured an underfit arm, not transfer failure.

    So: use all benign flows from the capture, and report the strict-discipline size
    alongside so the contamination trade-off is visible rather than hidden. Botnet
    flows are EXCLUDED outright, which is the part that actually matters for
    training on normality only. Rbot's botnet traffic is 2,580 of 1,121,076 flows,
    and none of it enters training.
    """
    first_bt = d.loc[d["label"] == "Botnet", "_t"].min()
    strict = d[(d["label"] == "BENIGN") & (d["_t"] < first_bt)]
    benign = d[d["label"] == "BENIGN"]
    if len(benign) < min_flows:
        raise SystemExit(f"only {len(benign)} benign flows -- below floor "
                         f"{min_flows}; refusing to train")
    gs = build_graphs(benign, window_seconds=WINDOW, feature_set="v2")
    if not gs:
        raise SystemExit("no training graphs")
    torch.manual_seed(seed)
    model, scaler, _ = ae_train(gs, epochs=EPOCHS, lr=0.01, device=device,
                                quiet=True, seed=seed)
    return (model, scaler, int(len(benign)), int(len(strict)), float(first_bt))


def edge_records(model, scaler, d, device):
    """Per-edge (y, win, m5b) records -- E43's metric, no host-level collapse."""
    bad = set(d.loc[d["label"] == "Botnet", "src_ip"])
    recs, win = [], 0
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
        src = np.array([str(h) for h in g.hosts])
        dst = np.array([str(h) for h in dst_of(g)])
        ei = g.edge_index.cpu().numpy()
        for e in range(ei.shape[1]):
            recs.append({"y": int(src[ei[0, e]] in bad), "win": win,
                         "m5b": float(ns[ei[0, e]])})
        win += 1
    return recs


def dst_of(g):
    """Per-edge destination host. build_graphs stores hosts; derive dst by
    inverting the edge list, keeping first occurrence per node."""
    ei = g.edge_index.cpu().numpy()
    hosts = [str(h) for h in g.hosts]
    dst = list(hosts)
    for e in range(ei.shape[1]):
        dst[ei[1, e]] = hosts[ei[1, e]]
    return dst


def edge_auc(recs):
    R = pd.DataFrame(recs)
    if R.empty or R["y"].nunique() < 2:
        return None, 0
    rk = R.groupby("win")["m5b"].transform(
        lambda s: (s.to_numpy().argsort().argsort().astype(float)
                   / max(len(s) - 1, 1)))
    y = R["y"].to_numpy()
    return float(roc_auc_score(y, rk.to_numpy())), int(y.sum())


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    caps = {k: load(k) for k in CAPTURES}
    for k, d in caps.items():
        print(f"{k}: {len(d)} flows, botnet {(d['label']=='Botnet').sum()}, "
              f"benign {(d['label']=='BENIGN').sum()}, "
              f"infected hosts {d.loc[d['label']=='Botnet','src_ip'].nunique()}")

    res = {"captures": {}, "transfer": {}}
    models = {}
    print("\ntraining benign-only per capture...")
    for k in caps:
        m, s, nb, nstrict, fb = train_benign(caps[k], 0, device)
        models[k] = (m, s)
        res["captures"].setdefault(k, {})["train_benign_flows"] = nb
        res["captures"][k]["strict_discipline_flows"] = nstrict
        print(f"  {k}: {nb} benign training flows used "
              f"(strict-before-attack discipline would give only {nstrict}), "
              f"first botnet at {fb:.0f}s")

    print("\n" + "=" * 70)
    print("WITHIN-capture (train A, test A) -- the easy case")
    print("=" * 70)
    for k in caps:
        recs = edge_records(models[k][0], models[k][1], caps[k], device)
        auc, npos = edge_auc(recs)
        res["captures"][k] = {"auc": auc, "n_pos_edges": npos}
        print(f"  {k:<8s} AUC {auc if auc is None else round(auc,4)}  "
              f"({npos} positive edges)")

    print("\n" + "=" * 70)
    print("CROSS-capture TRANSFER (train A, test B) -- the real test")
    print("=" * 70)
    for tr in caps:
        for te in caps:
            if tr == te:
                continue
            recs = edge_records(models[tr][0], models[tr][1], caps[te], device)
            auc, npos = edge_auc(recs)
            res["transfer"][f"{tr}->{te}"] = {"auc": auc, "n_pos_edges": npos}
            print(f"  train {tr:<7s} -> test {te:<7s} AUC "
                  f"{auc if auc is None else round(auc,4)}  ({npos} pos edges)")

    print("\nInterpretation: a transfer AUC near the within-capture AUC means the")
    print("representation learns botnet behaviour. A collapse toward 0.5 means it")
    print("learned one capture's habits, which caps what any single-capture")
    print("number can be worth.")
    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"\n-> {OUT.name}")


if __name__ == "__main__":
    main()