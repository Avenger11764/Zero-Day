"""E95: k=30 across ALL FOUR CTU-13 malware scenarios, with the n_flows control inline.

THE PARTIAL RESULT THAT PROMPTS THIS
------------------------------------
E94 died mid-run but left a cell that matters: on Neris->B44, k=30 scored 0.8039
against k=0's 0.8241. That is a REGRESSION - the only direction so far where more edges
hurt. It is also exactly what E91's crossover predicts, because CTU-13 graphs carry
8-15 edges at k=0 (CICIDS Friday carries 149), so k=30 lands CTU-13 at 69-253 edges,
well below the ~1600-edge point where cosine starts beating random.

That makes "does k=30 help on other attacks" a real question with a possible NO, rather
than a formality. This measures all 12 ordered directions across the four scenarios.

THE n_flows CONTROL IS BUILT IN, NOT DEFERRED
---------------------------------------------
E84 found `n_flows` alone reaches 0.9998 at HOST level on these captures. So a strong
cell here is ambiguous between "the arm works" and "the infected host is chattier than
the benign ones" - the same ambiguity that made E82 retract a 0.9973. Rather than
reporting arm numbers first and checking later, the per-window flow count is computed
alongside every cell. It costs no training and no extra passes over the data, because it
reuses the window iteration the arm already does.

THE CONTROL IS THE INTERESTING PART
------------------------------------
B-44 is the one capture with a second infected host (38.229.70.20, not the shared
147.32.84.165) and 116,887 normal flows. If `n_flows` alone scores near 1.0 on B-44
while the arm scores near 0.8, then the arm is doing something the count cannot, which is
the strongest form of the claim. If both score near 1.0, the cells are measuring volume
and none of the k comparisons on that capture mean what they appear to.

    python experiments/E95_ctu13_all_scenarios/exp_e95_all.py --ks 0 30 --seeds 0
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
sys.path.insert(0, str(ROOT / "experiments" / "E94_ctu13_k30"))

from detection.graph_builder import build_graphs                # noqa: E402
from detection.gnn_model import train as ae_train                 # noqa: E402
from exp_e79_transfer import map_ctu13, WINDOW, EPOCHS           # noqa: E402
from exp_e94_ctu13 import CAPTURES                               # noqa: E402
from sklearn.metrics import roc_auc_score                        # noqa: E402

OUT = Path(__file__).resolve().parent / "exp_e95_all.json"
DATA = ROOT / "data" / "CTU13"


def load_ctu(name):
    f = DATA / CAPTURES[name]
    if not f.exists():
        raise SystemExit(f"missing {f}")
    m = map_ctu13(pd.read_csv(f, low_memory=False))
    ts = pd.to_datetime(m["timestamp"], errors="coerce", format="mixed")
    return m.assign(_t=(ts - ts.min()).dt.total_seconds().fillna(0))


def arm_and_control(model, scaler, d, device, k):
    """One pass over the test capture's windows returning BOTH the arm's per-edge score
    and the pure per-window flow count, so the control is measured on identical records.
    """
    bad = set(d.loc[d["label"] == "Botnet", "src_ip"])
    d = d.copy()
    d["_w"] = (d["_t"] // WINDOW).astype(int)
    arms, ctrls = [], []
    for i, (_, w) in enumerate(d.groupby("_w")):
        gs = build_graphs(w, window_seconds=WINDOW, feature_set="v2", k=k)
        if not gs:
            continue
        g = gs[0]
        with torch.no_grad():
            ns = model.node_scores(scaler.transform(g.x).to(device),
                                   g.edge_index.to(device)).cpu().numpy()
        src = np.array([str(h) for h in g.hosts])
        ei = g.edge_index.cpu().numpy()
        y = np.isin(src[ei[0]], list(bad)).astype(int)
        arms.append(pd.DataFrame({"y": y, "s": ns[ei[0]], "w": i}))
        # Control: this host's flow count in this window. E84's n_flows baseline, on
        # exactly the rows the arm is scored on.
        cnt = w.groupby("src_ip").size()
        ctrls.append(pd.DataFrame({
            "y": np.isin(np.array([str(h) for h in w["src_ip"].unique()]),
                         list(bad)).astype(int),
            "s": cnt.reindex(w["src_ip"].unique()).to_numpy(dtype=float),
            "w": i}))
    A = pd.concat(arms, ignore_index=True)
    C = pd.concat(ctrls, ignore_index=True)
    return (A, int(A["y"].sum())), (C, int(C["y"].sum()))


def score_cell(model, scaler, d, device, k):
    """Score one cell, falling back to CPU if the GPU dies mid-cell.

    A CUDA 'unknown error' killed a long run after 7 cells. The card is a 6GB laptop
    part being asked to handle B-44's 4,010 training graphs and 4.7M test flows, so a
    transient failure here is expected rather than exceptional. The model and scaler
    are moved to CPU for the retry, which is slower but keeps a 24-cell checkpointed
    run from being lost to one bad allocation.
    """
    try:
        return arm_and_control(model, scaler, d, device, k)
    except Exception as exc:                                  # noqa: BLE001
        if "cuda" not in str(exc).lower() and "accelerator" not in type(exc).__name__.lower():
            raise
        print(f"    CUDA failure ({type(exc).__name__}), retrying this cell on CPU",
              flush=True)
        m_cpu = model.to("cpu")
        s_cpu = type(scaler)(log=getattr(scaler, "log", True))
        s_cpu.load_state_dict(scaler.state_dict())
        return arm_and_control(m_cpu, s_cpu, d, torch.device("cpu"), k)


def pooled(R):
    if R is None or R["y"].nunique() < 2:
        return None
    return float(roc_auc_score(R["y"], R.groupby("w")["s"].rank(pct=True)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ks", type=int, nargs="*", default=[0, 30])
    ap.add_argument("--seeds", type=int, nargs="*", default=[0])
    a = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    names = list(CAPTURES)
    data = {n: load_ctu(n) for n in names}
    for n in names:
        d = data[n]
        print(f"{n:6s} {len(d):>9,} flows  botnet {int((d['label']=='Botnet').sum()):>6,}  "
              f"normal {int((d['label']=='BENIGN').sum()):>7,}  "
              f"infected hosts {d.loc[d['label']=='Botnet','src_ip'].nunique()}")

    res: dict = {"cells": {}, "meta": {n: {
        "flows": int(len(data[n])),
        "botnet": int((data[n]["label"] == "Botnet").sum()),
        "normal": int((data[n]["label"] == "BENIGN").sum()),
        "infected_hosts": int(data[n].loc[data[n]["label"] == "Botnet", "src_ip"].nunique()),
    } for n in names}}
    if OUT.exists():
        try:
            prev = json.loads(OUT.read_text(encoding="utf-8"))
            res["cells"] = prev.get("cells", {})
            print(f"resuming -- {len(res['cells'])} cell(s) cached")
        except json.JSONDecodeError:
            pass

    for k in a.ks:
        graphs = {}
        for tr in names:
            ben = data[tr][data[tr]["label"] == "BENIGN"]
            graphs[tr] = build_graphs(ben, window_seconds=WINDOW, feature_set="v2", k=k)
            print(f"k={k} train {tr}: {len(ben):,} benign -> {len(graphs[tr])} graphs, "
                  f"mean edges {np.mean([g.edge_index.shape[1] for g in graphs[tr]]):.0f}")
        for sd in a.seeds:
            for tr in names:
                for te in names:
                    if tr == te:
                        continue
                    key = f"{tr}2{te}_k{k}_s{sd}"
                    if key in res["cells"]:
                        continue
                    torch.manual_seed(sd)
                    model, scaler, _ = ae_train(graphs[tr], epochs=EPOCHS, lr=0.01,
                                                device=device, quiet=True, seed=sd)
                    (A, ap_), (C, cp) = score_cell(model, scaler, data[te],
                                                  device, k)
                    res["cells"][key] = {"arm": round(pooled(A), 4),
                                         "nflows": round(pooled(C), 4),
                                         "pos_edges": ap_, "pos_ctrl_rows": cp}
                    print(f"  {tr:>6s} -> {te:<6s} k={k:<3d} s={sd}  "
                          f"arm {res['cells'][key]['arm']:.4f}   "
                          f"n_flows CONTROL {res['cells'][key]['nflows']:.4f}",
                          flush=True)
                    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")

    print(f"\n{'=' * 74}\nCTU-13 all scenarios, k={a.ks}, arm vs n_flows control")
    print(f"{'=' * 74}")
    print(f"{'direction':<16s}" + "".join(f"{'arm k=' + str(k):>12s}"
                                           for k in a.ks)
          + f"{'ctrl k=' + str(a.ks[-1]):>13s}{'arm-ctrl':>11s}")
    for tr in names:
        for te in names:
            if tr == te:
                continue
            row = f"{tr + '->' + te:<16s}"
            arms, ctrl = [], None
            for k in a.ks:
                v = [res["cells"].get(f"{tr}2{te}_k{k}_s{s}", {}).get("arm")
                     for s in a.seeds]
                v = [x for x in v if x is not None]
                arms.append(sum(v) / len(v) if v else float("nan"))
            cv = [res["cells"].get(f"{tr}2{te}_k{k}_s{s}", {}).get("nflows")
                  for k in a.ks for s in a.seeds]
            cv = [x for x in cv if x is not None]
            ctrl = sum(cv) / len(cv) if cv else float("nan")
            row += "".join(f"{x:>12.4f}" for x in arms) + f"{ctrl:>13.4f}"
            row += f"{arms[-1] - ctrl:>11.4f}"
            print(row)

    print("\nREADING: where arm and n_flows CONTROL are close, the cell is measuring")
    print("volume and the k comparison on that capture does not mean what it looks")
    print("like. Where the arm sits well above the control, it is doing something the")
    print("per-window flow count cannot, which is the claim worth making.")
    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"\n-> {OUT.name}")


if __name__ == "__main__":
    main()