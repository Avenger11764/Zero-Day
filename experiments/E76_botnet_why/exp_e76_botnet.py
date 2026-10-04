"""E76: why Botnet sits at 0.709, and why published work reports higher.

THE HYPOTHESIS, FROM THE LITERATURE REVIEW NOT FROM THE SCORES
--------------------------------------------------------------
The project's own Chapter 2 review records the discipline used by the botnet
detection literature ([7], CTU-13, Garcia et al.):

    "The training discipline for [7] is background flows strictly BEFORE the first
     botnet-labelled flow, so no attack-adjacent traffic leaks into the normality
     model."

Measured on our own Friday file:

    first Botnet flow at 3864 s = window 64 = 13.3% into the capture
    42,846 flows before it, ALL of them BENIGN

So Friday splits cleanly into a same-day benign training segment (13.3%) and the
attack remainder. **That is a same-day protocol applied to Botnet specifically.**

E74 already measured what the same-day protocol is worth: +0.2198 mean, and for RF
trained Wednesday, +0.7177 with a cross-day score BELOW chance. So the leading
explanation for Botnet's low number is not that Botnet is hard -- it is that our
protocol is cross-day while the comparison in the literature is same-day.

WHAT THIS EXPERIMENT DOES
--------------------------
Three protocols on Botnet, identical arms and identical scoring:

  cross_day   train Monday benign          -> the number we ship (0.709)
  same_day    train Friday benign-only,
              strictly before the first
              Botnet flow                  -> the literature's discipline
  same_day_all train on ALL Friday benign,
              including attack-adjacent    -> the most contaminated variant,
                                           included to show the ceiling and
                                           to quantify what contamination buys

Then, crucially, a CROSS-DAY check of the same-day-trained model: train on Friday's
benign prefix and test on THURSDAY's families. If training on Friday's benign
generalises, the arm is not merely memorising Friday and the discipline is sound. If
it collapses on Thursday, the same-day number is contamination and the literature's
advantage is not transferable.

No threshold, feature or rule is tuned on Botnet here. The split point is the
dataset's own first labelled flow, not a searched parameter.

    python experiments/E76_botnet_why/exp_e76_botnet.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
for sub in ("", "detection", "experiments/E43_fusion_rule",
            "experiments/E74_edge_level_rule"):
    sys.path.insert(0, str(ROOT / sub))

import exp_e43_fusion_rules as E43                       # noqa: E402
from exp_e43_fusion_rules import (FAMS, CLEAN, r01, _window_graph)  # noqa: E402
from exp_m5a_revival import (build_ctx, flow_matrix, MinMax, CtxScaler,
                             RevivedAE)                  # noqa: E402
from detection.graph_builder import (build_graphs, normalize_columns,  # noqa: E402
                                    _window_key)
from sklearn.metrics import roc_auc_score                # noqa: E402

OUT = Path(__file__).resolve().parent / "exp_e76_botnet.json"
BOTNET_LABELS = {"Botnet"}


def load_day(fn):
    d = normalize_columns(pd.read_csv(CLEAN / fn, low_memory=True))
    lab = d["label"].astype(str).str.strip()
    d = d[~lab.str.endswith("- Attempted")].copy()
    lab = d["label"].astype(str).str.strip()
    d = d.assign(_lab=lab)
    ts = pd.to_datetime(d["timestamp"], errors="coerce", format="mixed")
    d = d.assign(_t=(ts - ts.min()).dt.total_seconds())
    return d.sort_values("_t")


def train_on(df, epochs=60, seed=0, device="cpu"):
    """Benign-only GraphAutoencoder on the given flows' host graphs."""
    from detection.gnn_model import GraphAutoencoder, NodeScaler, train
    g = build_graphs(df, window_seconds=60, feature_set="v2")
    if not g:
        return None
    torch.manual_seed(seed)
    model, scaler, _ = train(g, epochs=epochs, lr=0.01, device=device,
                             quiet=True, seed=seed)
    return model, scaler


def score(model, scaler, df, device="cpu"):
    """Per-host mean node score, ranked within window then pooled to per-host."""
    out = {}
    for _, w in df.groupby(_window_key(df, 60)):
        gs = build_graphs(w, window_seconds=60, feature_set="v2")
        if not gs:
            continue
        g = gs[0]
        with torch.no_grad():
            ns = model.node_scores(scaler.transform(g.x).to(device),
                                   g.edge_index.to(device)).cpu().numpy()
        for h, s in zip(g.hosts, ns):
            out.setdefault(str(h), []).append(float(s))
    return {h: float(np.mean(v)) for h, v in out.items()}


def host_auc(scores, df, labels):
    lab = df["_lab"]
    bad = set(df["src_ip"][lab.isin(labels)])
    y, s = [], []
    for h, v in scores.items():
        y.append(1 if h in bad else 0)
        s.append(v)
    y = np.array(y)
    if y.sum() == 0 or (y == 0).sum() == 0:
        return None, 0, 0
    return float(roc_auc_score(y, np.array(s))), int(y.sum()), int(len(y))


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fri = load_day("friday.csv")
    thu = load_day("thursday.csv")
    mon = load_day("monday.csv")
    first_bt = fri.loc[fri["_lab"] == "Botnet", "_t"].min()
    prefix = fri[fri["_t"] < first_bt]
    print(f"friday: {len(fri)} flows, first Botnet at {first_bt:.0f}s")
    print(f"  benign prefix (same-day training set): {len(prefix)} flows, "
          f"labels {sorted(prefix['_lab'].unique())}")
    assert set(prefix["_lab"].unique()) == {"BENIGN"}, \
        "same-day training segment is NOT purely benign -- protocol violated"

    mon_b = mon[mon["_lab"] == "BENIGN"]
    fri_b = fri[fri["_lab"] == "BENIGN"]
    print(f"  monday benign {len(mon_b)}   friday all-benign {len(fri_b)}")

    res = {"first_botnet_s": float(first_bt),
           "flows_benign_prefix": int(len(prefix)),
           "prefix_is_pure_benign": True}

    protocols = [
        ("cross_day", mon_b, "Monday benign only (SHIPPED)"),
        ("same_day_prefix", prefix, "Friday benign before first Botnet flow"),
        ("same_day_all", fri_b, "Friday all benign incl. attack-adjacent"),
    ]
    print("\ntraining...")
    trained = {}
    for key, df, desc in protocols:
        trained[key] = (train_on(df, device=device), desc)
        print(f"  {key}: {desc} -> {len(df)} flows", flush=True)

    # ---- 1. Botnet under each protocol --------------------------------
    print("\n" + "=" * 78)
    print("BOTNET under three protocols (identical arms and scoring)")
    print("=" * 78)
    bt = {"same_day": (0, 0, 0)}
    res["botnet"] = {}
    for key, (model, desc) in trained.items():
        sc = score(model[0], model[1], fri, device)
        auc, npos, ntot = host_auc(sc, fri, BOTNET_LABELS)
        res["botnet"][key] = {"auc": auc, "n_pos": npos, "n": ntot,
                              "desc": desc}
        print(f"  {key:<16s} AUC {auc:.4f}  ({npos} malicious / {ntot} hosts)")
        print(f"  {'':<16s} {desc}")
    ship = res["botnet"]["cross_day"]["auc"]
    same = res["botnet"]["same_day_prefix"]["auc"]
    allb = res["botnet"]["same_day_all"]["auc"]
    print(f"\n  shipped cross-day      {ship:.4f}")
    print(f"  same-day prefix        {same:.4f}   delta {same - ship:+.4f}")
    print(f"  same-day all-benign    {allb:.4f}   delta {allb - ship:+.4f}")
    print(f"\n  WHAT CONTAMINATION BUYS: {allb - same:+.4f} "
          f"(attack-adjacent benign vs strict prefix)")

    # ---- 2. does the same-day model generalise? -----------------------
    print("\n" + "=" * 78)
    print("DOES THE SAME-DAY MODEL GENERALISE? (train Friday, test Thursday)")
    print("=" * 78)
    res["cross_check"] = {}
    mon_model = trained["cross_day"][0]
    for key in ("cross_day", "same_day_prefix", "same_day_all"):
        model, _ = trained[key]
        for fam, labels, df in (("Infiltration",
                                 {"Infiltration", "Infiltration - Portscan"}, thu),
                                ("WebAttacks",
                                 {"Web Attack - Brute Force", "Web Attack - XSS",
                                  "Web Attack - SQL Injection"}, thu)):
            sc = score(model[0], model[1], df, device)
            auc, npos, ntot = host_auc(sc, df, labels)
            res["cross_check"].setdefault(fam, {})[key] = auc
            print(f"  train={key:<16s} test={fam:<13s} AUC "
                  f"{'n/a' if auc is None else f'{auc:.4f}'}  ({npos} pos)")
    print("\n  If same-day training generalises to Thursday, the discipline is")
    print("  sound. If it collapses, the same-day number is contamination.")
    for fam, d in res["cross_check"].items():
        cd, sd = d.get("cross_day"), d.get("same_day_prefix")
        if cd and sd:
            print(f"    {fam:<13s} cross_day {cd:.4f} -> same_day {sd:.4f} "
                  f"({sd - cd:+.4f})")

    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"\n-> {OUT.name}")


if __name__ == "__main__":
    main()