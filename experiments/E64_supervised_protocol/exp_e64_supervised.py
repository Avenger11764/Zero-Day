"""E64: how much of a "supervised" number is the same-day protocol?

THE QUESTION
------------
A large share of published CIC-IDS2017 results trains a model WITH attack labels
and then tests it on the SAME day-file it trained on. E53 listed that as one of
three reasons no defensible comparison against published numbers exists, but E53
did not MEASURE how much it inflates the score.

This measures it, with our own model, so the answer stops being an assertion:

    For each attack day D:
      train a SUPERVISED node classifier on D (benign + D's attack labels)
      evaluate it on D                -> the same-day number (literature protocol)
      evaluate the SAME model on the other days -> the honest number
      report the gap

If the same-day number is high and the cross-day number collapses, the gap IS the
protocol artifact, quantified rather than argued.

PROTOCOL DETAILS THAT MATTER
----------------------------
- `- Attempted` rows are excluded everywhere, matching the rest of the archive.
  They are a different population and this archive has been bitten by that twice.
- The node scaler is fitted ONCE on the training day and reused unchanged on every
  evaluation day. That reuse is deliberate -- it is the whole point, since a model
  that needed re-normalising per day would not be the same model. Fitting a fresh
  scaler per eval day would silently leak that day's distribution.
- Node label: a host is malicious for family F if some flow with src_ip == host
  carries label F. Matches `evaluate_gnn.malicious_hosts`.
- Per-family ROC-AUC, so results line up with the rest of the archive. Families
  absent from an eval day are NaN, never zero.

    python experiments/E64_supervised_protocol/exp_e64_supervised.py
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from detection.graph_builder import build_graphs, normalize_columns, read_flows
from detection.gnn_model import NodeScaler

DATA = ROOT / "data" / "CICIDS2017_improved"
OUT = Path(__file__).resolve().parent / "exp_e64_supervised.json"
DAYS = ["monday", "tuesday", "wednesday", "thursday", "friday"]
TRAIN_DAYS = ["tuesday", "wednesday", "thursday", "friday"]
WINDOW = 60
EPOCHS = 120
SEEDS = [0, 1, 2]
FAMILY_MAP = {                      # day -> canonical family name
    "FTP-Patator": "Patator", "SSH-Patator": "Patator",
    "DoS Hulk": "DoS", "DoS GoldenEye": "DoS", "DoS Slowloris": "DoS",
    "DoS Slowhttptest": "DoS", "Heartbleed": "Heartbleed",
    "Infiltration": "Infiltration", "Infiltration - Portscan": "Infiltration",
    "Web Attack - Brute Force": "WebAttacks",
    "Web Attack - XSS": "WebAttacks",
    "Web Attack - SQL Injection": "WebAttacks",
    "Portscan": "PortScan", "DDoS": "DDoS", "Botnet": "Botnet",
}

# `--smoke` runs the whole code path on one seed, one train day and a handful of
# epochs, writing to a separate file. Verified before the real run so a long job
# cannot be discovered broken at the end.
if "--smoke" in sys.argv:
    SEEDS = [0]
    TRAIN_DAYS = ["tuesday"]
    EPOCHS = 8
    OUT = Path(__file__).resolve().parent / "exp_e64_SMOKE.json"


# ------------------------------------------------------------------ checkpoint
def load_state() -> dict:
    if OUT.exists():
        try:
            s = json.loads(OUT.read_text(encoding="utf-8"))
            if isinstance(s, dict) and "cells" in s:
                return s
        except Exception:
            print("  !! state unreadable, starting fresh", flush=True)
    return {"cells": {}}


def save_state(s: dict) -> None:
    s["meta"] = {"updated": time.strftime("%Y-%m-%d %H:%M:%S"),
                 "n_cells": len(s["cells"]), "days": DAYS,
                 "train_days": TRAIN_DAYS, "window": WINDOW,
                 "epochs": EPOCHS, "seeds": SEEDS}
    tmp = OUT.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(s, indent=1), encoding="utf-8")
    os.replace(tmp, OUT)


# ------------------------------------------------------------------ data
def host_families(df: pd.DataFrame) -> dict[str, set[str]]:
    """host -> {canonical family} for every NON-BENIGN, non-Attempted flow."""
    out: dict[str, set[str]] = {}
    lab = df["label"].astype(str).str.strip()
    bad = lab[~lab.str.upper().eq("BENIGN") & ~lab.str.contains("Attempted",
                                                                 case=False)]
    for h, name in zip(df.loc[bad.index, "src_ip"], bad):
        fam = FAMILY_MAP.get(name)
        if fam:
            out.setdefault(str(h), set()).add(fam)
    return out


def load_day(day: str):
    df = normalize_columns(read_flows(DATA / f"{day}.csv"))
    df["label"] = df["label"].astype(str).str.strip()
    n0 = len(df)
    keep = ~df["label"].str.contains("Attempted", case=False)
    df = df[keep]
    hf = host_families(df)
    graphs = build_graphs(df, window_seconds=WINDOW)
    ys, fams = [], []
    for g in graphs:
        y, f = [], []
        for h in g.hosts:
            hh = str(h)
            if hh in hf:
                y.append(1)
                f.append(sorted(hf[hh]))
            else:
                y.append(0)
                f.append([])
        ys.append(np.array(y))
        fams.append(f)
    return graphs, ys, fams, {"flows_before_attempted_filter": n0,
                              "flows_after": int(len(df)),
                              "graphs": len(graphs),
                              "malicious_hosts": len(hf),
                              "families": sorted({x for s in hf.values()
                                                  for x in s})}


def benign_mean_score(rows) -> float | None:
    """Mean score on BENIGN nodes of a day. Needs no positives, so it is defined
    even for Monday (zero attacks) and is the cleanest available measure of
    overfitting: a supervised model trained on day D should score D's own benign
    hosts confidently benign, and if Monday's benign hosts score highly the same
    way, that confidence was learned from the training day rather than earned."""
    v = [r[0] for r in rows if r[1] == 0]
    return round(float(np.mean(v)), 4) if v else None


def roc_auc(scores, labels) -> float:
    labels = np.asarray(labels)
    scores = np.asarray(scores, dtype=float)
    pos, neg = labels == 1, labels == 0
    if pos.sum() == 0 or neg.sum() == 0:
        return float("nan")
    r = scores.argsort().argsort() + 1
    return float((r[pos].sum() - pos.sum() * (pos.sum() + 1) / 2)
                 / (pos.sum() * neg.sum()))


# ------------------------------------------------------------------ model
class GCNClf(nn.Module):
    """2-layer GCN node classifier. Same backbone family as the shipped M5b
    encoder so this is a like-for-like swap of AE -> supervised head."""

    def __init__(self, d_in: int, d_h: int = 32):
        super().__init__()
        from torch_geometric.nn import GCNConv
        self.c1 = GCNConv(d_in, d_h)
        self.c2 = GCNConv(d_h, 1)

    def forward(self, x, edge_index):
        h = F.relu(self.c1(x, edge_index))
        return self.c2(h, edge_index).squeeze(-1)


def train_supervised(graphs, ys, scaler, seed, device):
    from torch_geometric.loader import DataLoader
    from torch_geometric.data import Data as GData
    torch.manual_seed(seed)
    np.random.seed(seed)
    ds = []
    for g, y in zip(graphs, ys):
        ds.append(GData(x=scaler.transform(g.x), edge_index=g.edge_index,
                        y=torch.tensor(y, dtype=torch.float32)))
    dl = DataLoader(ds, batch_size=64, shuffle=True)
    model = GCNClf(ds[0].x.shape[1]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
    n_pos = float(sum(float((d.y == 1).sum()) for d in ds))
    n_neg = float(sum(float((d.y == 0).sum()) for d in ds))
    pos_w = torch.tensor([n_neg / max(n_pos, 1.0)])
    for _ in range(EPOCHS):
        model.train()
        for b in dl:
            b = b.to(device)
            opt.zero_grad()
            out = model(b.x, b.edge_index)
            loss = F.binary_cross_entropy_with_logits(
                out, b.y, pos_weight=pos_w.to(device))
            loss.backward()
            opt.step()
    return model


@torch.no_grad()
def score_day(model, graphs, ys, fams, scaler, device):
    """Per-host score, plus per-family and overall labels."""
    from torch_geometric.data import Data as GData
    from torch_geometric.loader import DataLoader
    model.eval()
    ds = [GData(x=scaler.transform(g.x), edge_index=g.edge_index)
          for g in graphs]
    dl = DataLoader(ds, batch_size=256, shuffle=False)
    scores: list[np.ndarray] = []
    for b in dl:
        b = b.to(device)
        scores.append(model(b.x, b.edge_index).cpu().numpy())
    per_graph = np.concatenate(scores) if scores else np.zeros(0)
    out, i = [], 0
    for g, y, f in zip(graphs, ys, fams):
        n = len(y)
        out.append(per_graph[i:i + n])
        i += n
    rows = []
    for s, y, f in zip(out, ys, fams):
        for si, yi, fi in zip(s, y, f):
            rows.append((float(si), int(yi), tuple(fi)))
    return rows


def eval_family(rows, family=None):
    if family is None:
        sc = [r[0] for r in rows]
        lb = [r[1] for r in rows]
    else:
        sc = [r[0] for r in rows if r[1] == 1 and family in r[2]]
        lb = [1] * len(sc)
        sc = sc + [r[0] for r in rows if r[1] == 0]
        lb = lb + [0] * (len(sc) - len(lb))
    return roc_auc(sc, lb)


# ------------------------------------------------------------------ main
def attack_host_census(state) -> dict:
    """How many POSITIVE nodes each day actually offers.

    This is a property of CICIDS2017, not of this script: each day's attacks come
    from a handful of attacker IPs. Per-family AUC at the host level is therefore
    computed against single-digit positives, which is the dominant source of
    variance in the network numbers and is stated wherever they are quoted.
    """
    return {d: state["cells"][f"data|{d}"]["malicious_hosts"]
            for d in DAYS if f"data|{d}" in state["cells"]}


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = load_state()
    print(f"E64  window={WINDOW} epochs={EPOCHS} seeds={SEEDS} device={device}",
          flush=True)
    print(f"  {len(state['cells'])} cell(s) cached", flush=True)
    save_state(state)

    days = {}
    for d in DAYS:
        k = f"data|{d}"
        if k in state["cells"]:
            print(f"  {d}: cached ({state['cells'][k]['graphs']} graphs)",
                  flush=True)
            continue
        t0 = time.time()
        g, y, f, info = load_day(d)
        days[d] = (g, y, f)
        info["load_secs"] = round(time.time() - t0, 1)
        state["cells"][k] = info
        save_state(state)
        print(f"  {d}: {info['graphs']} graphs, {info['malicious_hosts']} "
              f"malicious hosts, families {info['families']} "
              f"({info['load_secs']}s)", flush=True)

    # reload any day we did not keep in memory this launch
    for d in DAYS:
        if d not in days:
            g, y, f, _ = load_day(d)
            days[d] = (g, y, f)

    for td in TRAIN_DAYS:
        for seed in SEEDS:
            ck = f"run|{td}|{seed}"
            if ck in state["cells"]:
                print(f"  {td} seed {seed}: cached", flush=True)
                continue
            g, y, f = days[td]
            scaler = NodeScaler()
            scaler.fit(g)                       # fitted on TRAIN DAY only
            model = train_supervised(g, y, scaler, seed, device)
            row = {"train_day": td, "seed": seed,
                   "eval": {}, "same_day": {}}
            for ed in DAYS:
                eg, ey, ef = days[ed]
                rows = score_day(model, eg, ey, ef, scaler, device)
                fams = state["cells"][f"data|{ed}"]["families"]
                per = {fam: eval_family(rows, fam) for fam in fams}
                per["ALL"] = eval_family(rows, None)
                row["eval"][ed] = {k: (None if np.isnan(v) else round(v, 4))
                                   for k, v in per.items()}
                row["eval"][ed]["_benign_mean_score"] = benign_mean_score(rows)
                row["eval"][ed]["_n_pos"] = int(sum(r[1] for r in rows))
                if ed == td:
                    row["same_day"] = row["eval"][ed]
            state["cells"][ck] = row
            save_state(state)
            sd = row["same_day"].get("ALL")
            print(f"  {td} seed {seed}: same-day ALL "
                  f"{'n/a' if sd is None else f'{sd:.4f}'}  "
                  f"cross-day " + " ".join(
                      f"{d[:3]}={row['eval'][d]['ALL']}"
                      for d in DAYS if d != td), flush=True)

    # ---- summary: the protocol gap -----------------------------------
    print("\n" + "=" * 72)
    print("SUPERVISED: same-day (literature) vs cross-day (honest)")
    print("=" * 72)
    summary = {}
    for td in TRAIN_DAYS:
        runs = [state["cells"][f"run|{td}|{s}"] for s in SEEDS
                if f"run|{td}|{s}" in state["cells"]]
        if not runs:
            continue
        sd = np.array([r["same_day"]["ALL"] for r in runs
                       if r["same_day"].get("ALL") is not None])
        summary[td] = {"same_day_ALL": [round(float(sd.mean()), 4),
                                        round(float(sd.std(ddof=1)), 4)
                                        if len(sd) > 1 else 0.0],
                       "same_day_n": int(len(sd)),
                       "cross_day": {}}
        for ed in DAYS:
            if ed == td:
                continue
            # Monday has ZERO attacks, so ALL-AUC is undefined there. It must be
            # excluded from the gap mean, not carried as NaN -- an unguarded NaN
            # poisons the mean and silently deletes the statistic.
            vals = [r["eval"][ed]["ALL"] for r in runs
                    if r["eval"][ed].get("ALL") is not None]
            ben = [r["eval"][ed].get("_benign_mean_score") for r in runs
                   if r["eval"][ed].get("_benign_mean_score") is not None]
            if vals:
                cd = np.array(vals, dtype=float)
                summary[td]["cross_day"][ed] = {
                    "ALL": [round(float(cd.mean()), 4),
                            round(float(cd.std(ddof=1)), 4) if len(cd) > 1 else 0.0,
                            int(len(cd))],
                    "benign_mean_score": (round(float(np.mean(ben)), 4)
                                          if ben else None)}
            else:
                summary[td]["cross_day"][ed] = {
                    "ALL": None,
                    "benign_mean_score": (round(float(np.mean(ben)), 4)
                                          if ben else None)}
        sdb = [r["same_day"].get("_benign_mean_score") for r in runs
               if r["same_day"].get("_benign_mean_score") is not None]
        summary[td]["same_day_benign_mean"] = (round(float(np.mean(sdb)), 4)
                                              if sdb else None)
        print(f"\n  trained on {td}  ({len(runs)} seeds)")
        print(f"    SAME-DAY  {td:10s} ALL {summary[td]['same_day_ALL'][0]:.4f}"
              f" +- {summary[td]['same_day_ALL'][1]:.4f}"
              f"   benign_mean {summary[td]['same_day_benign_mean']}")
        for ed, v in summary[td]["cross_day"].items():
            bs = v["benign_mean_score"]
            if v["ALL"] is None:
                print(f"    CROSS-DAY {ed:10s} ALL n/a (no attacks that day)"
                      f"        benign_mean {bs}")
            else:
                gap = summary[td]['same_day_ALL'][0] - v["ALL"][0]
                print(f"    CROSS-DAY {ed:10s} ALL {v['ALL'][0]:.4f} "
                      f"+- {v['ALL'][1]:.4f}   gap {gap:+.4f}"
                      f"        benign_mean {bs}")

    gaps = []
    for td, s in summary.items():
        if s["same_day_n"] == len(SEEDS):
            for ed, v in s["cross_day"].items():
                if v["ALL"] is not None and v["ALL"][2] == len(SEEDS):
                    gaps.append(s["same_day_ALL"][0] - v["ALL"][0])
    if gaps:
        print(f"\n  mean same-day advantage across all "
              f"{len(gaps)} (train day, eval day) pairs: "
              f"{np.mean(gaps):+.4f}  (min {min(gaps):+.4f}, "
              f"max {max(gaps):+.4f})")
    state["summary"] = summary
    state["attack_host_census"] = attack_host_census(state)
    print("\n  positive-node census (CICIDS2017 attackers per day):")
    for d, n in state["attack_host_census"].items():
        print(f"    {d:10s} {n} malicious host(s)")
    save_state(state)
    print(f"\n-> {OUT.name}")


if __name__ == "__main__":
    main()