"""E65: disk cache of per-day CIC-IDS2017 graphs.

E64 had to rebuild all five day-files on every launch (~80s) and E43/E49/E52 had
no cache at all. This builds it once so every later arm shares one representation
and a like-for-like comparison is actually possible.

What is cached, per day:
  graphs      list of torch_geometric Data (x, edge_index, edge_attr, hosts)
  node_label  1 if the node's host sent a non-BENIGN, non-Attempted flow
  families    canonical family names carried by each malicious host
  flow counts before/after the - Attempted filter, as an audit trail

The cache is keyed by (day, window_seconds, feature_set). A mismatch on any of
those three invalidates it, so they are stored in the filename AND re-checked on
load -- a stale cache would silently pair a model with the wrong scaler, which is
the exact class of bug `detection/eval_guards.py` exists to catch.

    python experiments/E65_graph_cache/build_cache.py
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from detection.graph_builder import build_graphs, normalize_columns, read_flows

DATA = ROOT / "data" / "CICIDS2017_improved"
OUTDIR = Path(__file__).resolve().parent / "cache"
DAYS = ["monday", "tuesday", "wednesday", "thursday", "friday"]
WINDOW = 60
FEATURE_SET = "v2"

FAMILY_MAP = {
    "FTP-Patator": "Patator", "SSH-Patator": "Patator",
    "DoS Hulk": "DoS", "DoS GoldenEye": "DoS", "DoS Slowloris": "DoS",
    "DoS Slowhttptest": "DoS", "Heartbleed": "Heartbleed",
    "Infiltration": "Infiltration", "Infiltration - Portscan": "Infiltration",
    "Web Attack - Brute Force": "WebAttacks",
    "Web Attack - XSS": "WebAttacks",
    "Web Attack - SQL Injection": "WebAttacks",
    "Portscan": "PortScan", "DDoS": "DDoS", "Botnet": "Botnet",
}


def cache_path(day: str) -> Path:
    return OUTDIR / f"{day}_w{WINDOW}_{FEATURE_SET}.pt"


def host_families(df):
    out = {}
    lab = df["label"].astype(str).str.strip()
    bad = lab[~lab.str.upper().eq("BENIGN")
              & ~lab.str.contains("Attempted", case=False)]
    for h, name in zip(df.loc[bad.index, "src_ip"], bad):
        fam = FAMILY_MAP.get(name)
        if fam:
            out.setdefault(str(h), set()).add(fam)
    return out


def build_day(day: str) -> dict:
    df = normalize_columns(read_flows(DATA / f"{day}.csv"))
    df["label"] = df["label"].astype(str).str.strip()
    n0 = len(df)
    df = df[~df["label"].str.contains("Attempted", case=False)]
    hf = host_families(df)
    graphs = build_graphs(df, window_seconds=WINDOW, feature_set=FEATURE_SET)
    node_label, node_fam = [], []
    for g in graphs:
        node_label.append(torch.tensor(
            [1 if str(h) in hf else 0 for h in g.hosts], dtype=torch.bool))
        node_fam.append([[] if str(h) not in hf else sorted(hf[str(h)])
                         for h in g.hosts])
    meta = {"day": day, "window": WINDOW, "feature_set": FEATURE_SET,
            "n_features": int(graphs[0].x.shape[1]) if graphs else 0,
            "flows_before_attempted_filter": n0, "flows_after": int(len(df)),
            "graphs": len(graphs), "malicious_hosts": len(hf),
            "malicious_nodes": int(sum(int(l.sum()) for l in node_label)),
            "total_nodes": int(sum(len(l) for l in node_label)),
            "families": sorted({x for s in hf.values() for x in s})}
    return {"graphs": graphs, "node_label": node_label,
            "node_fam": node_fam, "meta": meta}


def main() -> int:
    OUTDIR.mkdir(parents=True, exist_ok=True)
    index = {}
    for day in DAYS:
        cp = cache_path(day)
        t0 = time.time()
        if cp.exists():
            blob = torch.load(cp, weights_only=False)
            if (blob["meta"]["window"] == WINDOW
                    and blob["meta"]["feature_set"] == FEATURE_SET):
                m = blob["meta"]
                print(f"  {day:10s} cached  {m['graphs']:4d} graphs "
                      f"{m['total_nodes']:6d} nodes "
                      f"{m['malicious_nodes']:5d} malicious", flush=True)
                index[day] = m
                continue
            print(f"  {day:10s} STALE cache (window/feature_set differ), "
                  f"rebuilding", flush=True)
        blob = build_day(day)
        tmp = cp.with_suffix(".pt.tmp")
        torch.save(blob, tmp)
        os.replace(tmp, cp)
        m = blob["meta"]
        print(f"  {day:10s} built   {m['graphs']:4d} graphs "
              f"{m['total_nodes']:6d} nodes {m['malicious_nodes']:5d} malicious "
              f"({round(time.time()-t0,1)}s)  families {m['families']}",
              flush=True)
        index[day] = m
    (OUTDIR / "index.json").write_text(json.dumps(index, indent=1),
                                       encoding="utf-8")
    tot = sum(m["total_nodes"] for m in index.values())
    mal = sum(m["malicious_nodes"] for m in index.values())
    print(f"\n  total nodes {tot}, malicious {mal} "
          f"({100*mal/max(tot,1):.2f}%)")
    print(f"  -> {OUTDIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())