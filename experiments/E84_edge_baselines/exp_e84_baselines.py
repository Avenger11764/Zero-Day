"""E84: what is 0.6264 made of, if not volume?

THE THREAT TO THE PROJECT'S BEST REMAINING CLAIM
-------------------------------------------------
E82 found n_flows alone scores 0.9998 at HOST level on CTU-13, beating the graph
arm's 0.9973, and retracted the host-level result. E79 separately claimed the
representation generalises across malware families, with 98.6% transfer retention.

E79 survives, and this is why: it measured at EDGE level with within-window rank,
which by construction discards raw volume -- every edge in a window is scored
against the other edges in that same window, so a chatty host cannot win on
chattiness alone. So E79's 0.6299 and E82's 0.6264 are volume-free, and are the
only two sound botnet numbers in the project.

But that leaves a question nobody has asked: the edge-level metric ranks WITHIN a
window, so what is actually producing the 0.1264 above chance? If it is a
volume-like quantity leaking through the ranking (host size, distinct-destination
count, edge count), then the number is the same artefact one level down and the
representation deserves no credit. If it is not, the arm is genuinely reading
something and that is worth stating plainly.

WHAT THIS MEASURES
------------------
Pure-count baselines at edge level, no model, no training -- so each isolates one
scoreable quantity under the exact ranking E43/E79/E82 use:

  n_flows        flows per source host per window. Volume, as the ranking sees it.
  n_dst          distinct destinations per host per window. Reach, not volume.
  n_edges        edges out of that host per window. Degree.
  proto_entropy  protocol mix entropy per host per window.

Run on BOTH datasets. CICIDS is the control: E78 measured its infected hosts as
the 3rd-8th largest talkers while benign 172.16.0.1 carries 254,342 flows, so
volume cannot separate there. If the baselines are ~0.5 on CTU-13 too, the
0.6264 is not any of them.

    python experiments/E84_edge_baselines/exp_e84_baselines.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "detection"))
sys.path.insert(0, str(ROOT / "experiments" / "E79_ctu13_transfer"))

from detection.graph_builder import normalize_columns, read_flows   # noqa: E402
from exp_e79_transfer import load                                    # noqa: E402
from sklearn.metrics import roc_auc_score                            # noqa: E402

OUT = Path(__file__).resolve().parent / "exp_e84_baselines.json"
W = 60  # matches E79/E82/E83 so the numbers are comparable


def entropy(s: pd.Series) -> float:
    p = s.value_counts(normalize=True).to_numpy()
    return float(-(p * np.log(p + 1e-12)).sum())


def edge_frame(d: pd.DataFrame, pos_hosts: set, window: int) -> pd.DataFrame:
    """One row per (window, source host): counts and labels, exactly the rows the
    edge-level metric ranks over."""
    d = d.copy()
    d["_w"] = (d["_t"] // window).astype(int)
    g = d.groupby(["_w", "src_ip"], sort=False)
    out = g.agg(n_flows=("src_ip", "size"),
                n_dst=("dst_ip", "nunique"),
                proto_entropy=("protocol", entropy)).reset_index()
    out["n_edges"] = out["n_flows"]           # each flow is one directed edge here
    out["y"] = out["src_ip"].isin(pos_hosts).astype(int)
    return out


def score(F: pd.DataFrame, col: str) -> tuple[float | None, int]:
    """Within-window rank then pooled -- E43's metric. rank(pct=True) is tie-safe;
    a double argsort breaks ties by row position (E78's r01 bug)."""
    if F["y"].nunique() < 2:
        return None, 0
    rk = F.groupby("_w")[col].rank(pct=True)
    return round(float(roc_auc_score(F["y"], rk)), 4), int(F["y"].sum())


def run(name: str, d: pd.DataFrame) -> dict:
    pos = set(d.loc[d["label"] == "Botnet", "src_ip"])
    F = edge_frame(d, pos, W)
    nb = int(F["n_flows"].sum())
    print(f"\n{name}: {len(d)} flows, {nb} over {len(F)} (window,host) rows, "
          f"{len(pos)} positive host(s)")
    out = {}
    print(f"  {'baseline (no model)':<28s}{'AUC':>9s}")
    for col in ("n_flows", "n_dst", "n_edges", "proto_entropy"):
        a, n = score(F, col)
        out[col] = a
        print(f"  {col:<28s}{(a if a is not None else float('nan')):>9.4f}")
    return out


def main():
    res = {}

    ctu = load("Rbot")
    res["CTU13_Rbot_edge"] = run("CTU-13 Rbot (100% label purity)", ctu)

    f = normalize_columns(read_flows(ROOT / "data" / "CICIDS2017_improved" / "friday.csv"))
    lab = f["label"].astype(str).str.strip()
    f = f[~lab.str.endswith("- Attempted")].copy()
    ts = pd.to_datetime(f["timestamp"], errors="coerce", format="mixed")
    f = f.assign(_t=(ts - ts.min()).dt.total_seconds().fillna(0))
    # Same host-identity positive class E80 measured, so this is the broken target
    # and is here as a CONTROL, not as a candidate benchmark.
    pos = set(f["src_ip"][f["label"].astype(str).str.strip() == "Botnet"])
    f = f.assign(label=np.where(f["src_ip"].isin(pos), "Botnet", f["label"]))
    res["CICIDS_friday_edge_CONTROL_broken_target"] = run(
        "CICIDS2017 Friday (CONTROL - 0.57% pure target)", f)

    print("\nREADING")
    print("  Every baseline here is a pure count, scored under the SAME within-window")
    print("  ranking as the graph arm, with no training. If they sit at ~0.5 on")
    print("  CTU-13 then the arm's 0.6264 is not volume, reach, or degree.")
    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"\n-> {OUT.name}")


if __name__ == "__main__":
    main()