"""E85: does the feature set add anything over volume? Per-feature ablation.

THE QUESTION E84 LEFT OPEN
--------------------------
E84 showed the graph arm's 0.6264 on CTU-13 is beaten by `n_flows` alone at
0.9018, and that within-window rank amplifies volume rather than removing it. But
CTU-13's edge-level target has ONE positive host, so that comparison is fragile.

The better place to ask is CICIDS2017 Friday, where E84 measured the arm at 0.709
against baselines of 0.5561 (n_flows) / 0.6184 (n_dst) / 0.6155 (proto_entropy).
There the arm DOES beat every baseline by 0.09-0.15. Why? Is that margin real
signal, or is it a side effect of volume that the AE happens to exploit better?

THE TIDY FACT THAT SETS THIS UP
-------------------------------
v2 feature index 2 is `out_flows` -- per-host outgoing flow count in the window.
That IS the `n_flows` baseline E84 scored at 0.5561 on Friday. So the AE's input
vector already contains the baseline, and on CTU-13 the AE scores 0.6264 while its
own input feature 2 scores 0.9018. The AE is not failing to see the baseline; it is
being *destroyed* by the other 18 features, or by its objective.

DESIGN
------
No training. `build_graphs(friday, window=60, feature_set="v2")` returns 483 graphs
whose node features are exactly the rows the edge-level metric ranks over, so the
v2 features can be scored directly under the identical ranking at zero model cost.

Then:
  1. every one of the 19 features standalone, within-window rank then pooled
  2. index 2 cross-checked against E84's independent 0.5561 -- two code paths must
     agree, or one of them is wrong
  3. an unsupervised aggregate of all 19, and the SAME aggregate with index 2
     REMOVED. If the 18 remaining features still beat 0.5561, there is genuine
     non-volume signal in the feature set and the arm's margin is real.

    python experiments/E85_feature_ablation/exp_e85_ablation.py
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

from detection.graph_builder import (build_graphs, node_feature_names,     # noqa: E402
                                     normalize_columns, read_flows)
from sklearn.metrics import roc_auc_score                                # noqa: E402
from sklearn.preprocessing import StandardScaler                        # noqa: E402

OUT = Path(__file__).resolve().parent / "exp_e85_ablation.json"
W = 60


def rows_from_graphs(gs, pos_hosts):
    """Node features for SOURCE nodes only.

    BUG FOUND AND FIXED IN THIS FUNCTION'S FIRST VERSION: it took every entry of
    `g.hosts` as a row. `g.hosts` is src|dst -- verified on Friday window 0, where
    graph hosts == src|dst exactly (18 = 7 src + 13 dst minus 2 shared). Friday has
    only 27 distinct src_ip, so scoring all host slots was scoring DESTINATION nodes
    as if they were sources, which is what produced the impossible 0.9547 for
    out_degree and the 48,528-row row count (vs the correct 5,983).

    A node is a source iff it appears in edge_index[0]. That is the only membership
    test used, rather than comparing to a src_ip set, so it stays correct even if
    build_graph's node bookkeeping changes.
    """
    X, Y, G = [], [], []
    for i, g in enumerate(gs):
        hosts = [str(h) for h in g.hosts]
        ei = g.edge_index.cpu().numpy()
        src_idx = sorted(set(ei[0].tolist()))
        X.append(g.x.cpu().numpy()[src_idx])
        Y.append([1 if hosts[j] in pos_hosts else 0 for j in src_idx])
        G += [i] * len(src_idx)
    return (pd.DataFrame(np.vstack(X), columns=node_feature_names("v2")),
            pd.concat([pd.Series(y) for y in Y], ignore_index=True),
            pd.Series(G, name="_w"))


def auc(F: pd.DataFrame, s: pd.Series) -> float | None:
    """Within-window rank then pooled -- E43's metric. rank(pct=True) is tie-safe;
    a double argsort breaks ties by row position (E78's r01 bug)."""
    y = F["y"].to_numpy()
    if len(set(y.tolist())) < 2:
        return None
    return float(roc_auc_score(y, F["_w"].groupby(F["_w"]).transform(
        lambda _: 0) + s.groupby(F["_w"]).rank(pct=True).to_numpy()))


def main():
    f = normalize_columns(read_flows(ROOT / "data" / "CICIDS2017_improved" / "friday.csv"))
    lab = f["label"].astype(str).str.strip()
    f = f[~lab.str.endswith("- Attempted")].copy()
    lab = f["label"].astype(str).str.strip()
    pos = set(f["src_ip"][lab == "Botnet"])
    f["y"] = f["src_ip"].isin(pos).astype(int)
    print(f"CICIDS2017 Friday, window {W}s, v2 features, no training")

    gs = build_graphs(f, window_seconds=W, feature_set="v2")
    X, y, w = rows_from_graphs(gs, pos)
    F = X.assign(y=y.to_numpy(), _w=w.to_numpy())
    print(f"  {len(gs)} graphs -> {len(F)} (window,host) rows, "
          f"{int(F['y'].sum())} positive, {len(pos)} positive hosts")

    res: dict = {"n_rows": len(F), "n_pos_rows": int(F["y"].sum()),
                 "n_pos_hosts": len(pos), "single_feature": {}, "aggregate": {}}

    print(f"\n{'standalone feature (within-window rank)':<44s}{'AUC':>9s}")
    singles = {}
    for c in X.columns:
        a = auc(F, F[c].astype(float))
        singles[c] = None if a is None else round(a, 4)
        print(f"  {('[' + str(X.columns.get_loc(c)) + '] ').ljust(4)}{c:<40s}{a:>9.4f}")
    res["single_feature"] = singles
    res["out_flows_index"] = int(list(X.columns).index("out_flows"))

    # cross-check against E84's independent n_flows measurement
    e84 = ROOT / "experiments" / "E84_edge_baselines" / "exp_e84_baselines.json"
    if e84.exists():
        v = json.loads(e84.read_text(encoding="utf-8"))
        e = v.get("CICIDS_friday_edge_CONTROL_broken_target", {}).get("n_flows")
        o = singles["out_flows"]
        agree = e is not None and o is not None and abs(e - o) <= 0.005
        print(f"\nCROSS-CHECK  graph_builder out_flows = {o}   "
              f"E84 groupby n_flows = {e}   "
              f"{'AGREE' if agree else 'DISAGREE - one is wrong'}")
        res["cross_check_out_flows_vs_E84"] = {"graph_builder": o, "E84": e,
                                               "agree": bool(agree)}

    # unsupervised aggregate, with and without the volume feature
    Z = StandardScaler().fit_transform(F[X.columns].to_numpy(dtype=float))
    absz = np.abs(Z)
    res["aggregate"]["all_19_mean_absz"] = round(
        float(auc(F, pd.Series(absz.mean(1)))), 4)
    keep = [i for i, c in enumerate(X.columns) if c != "out_flows"]
    res["aggregate"]["drop_out_flows_mean_absz"] = round(
        float(auc(F, pd.Series(absz[:, keep].mean(1)))), 4)

    # rank-mean instead of mean-abs-z, as a second unsupervised readout
    rank = np.column_stack([F[c].groupby(F["_w"]).rank(pct=True).to_numpy()
                            for c in X.columns])
    res["aggregate"]["all_19_mean_rank"] = round(float(auc(F, pd.Series(rank.mean(1)))), 4)
    res["aggregate"]["drop_out_flows_mean_rank"] = round(
        float(auc(F, pd.Series(rank[:, keep].mean(1)))), 4)

    print(f"\n{'unsupervised aggregate (no training)':<44s}{'AUC':>9s}")
    for k, v in res["aggregate"].items():
        print(f"  {k:<42s}{v:>9.4f}")
    print(f"\n  reference: n_flows baseline (E84)          0.5561")
    print(f"  reference: trained graph arm (E43/E82)     0.7090")

    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"\n-> {OUT.name}")


if __name__ == "__main__":
    main()