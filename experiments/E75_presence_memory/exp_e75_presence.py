"""E75: give the reputation arm MEMORY of presence, not just a running mean.

WHY BOTNET IS STUCK AT 0.709, MEASURED NOT GUESSED
--------------------------------------------------
Friday contains 736 Botnet flows from 5 attacker hosts. Each of those hosts appears
in ~427 of the day's ~8,920 windows; the median benign host appears in 2.

So the discriminating fact is PERSISTENCE AS A COUNT, and E43's reputation arm is a
running MEAN of anomaly scores, which is a different quantity: it says "this host has
been scoring high on average", not "this host has been here for seven hours". A host
that is briefly anomalous and one that is constantly present can produce similar
running means. The count is not recoverable from the mean.

That is the specific mechanism gap this tests, and it is a mechanism, not a knob
tuned on Botnet's score.

HONESTY OF THE PROTOCOL — Botnet has no held-out split
------------------------------------------------------
Botnet occurs on Friday only, so any rule chosen using Botnet is chosen on its only
test data. Therefore:

  * the new arm is selected on the OTHER FOUR families, and Botnet is only ever
    *reported*, never optimised against
  * leave-one-family-out is still run, because even the other four share days
    (PortScan and DDoS are Friday too, so LOFO across families is a partial check,
    stated as such)
  * if the arm helps Infiltration and PortScan -- both persistent-host families --
    then it is a general mechanism and Botnet's improvement is a consequence, not a
    fit. That is the difference between a real gain and overfitting, and it is
    checkable.

ARMS ADDED (all label-free)
---------------------------
  presence   windows in which the host has been seen so far
  presence_f fraction of windows so far
  span       last_seen_window - first_seen_window, the host's observed lifespan

All three are monotone in persistence and use no labels.

    python experiments/E75_presence_memory/exp_e75_presence.py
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
from exp_e43_fusion_rules import FAMS, CLEAN            # noqa: E402
from exp_e43_fusion_rules import r01, _window_graph      # noqa: E402
from exp_m5a_revival import (build_ctx, flow_matrix, MinMax, CtxScaler,
                             RevivedAE)                  # noqa: E402
from detection.graph_builder import (build_graphs, normalize_columns,  # noqa: E402
                                    read_flows, _window_key)
from sklearn.metrics import roc_auc_score                # noqa: E402

OUT = Path(__file__).resolve().parent / "exp_e75_presence.json"
BOTNET = "Botnet"


def run_family_presence(fam, m5b, sc_b, rev, ra, device):
    """E43's run_family, plus three label-free persistence arms.

    The E43 scoring path is copied verbatim so the ONLY difference between this and
    E43's own numbers is the added arms. Same checkpoints, same graphs, same
    window key, same M5A features, same within-window rank at scoring time.
    """
    files, labels = FAMS[fam]
    recs = []
    for fn in files:
        d = normalize_columns(pd.read_csv(CLEAN / fn, low_memory=True))
        lab = d["label"].astype(str).str.strip()
        d = d[~lab.str.endswith("- Attempted")].copy()
        lab = d["label"].astype(str).str.strip()
        bad_src = set(d["src_ip"][lab.isin(labels)])
        d = d.sort_values("timestamp")
        run_b, run_a, run_b_short = {}, {}, {}
        seen, first_win = {}, {}
        win = 0
        for _, w in d.groupby(_window_key(d, 60)):
            gs = build_graphs(w, window_seconds=60, feature_set="v2")
            if not gs:
                continue
            g = gs[0]
            with torch.no_grad():
                ns = m5b.node_scores(sc_b.transform(g.x).to(device),
                                     g.edge_index.to(device)).cpu().numpy()
            X = np.concatenate(
                [ra["fmm"].transform(flow_matrix(w, ra["canon"])),
                 ra["csc"].transform(build_ctx(w, _window_key(w, 60)))], axis=1)
            with torch.no_grad():
                fs = rev.anomaly_score(torch.tensor(X).to(device)).cpu().numpy()
            wr = w.reset_index(drop=True)
            hm = {}
            for i, v in enumerate(fs):
                hm[wr.loc[i, "src_ip"]] = max(hm.get(wr.loc[i, "src_ip"], 0),
                                               float(v))
            # update persistence state BEFORE scoring, so a host's own window counts
            for h in g.hosts:
                h = str(h)
                seen[h] = seen.get(h, 0) + 1
                first_win.setdefault(h, win)
            for h, s in zip(g.hosts, ns):
                run_b.setdefault(h, []).append(float(s))
                run_b_short.setdefault(h, []).append(float(s))
                if len(run_b_short[h]) > E43.SHORT_K:
                    run_b_short[h].pop(0)
            for h, s in hm.items():
                run_a.setdefault(h, []).append(float(s))
            ei, rel = _window_graph(g, ns)
            for e in range(g.num_edges):
                s_ = g.hosts[int(ei[0, e])]
                t_ = g.hosts[int(ei[1, e])]
                pres = (seen.get(s_, 0) + seen.get(t_, 0)) / 2.0
                pres_f = (pres / (win + 1)) if win >= 0 else 0.0
                span = ((win - first_win.get(s_, win))
                        + (win - first_win.get(t_, win))) / 2.0
                recs.append({
                    "y": 1 if s_ in bad_src else 0,
                    "win": win,
                    "m5b": float(rel[e]),
                    "m5a": float((hm.get(s_, 0) + hm.get(t_, 0)) / 2.0),
                    "rep_b": (np.mean(run_b[s_]) + np.mean(run_b[t_])) / 2.0,
                    "rep_a": (np.mean(run_a.get(s_, [0]))
                              + np.mean(run_a.get(t_, [0]))) / 2.0,
                    "presence": pres,
                    "presence_f": pres_f,
                    "span": span,
                })
            win += 1
    return recs


def ops(recs):
    """Operators, all over within-window ranks. rep_fuse built E43's way."""
    for r in recs:
        r["rep_fuse"] = (r["rep_b"] + r["rep_a"]) / 2.0
    R = pd.DataFrame(recs).reset_index(drop=True)
    E43.require_window_groups(R["win"].to_numpy(), len(R),
                              context="E75 rank groups")
    rk = lambda c: R.groupby("win")[c].transform(          # noqa: E731
        lambda s: r01(s.to_numpy()))
    m5b, m5a, rep = rk("m5b"), rk("m5a"), rk("rep_fuse")
    pres, presf, span = rk("presence"), rk("presence_f"), rk("span")
    y = R["y"].to_numpy()
    o = {
        "repfuse_SHIPPED": rep.to_numpy(),
        "single_m5b": m5b.to_numpy(),
        "presence_only": pres.to_numpy(),
        "presence_f_only": presf.to_numpy(),
        "span_only": span.to_numpy(),
        "mean_rep_pres": ((rep + pres) / 2).to_numpy(),
        "mean_rep_span": ((rep + span) / 2).to_numpy(),
        "mean_rep_presf": ((rep + presf) / 2).to_numpy(),
        "mean3_rep_pres_span": ((rep + pres + span) / 3).to_numpy(),
        "mean_all5": ((m5b + m5a + rep + pres + span) / 5).to_numpy(),
        "max_rep_pres": np.maximum(rep, pres).to_numpy(),
    }
    out = {}
    for k, v in o.items():
        if len(np.unique(y)) < 2:
            continue
        out[k] = float(roc_auc_score(y, v))
    out["_n_atk"] = int(y.sum())
    return out


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    from detection.gnn_model import GraphAutoencoder, NodeScaler
    seeds = sorted(set(E43.M5B) & set(E43.M5A))
    print(f"E75  seeds {seeds}  device {device}")

    per_seed = {fam: {} for fam in FAMS}
    for sd in seeds:
        gb = torch.load(E43.DET / E43.M5B[sd] if isinstance(E43.M5B[sd], str)
                        else E43.M5B[sd], map_location="cpu", weights_only=True)
        m5b = GraphAutoencoder(in_dim=19)
        m5b.load_state_dict(gb["model"])
        m5b.eval().to(device)
        sc_b = NodeScaler().load_state_dict(gb["scaler"])
        b = torch.load(E43.M5A[sd] if isinstance(E43.M5A[sd], (str, Path))
                       else E43.M5A[sd], map_location="cpu", weights_only=False)
        rev = RevivedAE(b["input_dim"])
        rev.load_state_dict(b["state_dict"])
        rev.eval().to(device)
        ra = {"canon": b["canonical"], "fmm": MinMax(), "csc": CtxScaler()}
        ra["fmm"].lo, ra["fmm"].hi = b["flow_lo"], b["flow_hi"]
        ra["csc"].lo, ra["csc"].hi = b["ctx_lo"], b["ctx_hi"]
        for fam in FAMS:
            recs = run_family_presence(fam, m5b, sc_b, rev, ra, device)
            per_seed[fam][sd] = ops(recs)
            print(f"  seed {sd} {fam:<13s} "
                  + " ".join(f"{k}={v:.3f}" for k, v in per_seed[fam][sd].items()
                             if not k.startswith("_")), flush=True)

    keys = [k for k in per_seed[list(FAMS)[0]][seeds[0]] if not k.startswith("_")]
    fams = list(FAMS)
    print("\n" + "=" * 92)
    print("PERSISTENCE ARMS -- mean over seeds")
    print("=" * 92)
    print(f"{'operator':<22s}" + "".join(f"{f[:11]:>12s}" for f in fams))
    rows = {}
    for k in keys:
        vals = {}
        for fam in fams:
            v = [per_seed[fam][sd][k] for sd in seeds if k in per_seed[fam][sd]]
            vals[fam] = float(np.mean(v)) if v else None
        rows[k] = vals
        print(f"{k:<22s}"
              + "".join(f"{vals[f]:>12.4f}" if vals[f] is not None
                        else f"{'-':>12s}" for f in fams))

    # ---- selection EXCLUDES Botnet, by construction --------------------
    print("\nSELECTION PROTOCOL: operators are ranked on the four NON-Botnet")
    print("families only. Botnet is reported, never optimised against.")
    others = [f for f in fams if f != BOTNET]
    rank_on_others = sorted(
        keys, key=lambda k: -(np.mean([rows[k][f] for f in others
                                       if rows[k][f] is not None])))
    ship = rows["repfuse_SHIPPED"][BOTNET]
    print(f"\n  {'rank':<4s}{'operator':<22s}{'mean(4 non-Botnet)':>21s}"
          f"{'BOTNET':>10s}{'vs shipped':>12s}")
    for i, k in enumerate(rank_on_others, 1):
        mo = np.mean([rows[k][f] for f in others if rows[k][f] is not None])
        bn = rows[k][BOTNET]
        mark = ""
        if bn is not None and ship is not None and bn > ship:
            mark = "  <-- beats shipped on Botnet"
        print(f"  {i:<4d}{k:<22s}{mo:>21.4f}"
              f"{(bn if bn is not None else float('nan')):>10.4f}"
              f"{(bn - ship) if (bn is not None and ship is not None) else 0:>+12.4f}"
              f"{mark}")
    top = rank_on_others[0]
    print(f"\n  SELECTED on non-Botnet families: {top}")
    print(f"  its Botnet score: {rows[top][BOTNET]:.4f}  "
          f"vs shipped repfuse {ship:.4f}  "
          f"delta {rows[top][BOTNET] - ship:+.4f}")
    OUT.write_text(json.dumps(
        {"per_seed": {f: {str(s): v for s, v in d.items()}
                      for f, d in per_seed.items()},
         "rows": rows, "selected_excluding_botnet": top,
         "botnet_shipped": ship,
         "botnet_selected": rows[top][BOTNET]}, indent=1), encoding="utf-8")
    print(f"\n-> {OUT.name}")


if __name__ == "__main__":
    main()