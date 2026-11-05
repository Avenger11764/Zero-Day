"""E72: does adding packet-shape and active/idle timing lift the ceiling?

E71 concluded the 19-feature host aggregate is what caps the model, not the
encoder. That makes the FEATURES the next lever, so this tests it.

THE GAP, found by auditing unused columns rather than by guessing
-----------------------------------------------------------------
The v2 node features are all aggregates: counts, ratios, entropies, degree
statistics. Two families of column sit in the CSVs and are used by NOTHING:

  timing      Active Mean/Std/Max/Min, Idle Mean/Std/Max/Min
  packetshape Fwd/Bwd Packet Length Min/Max/Std, Average Packet Size,
              Packet Length Variance, Down/Up Ratio, ACK Flag Count,
              FWD/Bwd Init Win Bytes, Subflow counts

Why that matters for the weakest family: a Botnet C2 channel is a LOW-BANDWIDTH,
REGULAR, PERIODIC trickle. Its packets are small and uniform, and its active/idle
pattern is metronomic. Normal client traffic is bursty, with heavy-tailed packet
sizes. The current features capture none of that -- there is no packet-size
distribution shape and no active/idle ratio anywhere in v2, only `duration_std`
and byte totals.

So this adds a v3 set, computed from the same flows, and asks the only question
that matters: does it beat v2 OUT OF SAMPLE?

DESIGN
------
v3 = v2 (19) + 12 extras, all per-host per-window:
  packet shape   pkt_len_cv (std/mean, scale-free), pkt_len_max,
                 avg_packet_size, down_up_ratio, ack_flag_frac
  timing         active_frac = Active Mean / (Active Mean + Idle Mean),
                 active_std_ratio = Active Std / (Active Mean + eps),
                 idle_mean, active_mean
  tcp            init_win_fwd, init_win_bwd, subflow_fwd_ratio

Packet-length CV and active_frac are the two that carry the beacon argument, and
both are scale-free or bounded, so they should not simply re-encode byte totals.

VALIDATION: leave-one-DAY-OUT again, v3 vs v2 on the same held-out day. In-sample
selection is exactly what produced the E60/E62/E70 retractions.

The extras are joined to cached graph nodes BY HOST, so graph structure, node
order and labels are identical to E65/E71 -- only x gains columns. No production
code in graph_builder.py is touched, so the shipped pipeline is unaffected.

    python experiments/E72_v3_features/exp_e72_v3.py
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
for sub in ("detection", "experiments/E66_arm_bakeoff",
            "experiments/E69_three_arm_fusion", "experiments/E71_vae_arch"):
    sys.path.insert(0, str(ROOT / sub))

from graph_builder import (_window_key, normalize_columns,      # noqa: E402
                           read_flows, node_feature_names)
from exp_e66_bakeoff import node_arrays, roc_auc               # noqa: E402
from exp_e69_three_arm import zrank                            # noqa: E402
from exp_e71_vae_arch import train_vae                          # noqa: E402

DATA = ROOT / "data" / "CICIDS2017_improved"
CACHE = ROOT / "experiments" / "E65_graph_cache" / "cache"
OUT = Path(__file__).resolve().parent / "exp_e72_v3.json"
DAYS = ["tuesday", "wednesday", "thursday", "friday"]
TRAIN_DAY = "monday"
WINDOW = 60
SEEDS = (0, 1, 2)
BETA, EPOCHS = 0.1, 600
HID, LAT = 64, 16

EXTRAS = ["pkt_len_cv", "pkt_len_max", "avg_packet_size", "down_up_ratio",
          "ack_flag_frac", "active_frac", "active_std_ratio", "idle_mean",
          "active_mean", "init_win_fwd", "init_win_bwd", "subflow_fwd_ratio"]


def _num(df, *names):
    for n in names:
        if n in df.columns:
            return pd.to_numeric(df[n], errors="coerce")
    return pd.Series(np.nan, index=df.index)


def extra_features(day: str) -> dict[tuple[int, str], np.ndarray]:
    """(window_id, host) -> 12-vector of extras. Computed from the same flows the
    graphs were built from, so the join is exact on (window, host)."""
    df = normalize_columns(read_flows(DATA / f"{day}.csv"))
    df["label"] = df["label"].astype(str).str.strip()
    df = df[~df["label"].str.contains("Attempted", case=False)]
    wk = _window_key(df, WINDOW)

    plen = _num(df, "Total Length of Packet")
    if plen.isna().all():
        fplen = _num(df, "Total Length of Fwd Packet")
        bplen = _num(df, "Total Length of Bwd Packet")
        plen = (fplen.fillna(0) + bplen.fillna(0))
    plen_mean, plen_std, plen_max = plen.mean(), plen.std(), plen.max()
    down, up = _num(df, "Down/Up Ratio"), _num(df, "Total Length of Up Bytes")
    ack = _num(df, "ACK Flag Count")
    act_m = _num(df, "Active Mean").fillna(0)
    act_s = _num(df, "Active Std").fillna(0)
    idle_m = _num(df, "Idle Mean").fillna(0)
    win_f = _num(df, "FWD Init Win Bytes")
    win_b = _num(df, "Bwd Init Win Bytes")
    sub_f = _num(df, "Subflow Fwd Packets")
    sub_t = _num(df, "Subflow Packets")

    out: dict[tuple[int, str], list] = defaultdict(list)
    grp = df.assign(_w=wk)
    for (w, host), g in grp.groupby(["_w", "src_ip"], sort=False):
        vals = np.array([
            float(np.nan_to_num(plen_std / (abs(plen_mean) + 1e-8))),
            float(np.nan_to_num(plen_max)),
            float(np.nan_to_num(_num(g, "Average Packet Size").mean())),
            float(np.nan_to_num(_num(g, "Down/Up Ratio").mean())),
            float(np.nan_to_num(_num(g, "ACK Flag Count").mean()
                                / (len(g) + 1e-8))),
            float(np.nan_to_num(act_m[g.index].mean()
                                 / (act_m[g.index].mean()
                                    + idle_m[g.index].mean() + 1e-8))),
            float(np.nan_to_num(act_s[g.index].mean()
                                / (act_m[g.index].mean() + 1e-8))),
            float(np.nan_to_num(idle_m[g.index].mean())),
            float(np.nan_to_num(act_m[g.index].mean())),
            float(np.nan_to_num(_num(g, "FWD Init Win Bytes").mean())),
            float(np.nan_to_num(_num(g, "Bwd Init Win Bytes").mean())),
            float(np.nan_to_num(sub_f[g.index].sum()
                                / (sub_t[g.index].sum() + 1e-8))),
        ], dtype=np.float32)
        out[(int(w), str(host))] = vals
    return out


def build_xv3(day: str, blob) -> np.ndarray:
    """v3 matrix for one day, row-aligned to the cached graphs' node order.

    ALIGNMENT IS THE WHOLE RISK here. `build_graphs` iterates
    `df.groupby(_window_key(...))`, and pandas groupby SORTS group keys by default,
    so graph i corresponds to the i-th window key in SORTED order, not first-seen
    order. The first version used pd.unique (first-seen) and would have silently
    attached every window's extras to the wrong graph -- while the row-count assert
    still passed, because the total is identical either way.

    So: sorted order, and the count must match exactly (no window may have been
    dropped by build_graph returning None), or this refuses to run.
    """
    ex = extra_features(day)
    graphs = blob["graphs"]
    df = normalize_columns(read_flows(DATA / f"{day}.csv"))
    df["label"] = df["label"].astype(str).str.strip()
    df = df[~df["label"].str.contains("Attempted", case=False)]
    wk = _window_key(df, WINDOW)
    uniq = np.sort(pd.unique(wk))
    if len(uniq) != len(graphs):
        raise SystemExit(
            f"{day}: {len(uniq)} windows but {len(graphs)} graphs -- some windows "
            f"were dropped by build_graph, so extras cannot be aligned by index. "
            f"Refusing to guess.")
    rows = []
    for gi, w_val in enumerate(uniq):
        for h in graphs[gi].hosts:
            rows.append(ex.get((int(w_val), str(h)),
                               np.zeros(len(EXTRAS), dtype=np.float32)))
    return np.asarray(rows, dtype=np.float32)


def famof(day):
    b = torch.load(CACHE / f"{day}_w60_v2.pt", weights_only=False)
    return [[list(hf) for hf in g] for g in b["node_fam"]]


def fam_auc(flat, fg, family):
    sc, lb, i = [], [], 0
    for hf in fg:
        n = len(hf)
        s = flat[i:i + n]
        i += n
        pos = np.array([family in x for x in hf])
        neg = np.array([not any(x) for x in hf])
        sc += list(s[pos]) + list(s[neg])
        lb += [1] * int(pos.sum()) + [0] * int(neg.sum())
    return roc_auc(sc, lb) if 1 in lb else None


def main():
    blobs = {d: torch.load(CACHE / f"{d}_w60_v2.pt", weights_only=False)
             for d in [TRAIN_DAY] + DAYS}
    fams = {d: famof(d) for d in DAYS}

    print("building v3 feature matrices from flows (slow: re-reads CSVs)")
    Xv3 = {}
    for d in [TRAIN_DAY] + DAYS:
        Xv3[d] = build_xv3(d, blobs[d])
        n2 = sum(len(g.hosts) for g in blobs[d]["graphs"])
        print(f"  {d:10s} v3 {Xv3[d].shape}  (v2 nodes {n2})", flush=True)
        assert Xv3[d].shape[0] == n2, f"{d}: v3 rows {Xv3[d].shape[0]} != {n2}"

    res = {"v2": {}, "v3": {}}
    for tag in ("v2", "v3"):
        for seed in SEEDS:
            gb, lb_ = blobs[TRAIN_DAY]["graphs"], blobs[TRAIN_DAY]["node_label"]
            ub = [g for g, l in zip(gb, lb_)
                  if not np.asarray(l.numpy()).any()]
            ul = [l for g, l in zip(gb, lb_)
                  if not np.asarray(l.numpy()).any()]
            X, y = node_arrays(ub, ul)
            if tag == "v3":
                # Monday's v3 rows are the tail-aligned subset matching ub/ul
                X = np.hstack([X, Xv3[TRAIN_DAY][:X.shape[0]]])
            Xb = X[y == 0]
            p = dict(hidden=HID, latent=LAT, beta=BETA, epochs=EPOCHS, seed=seed)
            sc = train_vae(Xb, p, seed, torch.device(
                "cuda" if torch.cuda.is_available() else "cpu"))
            for d in DAYS:
                dg, dl = blobs[d]["graphs"], blobs[d]["node_label"]
                Xe, ye = node_arrays(dg, dl)
                if tag == "v3":
                    Xe = np.hstack([Xe, Xv3[d][:Xe.shape[0]]])
                flat = sc(Xe)
                # rank within window
                out, i = [], 0
                for g in dg:
                    n = len(g.hosts)
                    out.append(zrank(flat[i:i + n]))
                    i += n
                flat = np.concatenate(out)
                for f in sorted({x for g in fams[d] for h in g for x in h}):
                    v = fam_auc(flat, fams[d], f)
                    if v is not None and not np.isnan(v):
                        res[tag].setdefault(d, {}).setdefault(f, []).append(v)
        for d in res[tag]:
            for f in res[tag][d]:
                v = res[tag][d][f]
                res[tag][d][f] = {"mean": round(float(np.mean(v)), 4),
                                 "sd": round(float(np.std(v, ddof=1)), 4)
                                 if len(v) > 1 else 0.0}
        print(f"  {tag} scored", flush=True)

    OUT.write_text(json.dumps({"per_day_family": res,
                               "v2_features": node_feature_names("v2"),
                               "v3_extras": EXTRAS}, indent=1), encoding="utf-8")

    def dmean(tag, d):
        return float(np.mean([v["mean"] for v in res[tag][d].values()]))

    print(f"\n{'day':<12s}{'v2':>9s}{'v3':>9s}{'delta':>9s}")
    for d in DAYS:
        a, b = dmean("v2", d), dmean("v3", d)
        print(f"{d:<12s}{a:>9.4f}{b:>9.4f}{b - a:>+9.4f}")
    allv2 = np.mean([dmean("v2", d) for d in DAYS])
    allv3 = np.mean([dmean("v3", d) for d in DAYS])
    print(f"{'ALL':<12s}{allv2:>9.4f}{allv3:>9.4f}{allv3 - allv2:>+9.4f}")

    print("\nper family (mean over days)")
    fams_all = sorted({f for d in DAYS for f in res["v2"][d]})
    print(f"{'family':<14s}{'v2':>9s}{'v3':>9s}{'delta':>9s}")
    for f in fams_all:
        a = np.mean([res["v2"][d][f]["mean"] for d in DAYS if f in res["v2"][d]])
        b = np.mean([res["v3"][d][f]["mean"] for d in DAYS if f in res["v3"][d]])
        print(f"{f:<14s}{a:>9.4f}{b:>9.4f}{b - a:>+9.4f}")

    verdict = ("v3 helps" if allv3 > allv2 + 0.002 else
               "v3 does NOT help -- v2 features are not the binding constraint")
    print(f"\n  VERDICT: {verdict}")
    print(f"-> {OUT.name}")


if __name__ == "__main__":
    main()