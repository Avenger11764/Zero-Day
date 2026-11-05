"""E78 step 3 -- candidate feature battery, measured at BOTH host and edge level.

Every candidate is computed from the columns already in graph_builder's alias
list plus a few that are NOT (those are marked NEW). Each is evaluated:

  HOST  AUC over 27 hosts (5 positives)              -- E76's easier framing
  EDGE  E43's shipped metric: one row per (win,src,dst), within-window
        rank then pool, 26,382 positives              -- comparable to 0.709

Reporting both is the whole point: E76's 0.9957 was a host-level number quoted
as if it were edge-level. A candidate is only a real answer to "what blocks 0.9"
if its EDGE AUC beats 0.709.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from common import load_day, prep, auc, r01, BOTNET_LABEL

pd.set_option("display.width", 240)

# name -> (source columns, "agg" or "new")
FLOW_COLS = [
    "Dst IP", "Dst Port", "Src Port", "Protocol",
    "Flow Duration", "Total Fwd Packet", "Total Bwd packets",
    "Total Length of Fwd Packet", "Total Length of Bwd Packet",
    "Flow Bytes/s", "Flow Packets/s", "Packet Length Mean",
    "Packet Length Std", "SYN Flag Count", "ACK Flag Count", "RST Flag Count",
    "Active Mean", "Active Std", "Active Max", "Idle Mean",
]


def entropy(s: pd.Series) -> float:
    vc = s.value_counts()
    if len(vc) <= 1:
        return 0.0
    p = vc / vc.sum()
    return float(-(p * np.log2(p)).sum())


def safe_auc(y, s):
    """AUC that tolerates NaN/inf (a constant feature is reported, not fatal)."""
    s = np.asarray(s, dtype=float)
    s = np.where(np.isfinite(s), s, np.nan)
    ok = ~np.isnan(s)
    y = np.asarray(y)[ok]
    if len(np.unique(y)) < 2 or len(np.unique(s[ok])) < 2:
        return 0.5
    return auc(y, s[ok])


def main():
    d = prep(load_day("friday"), {BOTNET_LABEL})
    d["bot"] = (d["_lab"] == BOTNET_LABEL).astype(float)
    d["isext"] = ~d["Dst IP"].astype(str).str.startswith("172.16.")

    # ==================== HOST-LEVEL battery =================================
    g = d.groupby("Src IP")
    H = pd.DataFrame(index=g.size().index)
    H["y"] = g["_bad_src"].max()
    H["flows"] = g.size()

    # --- volume / rate ---
    H["log_flows"] = np.log1p(H["flows"])
    H["flows_per_win"] = H["flows"] / d["_win"].nunique()
    # burstiness: std of per-window flow counts / mean of them
    pw = d.groupby(["Src IP", "_win"]).size().rename("n").reset_index()
    H["win_frac"] = pw.groupby("Src IP")["n"].size() / d["_win"].nunique()
    H["burst_cv"] = pw.groupby("Src IP")["n"].agg(lambda s: s.std() / max(s.mean(), 1e-9))
    H["burst_max"] = pw.groupby("Src IP")["n"].max()
    H["burst_p99"] = pw.groupby("Src IP")["n"].quantile(0.99)
    H["zero_win_frac"] = 1.0 - H["win_frac"]

    # --- churn / fan-out ---
    H["n_dst"] = g["Dst IP"].nunique()
    H["log_n_dst"] = np.log1p(H["n_dst"])
    H["churn"] = H["n_dst"] / H["flows"]
    H["n_dstport"] = g["Dst Port"].nunique()
    H["log_n_dstport"] = np.log1p(H["n_dstport"])
    H["port_ent"] = g["Dst Port"].agg(entropy)
    H["flows_per_dst"] = H["flows"] / H["n_dst"].clip(lower=1)
    H["flows_per_dstport"] = H["flows"] / H["n_dstport"].clip(lower=1)
    H["srcport_ent"] = g["Src Port"].agg(entropy)

    # --- NEW: destination concentration (the C2 shape) ---
    H["top1_dstport_frac"] = g["Dst Port"].agg(lambda s: s.value_counts().iloc[0] / len(s))
    H["top1_dst_frac"] = g["Dst IP"].agg(lambda s: s.value_counts().iloc[0] / len(s))
    H["n_flows_top1_dstport"] = g["Dst Port"].agg(lambda s: s.value_counts().iloc[0])
    # NEW: fraction of ALL traffic on the day that goes to this host's top port
    tot_port = d["Dst Port"].value_counts()
    H["top1_port_global_share"] = H.index.map(
        g["Dst Port"].agg(lambda s: s.value_counts().index[0])).map(tot_port) / len(d)

    # --- protocol mix ---
    H["tcp_frac"] = g["Protocol"].apply(lambda s: (s == 6).mean())
    H["proto_ent"] = g["Protocol"].agg(entropy)

    # --- packet / byte shape ---
    for c in ("Flow Duration", "Total Length of Fwd Packet",
              "Total Length of Bwd Packet", "Flow Bytes/s", "Flow Packets/s",
              "Packet Length Mean", "Packet Length Std"):
        H[f"med_{c}"] = g[c].median()
        H[f"mean_{c}"] = g[c].mean()
        H[f"iqr_{c}"] = g[c].quantile(0.75) - g[c].quantile(0.25)
    H["log_med_bytes"] = np.log1p(H["med_Total Length of Fwd Packet"])
    H["down_up"] = g["Down/Up Ratio"].median() if "Down/Up Ratio" in d else np.nan
    H["bytes_ratio"] = (
        g["Total Length of Fwd Packet"].sum()
        / (g["Total Length of Fwd Packet"].sum() + g["Total Length of Bwd Packet"].sum()))

    # --- flags / connection structure ---
    for c in ("SYN Flag Count", "ACK Flag Count", "RST Flag Count"):
        H[f"mean_{c}"] = g[c].mean()
    H["syn_per_flow"] = H["mean_SYN Flag Count"] / H["flows"]
    # NEW: repeated (dst,port) pairs -- long-lived beaconing sessions
    H["revisit"] = H["flows"] / d.groupby("Src IP").apply(
        lambda s: s.groupby(["Dst IP", "Dst Port"]).ngroups, include_groups=False)
    # NEW: duration structure -- botnet callbacks are short & fixed
    H["dur_cv"] = g["Flow Duration"].agg(lambda s: s.std() / max(s.mean(), 1e-9))
    H["dur_med_over_mean"] = H["med_Flow Duration"] / H["mean_Flow Duration"].clip(lower=1e-9)

    # --- external / C2 ---
    H["ext_flows"] = g["isext"].sum()
    H["log_ext_flows"] = np.log1p(H["ext_flows"])
    H["n_ext_dst"] = d[d["isext"]].groupby("Src IP")["Dst IP"].nunique().reindex(H.index).fillna(0)
    H["ext_dst_frac"] = H["n_ext_dst"] / H["n_dst"].clip(lower=1)
    H["n_ext_dstport"] = d[d["isext"]].groupby("Src IP")["Dst Port"].nunique().reindex(H.index).fillna(0)
    H["top1_ext_dstport_frac"] = (d[d["isext"]].groupby("Src IP")["Dst Port"]
                                  .agg(lambda s: (s.value_counts().iloc[0] / len(s))
                                       if len(s) else 0.0)).reindex(H.index).fillna(0.0)

    print(f"HOST battery: {len(H)} hosts, {int(H['y'].sum())} positives")
    hr = []
    for c in H.columns:
        if c == "y":
            continue
        v = H[c].astype(float)
        hr.append((c, safe_auc(H["y"], v), safe_auc(H["y"], -v)))
    hr = pd.DataFrame(hr, columns=["feature", "auc", "auc_flipped"])
    hr["best"] = hr[["auc", "auc_flipped"]].max(axis=1)
    hr = hr.sort_values("best", ascending=False).reset_index(drop=True)
    hr["rank"] = np.arange(1, len(hr) + 1)
    print(hr.to_string(index=False))
    hr.to_csv("_host_battery.csv", index=False)

    # ==================== EDGE-LEVEL battery =================================
    # edge row = (win, src, dst); candidate scored at host level then broadcast
    e = (d.groupby(["_win", "Src IP", "Dst IP"], sort=False)
           .agg(y=("_bad_src", "max"), nf=("bot", "size")).reset_index())
    print(f"\nEDGE battery: {len(e):,} edges, {int(e['y'].sum()):,} positives")
    er = []
    for c in H.columns:
        if c == "y":
            continue
        e[c] = e["Src IP"].map(H[c]).astype(float)
        r = e.groupby("_win")[c].transform(lambda s: r01(s.to_numpy()))
        a = safe_auc(e["y"], r)
        er.append((c, a, safe_auc(e["y"], -r)))
    er = pd.DataFrame(er, columns=["feature", "edge_auc", "edge_auc_flipped"])
    er["best"] = er[["edge_auc", "edge_auc_flipped"]].max(axis=1)
    er = er.sort_values("best", ascending=False).reset_index(drop=True)
    print(er.to_string(index=False))
    er.to_csv("_edge_battery.csv", index=False)

    print("\n" + "=" * 78)
    print("TOP HOST vs TOP EDGE -- where the two framings disagree")
    print("=" * 78)
    m = hr.merge(er[["feature", "edge_auc", "edge_auc_flipped", "best"]],
                 on="feature", suffixes=("_h", "_e")).sort_values("best_e",
                                                                 ascending=False)
    print(m.head(20).to_string(index=False))


if __name__ == "__main__":
    main()