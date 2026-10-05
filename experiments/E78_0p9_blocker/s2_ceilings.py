"""E78 step 2 -- what is the CEILING of each framing? Measured, not assumed.

Three framings of "detect botnet" coexist in this project and they are NOT the
same task:

  EDGE  (E43/E74/E77 shipped metric)  y = edge whose SOURCE host is one of the
        5 bad_src hosts. 26,382 positive edges. Measured purity: 0.57% of the
        flows inside those edges are Botnet-labelled.

  HOST                          y = host is one of the 5. 5 positives.

  FLOW                          y = the 736 Botnet-labelled flows.

This script measures the oracle AUC of each framing against the others, i.e.
the best any detector of the *narrower* task could do on the *wider* one. That
is the number that decides whether 0.9 is reachable.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from common import load_day, prep, auc, r01, BOTNET_LABEL

pd.set_option("display.width", 220)


def main():
    d = prep(load_day("friday"), {BOTNET_LABEL})

    # ---------- one edge row per (win, src, dst), with pool statistics -------
    fl = d.assign(bot=(d["_lab"] == BOTNET_LABEL).astype(float))
    e = (fl.groupby(["_win", "Src IP", "Dst IP"], sort=False)
           .agg(nf=("bot", "size"),
                nbot=("bot", "sum"),
                bot_mean=("bot", "mean"),
                bot_max=("bot", "max"),
                y=("_bad_src", "max"))
           .reset_index().rename(columns={"Src IP": "src", "Dst IP": "dst"}))
    print(f"edges {len(e):,}  positive {int(e['y'].sum()):,}")

    # =====================================================================
    # ORACLE 1 -- a PERFECT flow-level botnet detector, scored on EDGE target
    # =====================================================================
    print("\n" + "=" * 78)
    print("ORACLE 1: perfect FLOW-level detector -> EDGE-level AUC")
    print("=" * 78)
    for pool, name in (("bot_mean", "mean-pool over the edge's flows"),
                       ("bot_max", "max-pool over the edge's flows")):
        r = e.groupby("_win")[pool].transform(lambda s: r01(s.to_numpy()))
        a = auc(e["y"], r)
        print(f"  {name:<32s} edge AUC = {a:.4f}")

    # And the reverse: perfect FLOW detector -> HOST target
    hb = (fl.groupby("Src IP")
            .agg(nf=("bot", "size"), nbot=("bot", "sum"),
                 bot_mean=("bot", "mean"), bot_max=("bot", "max"),
                 y=("_bad_src", "max")).reset_index())
    print(f"  {'mean-pool -> HOST target':<32s} host  AUC = "
          f"{auc(hb['y'], hb['bot_mean']):.4f}")
    print(f"  {'max-pool  -> HOST target':<32s} host  AUC = "
          f"{auc(hb['y'], hb['bot_max']):.4f}")

    # =====================================================================
    # ORACLE 2 -- a perfect EDGE-level *host-identity* detector
    # =====================================================================
    print("\n" + "=" * 78)
    print("ORACLE 2: the EDGE target is a HOST-IDENTITY task. Upper bound if the")
    print("scorer knows the 5 infected hosts = 1.0 by definition. Instead ask:")
    print("what do trivial host-identity features get? (upper reference)")
    print("=" * 78)
    hf = (fl.groupby("Src IP")
            .agg(nf=("bot", "size"),
                 nwin=("_win", "nunique"),
                 ndst=("Dst IP", "nunique"),
                 nport=("Dst Port", "nunique"),
                 npeers=("Dst IP", lambda s: 0),
                 ext=("Dst IP", lambda s: 0),
                 bytes=("Total Length of Fwd Packet", "sum"),
                 dur=("Flow Duration", "mean"),
                 y=("_bad_src", "max")).reset_index())
    ext = (fl.assign(isext=~fl["Dst IP"].astype(str).str.startswith("172.16."))
             .groupby("Src IP")["isext"].sum())
    hf["ext"] = hf["Src IP"].map(ext)
    hf["npeers"] = hf["Src IP"].map(fl.groupby("Src IP")["Dst IP"].nunique())
    for c in ("nf", "nwin", "ndst", "nport", "npeers", "ext", "bytes", "dur"):
        hf[f"log_{c}"] = np.log1p(hf[c].clip(lower=0))
    print(f"  hosts: {len(hf)}  positives {int(hf['y'].sum())}")
    for c in ("log_nf", "log_nwin", "log_ndst", "log_nport", "log_npeers",
              "log_ext", "log_bytes", "log_dur"):
        print(f"    {c:<12s} host AUC = {auc(hf['y'], hf[c]):.4f}")

    # =====================================================================
    # ORACLE 3 -- is the EDGE target separable at all by *external contact*?
    # =====================================================================
    print("\n" + "=" * 78)
    print("ORACLE 3: which hosts talk to the Internet at all? (the actual C2 fact)")
    print("=" * 78)
    ext_by_host = (fl.assign(isext=~fl["Dst IP"].astype(str).str.startswith("172.16."))
                    .groupby("Src IP")["isext"].agg(["sum", "mean", "size"])
                    .rename(columns={"sum": "ext_flows", "mean": "ext_frac",
                                     "size": "total"}))
    ext_by_host = ext_by_host.join(hf.set_index("Src IP")["y"])
    print(ext_by_host[ext_by_host["ext_flows"] > 0].sort_values(
        "ext_flows", ascending=False).to_string())
    print(f"\n  hosts with ANY external flow: {int((ext_by_host['ext_flows']>0).sum())} "
          f"of {len(ext_by_host)}")
    pos = ext_by_host[ext_by_host["y"] == 1]
    print(f"  positives with any external flow: {int((pos['ext_flows']>0).sum())} "
          f"of {len(pos)}")

    # the one C2 endpoint
    print("\n  flows to 205.174.165.73 by src host:")
    c2 = fl[fl["Dst IP"] == "205.174.165.73"]
    print(c2.groupby("Src IP").agg(flows=("Dst IP", "size"),
                                   first=("_win", "min"),
                                   last=("_win", "max"),
                                   y=("_bad_src", "max")).to_string())

    # =====================================================================
    # ORACLE 4 -- host-level FLOW target: how separable are the 736 flows?
    # =====================================================================
    print("\n" + "=" * 78)
    print("ORACLE 4: the FLOW target (736 positives). Standalone feature AUCs.")
    print("=" * 78)
    for name, col in (("dst_ip_is_external", None),
                      ("dst_port_8080", "Dst Port"),
                      ("protocol_6", "Protocol"),
                      ("flow_duration", "Flow Duration"),
                      ("total_len_fwd", "Total Length of Fwd Packet"),
                      ("packet_len_mean", "Packet Length Mean"),
                      ("flow_bytes_s", "Flow Bytes/s"),
                      ("syn_flags", "SYN Flag Count")):
        if name == "dst_ip_is_external":
            s = (~fl["Dst IP"].astype(str).str.startswith("172.16.")).astype(float)
        elif name == "dst_port_8080":
            s = (fl["Dst Port"] == 8080).astype(float)
        elif name == "protocol_6":
            s = (fl["Protocol"] == 6).astype(float)
        else:
            s = fl[col].astype(float)
        print(f"    {name:<22s} flow AUC = {auc(fl['bot'], s):.4f}")


if __name__ == "__main__":
    main()