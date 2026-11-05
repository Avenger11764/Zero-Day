"""E78 step 1 -- characterise Friday's botnet hosts before testing any candidate.

Questions, all measured:
  Q1 which hosts are the 5 positives, how many flows each, how many Botnet
     flows each -> what fraction of a positive host's traffic is attack at all
  Q2 how many positive EDGES E43 actually scores, and what fraction of the
     flows inside those edges are Botnet-labelled
  Q3 label purity of the positive class: if the 5 hosts also carry Portscan /
     DDoS labels, the "Botnet" target is not a botnet-only target
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from common import load_day, prep, BOTNET_LABEL

pd.set_option("display.width", 200)


def main():
    d0 = load_day("friday")
    print(f"friday rows (loaded cols): {len(d0):,}")
    print("\nlabel counts (raw):")
    print(d0["Label"].astype(str).str.strip().value_counts().to_string())

    d = prep(d0, {BOTNET_LABEL})
    print(f"\nafter dropping '- Attempted': {len(d):,} rows, "
          f"{d['_win'].nunique():,} windows, span {d['_t'].max()/3600:.2f} h")

    bad = sorted(d.loc[d["_bad_src"], "Src IP"].unique())
    print(f"\nQ1  {len(bad)} bad source hosts: {bad}")

    print("\nper-positive-host breakdown")
    rows = []
    for h in bad:
        hh = d[d["Src IP"] == h]
        rows.append({
            "host": h,
            "flows_out": len(hh),
            "botnet_flows": int((hh["_lab"] == BOTNET_LABEL).sum()),
            "attack_frac": float((hh["_lab"] == BOTNET_LABEL).mean()),
            "wins_present": hh["_win"].nunique(),
            "first_win": int(hh["_win"].min()),
            "last_win": int(hh["_win"].max()),
            "top_label": hh["_lab"].mode().iat[0],
        })
    b = pd.DataFrame(rows)
    print(b.to_string(index=False))
    print(f"\n  total Botnet-labelled flows: {int(b['botnet_flows'].sum())}")
    print(f"  attack fraction inside positive hosts: "
          f"{b['botnet_flows'].sum()/b['flows_out'].sum():.4f}")
    print(f"  windows present: {b['wins_present'].min()}-{b['wins_present'].max()} "
          f"of {d['_win'].nunique()}")

    # Q1b: what label mix do these hosts carry?
    print("\nQ1b label mix inside the 5 positive hosts")
    mix = d[d["_bad_src"]]["_lab"].value_counts()
    print(mix.to_string())
    print("\nQ1c benign volume for comparison -- top 10 src hosts by flow count")
    vol = d.groupby("Src IP").agg(flows=("Src IP", "size"),
                                  is_botnet=("_bad_src", "max"))
    print(vol.sort_values("flows", ascending=False).head(10).to_string())

    # Q2 -- the edges E43 actually scores
    g = (d.groupby(["_win", "Src IP", "Dst IP"], sort=False)
           .agg(nflows=("Src IP", "size"),
                nbot=("_lab", lambda s: int((s == BOTNET_LABEL).sum())),
                y=("_bad_src", "max"))
           .reset_index())
    print(f"\nQ2  total edges {len(g):,}; positive edges {int(g['y'].sum()):,}")
    pe = g[g["y"] == 1]
    print(f"    flows inside positive edges: {int(pe['nflows'].sum()):,}")
    print(f"    Botnet-labelled flows inside positive edges: {int(pe['nbot'].sum()):,}")
    print(f"    -> purity of positive class: "
          f"{pe['nbot'].sum()/pe['nflows'].sum():.4f}")
    print(f"    positive edges with ZERO botnet flows: "
          f"{int((pe['nbot'] == 0).sum()):,} / {len(pe):,} "
          f"= {(pe['nbot'] == 0).mean():.4f}")
    print(f"    positive edges with >=1 botnet flow: "
          f"{int((pe['nbot'] > 0).sum()):,} = {(pe['nbot'] > 0).mean():.4f}")

    # ceiling of a PERFECT flow-level detector under E43's edge target
    print("\n    => a perfect FLOW-level botnet detector (all 736 labelled flows")
    print("       score 1.0, everything else 0.0) would reach edge-level AUC")
    # that perfect score is a per-edge mean over flows; compute its AUC
    ps = g["nbot"] / g["nflows"]
    r = g.groupby("_win")["nbot"].transform(
        lambda s: (np.argsort(np.argsort(s.to_numpy())) / max(len(s) - 1, 1)))
    from common import auc
    print(f"       AUC = {auc(g['y'], r):.4f}  <-- the FLOW-oracle ceiling")

    # also: how good is the label purity restricted to the top-volume edge?
    # and the destination profile of botnet flows
    print("\nQ3 destination profile of the 736 Botnet-labelled flows")
    bf = d[d["_lab"] == BOTNET_LABEL]
    print(f"    dst hosts: {bf['Dst IP'].nunique()}   dst ports: {bf['Dst Port'].nunique()}")
    print(f"    protocols: {dict(bf['Protocol'].value_counts())}")
    print(f"    internal(172.16.*) dst frac: "
          f"{bf['Dst IP'].astype(str).str.startswith('172.16.').mean():.4f}")
    print("\n    top 8 destinations:")
    print(bf["Dst IP"].value_counts().head(8).to_string())
    print("\n    top 8 destination ports:")
    print(bf["Dst Port"].value_counts().head(8).to_string())


if __name__ == "__main__":
    main()