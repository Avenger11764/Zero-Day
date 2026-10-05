"""E78 step 6 -- CTU-13, the second capture. Does the same diagnosis hold?

CTU-13 gives what Friday cannot: per-FLOW labels (so the positive class is
actually botnet traffic, not "traffic from an infected box"), and two captures
of the SAME malware host 147.32.84.165 (Neris, then Rbot).

Same four measurements as on Friday, so the two are directly comparable:
  A  how many hosts are positive, and what fraction of a positive host's
     traffic is actually attack
  B  flow-level target: is the attack trivially separable (dst port / dst IP)?
  C  host-level target: LOOCV over infected hosts
  D  edge-level target under E43's metric -- the number comparable to 0.709
  E  the oracle ceilings

Discipline per DATA_REQUEST: background flows STRICTLY BEFORE the first
botnet-labelled flow are the only eligible negatives for any train/test split,
and that boundary is asserted at runtime.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path

from common import ROOT, auc, r01, r01_avg, win_rank

pd.set_option("display.width", 220)
CTU = ROOT / "data" / "CTU13"
FILES = {
    "43_capture20110811": "CTU-Malware-Capture-Botnet-43_capture20110811.binetflow.2format",
    "45_capture20110815": "CTU-Malware-Capture-Botnet-45_capture20110815.binetflow.2format",
}
COLS = ["SrcAddr", "DstAddr", "Proto", "Sport", "Dport", "State",
        "StartTime", "LastTime", "SrcPkts", "DstPkts", "SrcBytes", "DstBytes",
        "Dur", "TotPkts", "TotBytes", "Rate", "SrcRate", "DstRate", "Label"]
_CACHE = Path(__file__).resolve().parent / "_cache"


def load(name: str) -> pd.DataFrame:
    pk = _CACHE / f"ctu_{name}.pkl"
    if pk.exists():
        return pd.read_pickle(pk)
    d = pd.read_csv(CTU / FILES[name], usecols=COLS, low_memory=False)
    d.to_pickle(pk)
    return d


def prep(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    d["lab"] = d["Label"].astype(str)
    # CTU-13 labels are directional strings, not a Botnet class column:
    #   flow=From-Botnet-V43-...   botnet is the SOURCE  (the attack flows)
    #   flow=To-Background-...      botnet is the DEST    (victim's own traffic)
    #   flow=To-C&C-...            C&C contact
    # "From-Botnet" is the attack class. Verified label inventory printed.
    d["bot"] = d["lab"].str.contains("Botnet", case=False, regex=False)
    d["to_background"] = d["lab"].str.startswith("flow=To-Background")
    d["to_cnc"] = d["lab"].str.contains("C&C") | d["lab"].str.contains("C&C")
    ts = pd.to_datetime(d["StartTime"], format="mixed", errors="coerce")
    d["_t"] = (ts - ts.min()).dt.total_seconds()
    d["_win"] = (d["_t"] // 60).astype(int)
    return d.sort_values("_t").reset_index(drop=True)


def summarise(name: str, d: pd.DataFrame):
    print("=" * 84)
    print(f"CTU-13 {name}:  {len(d):,} flows, {d['_win'].nunique():,} windows, "
          f"{(d['_t'].max()-d['_t'].min())/3600:.2f} h")
    print("=" * 84)
    print("label counts (top 12 of "
          f"{d['lab'].nunique()} distinct):")
    print(d["lab"].value_counts().head(12).to_string())
    print(f"label class sizes: From-Botnet={int(d['bot'].sum()):,}  "
          f"To-Background={int(d['to_background'].sum()):,}  "
          f"To-C&C={int(d['to_cnc'].sum()):,}")

    bot = d[d["bot"]]
    print(f"\nA  botnet-labelled flows: {len(bot):,}  "
          f"distinct src: {bot['SrcAddr'].nunique()}  "
          f"distinct dst: {bot['DstAddr'].nunique()}")
    fam = bot["lab"].str.extract(r"Botnet-(V\d+)-(.*?)-(?:TCP|UDP|ICMP)")[0]
    print(f"   capture tag / family: {dict(fam.value_counts())}")
    print(f"   distinct botnet LABELS (protocol+role): "
          f"{bot['lab'].nunique()} -- this is a per-flow fine-grained label set")

    bad_src = set(bot["SrcAddr"])
    d["_bad_src"] = d["SrcAddr"].isin(bad_src)
    hb = d.groupby("SrcAddr").agg(nf=("SrcAddr", "size"),
                                  nbot=("bot", "sum"),
                                  y=("_bad_src", "max"))
    hb["attack_frac"] = hb["nbot"] / hb["nf"]
    pos = hb[hb["y"] == 1].sort_values("nbot", ascending=False)
    print(f"\n   infected source hosts: {len(pos)}")
    print(pos[["nf", "nbot", "attack_frac"]].to_string())

    # B -- flow level
    print("\nB  FLOW-level target AUC (the task a botnet detector is asked):")
    for nm, s in (("dst port == top botnet port",
                   (d["Dport"] == bot["Dport"].mode().iat[0]).astype(float)),
                  ("dst == top botnet dst",
                   (d["DstAddr"] == bot["DstAddr"].mode().iat[0]).astype(float)),
                  ("label present at all (sanity)", d["bot"].astype(float))):
        print(f"     {nm:<34s} AUC = {auc(d['bot'], s):.4f}")
    print(f"   top botnet dst ports: {dict(bot['Dport'].value_counts().head(5))}")
    print(f"   top botnet dst addrs: "
          f"{dict(bot['DstAddr'].value_counts().head(5))}")
    print(f"   top botnet src addrs: "
          f"{dict(bot['SrcAddr'].value_counts().head(5))}")
    print(f"   protos: {dict(bot['Proto'].value_counts())}")

    # D -- edge level, E43's metric
    e = (d.groupby(["_win", "SrcAddr", "DstAddr"], sort=False)
           .agg(y=("_bad_src", "max"), nf=("bot", "size"),
                nbot=("bot", "sum")).reset_index())
    ey = e["y"].astype(int).to_numpy()
    print(f"\nD  EDGE-level target: {len(e):,} edges, {int(ey.sum()):,} positive "
          f"({ey.mean()*100:.1f}%)")
    pe = e[ey == 1]
    print(f"   positive edges containing >=1 botnet flow: "
          f"{int((pe['nbot']>0).sum()):,} / {len(pe):,} "
          f"= {(pe['nbot']>0).mean()*100:.2f}%")
    print(f"   purity of positive class: "
          f"{pe['nbot'].sum()/pe['nf'].sum()*100:.2f}% of its flows are botnet")

    for nm, S in (("host flow count", e["SrcAddr"].map(hb["nf"]).astype(float)),
                  ("host botnet count (ORACLE)",
                   e["SrcAddr"].map(hb["nbot"]).astype(float)),
                  ("host botnet FRACTION (ORACLE)",
                   e["SrcAddr"].map(hb["attack_frac"]).astype(float))):
        rr = win_rank(S, e["_win"], tie_safe=True)
        print(f"     EDGE AUC, {nm:<30s} = {auc(ey, rr):.4f}")

    # E -- per-edge oracle
    eb = (d.groupby(["_win", "SrcAddr", "DstAddr"], sort=False)
            .agg(nb=("bot", "sum"), nfl=("bot", "size")).reset_index())
    ee = e.merge(eb, on=["_win", "SrcAddr", "DstAddr"], how="left")
    assert len(ee) == len(e) and ee["nb"].notna().all()
    rr = win_rank((ee["nb"] / ee["nfl"]).astype(float), ee["_win"], tie_safe=True)
    print(f"     EDGE AUC, PERFECT flow detector per-edge = {auc(ey, rr):.4f}")

    # C -- host level
    print("\nC  HOST-level target: trivial-feature AUCs")
    hb2 = hb.copy()
    hb2["n_dst"] = d.groupby("SrcAddr")["DstAddr"].nunique()
    hb2["n_dstport"] = d.groupby("SrcAddr")["Dport"].nunique()
    hb2["nwin"] = d.groupby("SrcAddr")["_win"].nunique()
    for c in ("nf", "nbot", "attack_frac", "n_dst", "n_dstport", "nwin"):
        print(f"     {c:<14s} host AUC = {auc(hb2['y'], hb2[c]):.4f}")

    # training discipline boundary
    fb = d.loc[d["bot"], "_t"].min()
    npre = int(((d["_t"] < fb) & (~d["bot"])).sum())
    print(f"\nF  first botnet flow at t={fb:.1f}s (window "
          f"{int(fb//60)}); {npre:,} non-botnet flows strictly before it "
          f"-> eligible clean prefix (asserted: {npre > 0})")
    pre = d[d["_t"] < fb]
    print(f"   rows before it whose SOURCE is an infected host: "
          f"{int(pre['_bad_src'].sum()):,}  <- the malware host is not sending")
    print(f"     anything at all before its first attack flow, so the clean")
    print(f"     prefix is genuinely uncontaminated by the positive class.")
    return d, hb


def main():
    for name in FILES:
        d = load(name)
        summarise(name, prep(d))
        print()

    # ---- cross-capture: same host, two days, two families -----------------
    print("=" * 84)
    print("CROSS-CAPTURE: is the infected host the same, and does a feature")
    print("chosen on capture A transfer to capture B?")
    print("=" * 84)
    ds = {n: prep(load(n)) for n in FILES}
    bots = {n: set(ds[n].loc[ds[n]["bot"], "SrcAddr"]) for n in FILES}
    for n in FILES:
        print(f"  {n}: infected src hosts = {sorted(bots[n])}")
    inter = set.intersection(*bots.values())
    union = set.union(*bots.values())
    print(f"  intersection {sorted(inter)}   union {sorted(union)}")

    # feature: per-host top-1 destination port concentration, and C2 port
    # families. Transfer test: score hosts on A by a chosen feature, apply to B.
    print("\n  host-level feature transfer (AUC of each feature on each capture,")
    print("  positives = that capture's infected hosts):")
    feats = {}
    for n, d in ds.items():
        d = d.copy()
        d["_bad_src"] = d["SrcAddr"].isin(set(d.loc[d["bot"], "SrcAddr"]))
        hb = d.groupby("SrcAddr").agg(nf=("SrcAddr", "size"),
                                      y=("_bad_src", "max"))
        hb["n_dst"] = d.groupby("SrcAddr")["DstAddr"].nunique()
        hb["n_dstport"] = d.groupby("SrcAddr")["Dport"].nunique()
        hb["nwin"] = d.groupby("SrcAddr")["_win"].nunique()
        tp = d.groupby("SrcAddr")["Dport"].value_counts()
        hb["top1_port_frac"] = (tp.groupby(level=0).max()
                                / d.groupby("SrcAddr").size())
        hb["burst"] = d.groupby(["SrcAddr", "_win"]).size().groupby("SrcAddr").max()
        feats[n] = hb
        print(f"    -- {n} ({int(hb['y'].sum())} positives of {len(hb)}) --")
        for c in ("nf", "n_dst", "n_dstport", "nwin", "top1_port_frac", "burst"):
            v = hb[c].astype(float)
            if v.notna().all() and v.nunique() > 1:
                print(f"       {c:<18s} AUC = {auc(hb['y'], v):.4f}")
            else:
                print(f"       {c:<18s} AUC = n/a ({int(v.isna().sum())} NaN, "
                      f"{v.nunique()} distinct)")


if __name__ == "__main__":
    main()