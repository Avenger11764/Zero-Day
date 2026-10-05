"""E78 step 5 -- the statistical argument. Every number measured here.

Resampling units compared, all on the SAME quantity (edge-level AUC of the
shipped repfuse-equivalent, plus the flow-oracle ceiling):

  U0 negatives-only (iid)      -- what a naive CI does
  U1 host-level bootstrap       -- resample HOSTS, keep all their windows
  U2 window-level block        -- resample 60s windows
  U3 capture-level             -- the honest unit, and the reason it is
                                  unmeasurable on one capture

The claim to test: is 0.900 distinguishable from 0.709 on this data at all?
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from common import load_day, prep, auc, win_rank, BOTNET_LABEL

pd.set_option("display.width", 200)
RNG = np.random.default_rng(20261005)


def auc_host_sample(pos_scores, neg_scores) -> float:
    """AUC given a multiset of positive host scores and negative host scores.

    Host-level AUC with ties averaged properly: U statistic on the pooled
    scores, which is exactly what sklearn computes when hosts are the rows.
    """
    p = np.asarray(pos_scores, dtype=float)
    n = np.asarray(neg_scores, dtype=float)
    if len(p) == 0 or len(n) == 0:
        return np.nan
    # rank-based (handles ties exactly as the AUC definition requires)
    allv = np.concatenate([p, n])
    order = np.argsort(allv, kind="mergesort")
    ranks = np.empty(len(allv), dtype=float)
    sv = allv[order]
    i = 0
    while i < len(allv):
        j = i
        while j + 1 < len(allv) and sv[j + 1] == sv[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    rp = ranks[:len(p)].sum()
    return (rp - len(p) * (len(p) + 1) / 2.0) / (len(p) * len(n))


def main():
    d = prep(load_day("friday"), {BOTNET_LABEL})
    d["bot"] = (d["_lab"] == BOTNET_LABEL).astype(float)

    # ---- host-level scores for the shipped family of scores -----------------
    # Use the E43-compatible host score: raw flow count is the E76 reference;
    # we also use the best battery feature and the flow-oracle.
    vol = d.groupby("Src IP").size().astype(float)
    hosts = sorted(set(d["Src IP"]))
    y = np.array([1 if h in set(d.loc[d["_bad_src"], "Src IP"]) else 0 for h in hosts])
    V = vol.reindex(hosts).to_numpy(dtype=float)

    # ---- the edge table, built once, reused by every unit ------------------
    e = (d.groupby(["_win", "Src IP", "Dst IP"], sort=False)
           .agg(y=("_bad_src", "max"), nf=("bot", "size")).reset_index())
    hs_arr = e["Src IP"].to_numpy()
    win_arr = e["_win"].to_numpy()
    y_arr = e["y"].astype(int).to_numpy()
    E_arr = e["Src IP"].map(vol).astype(float).to_numpy()

    print("=" * 82)
    print("PART A -- how wide is a 5-positive AUC under each resampling unit?")
    print("=" * 82)
    print(f"  hosts {len(hosts)}  positives {int(y.sum())}")
    print(f"  point AUC (host level, flow count) = {auc_host_sample(V[y==1], V[y==0]):.4f}")

    # U0 negatives only -- positives held FIXED, negatives resampled iid.
    a = []
    for _ in range(20000):
        a.append(auc_host_sample(V[y == 1], RNG.choice(V[y == 0], size=int((y == 0).sum()),
                                                       replace=True)))
    a = np.array(a)
    print(f"\n  U0 negatives-only iid      sd={a.std(ddof=1):.4f}  "
          f"90% CI [{np.percentile(a,5):.4f}, {np.percentile(a,95):.4f}]")

    # U0b the same thing at EDGE level, positives fixed (edges of the 5 hosts),
    # negatives resampled iid. This is what E76 reported as sd 0.008.
    EA = e["Src IP"].map(vol).astype(float)
    rfull = win_rank(EA, e["_win"], tie_safe=True)
    ye = e["y"].astype(int).to_numpy()
    pos_rows = np.where(ye == 1)[0]
    neg_rows = np.where(ye == 0)[0]
    ab = []
    for _ in range(4000):
        sel = np.concatenate([pos_rows, RNG.choice(neg_rows, size=len(neg_rows),
                                                   replace=True)])
        ab.append(auc(ye[sel], rfull.to_numpy()[sel]))
    ab = np.array(ab)
    print(f"  U0b EDGE negatives-only iid sd={ab.std(ddof=1):.4f}  "
          f"90% CI [{np.percentile(ab,5):.4f}, {np.percentile(ab,95):.4f}]")

    # U1 host-level bootstrap (resample hosts, positives weighted by their count)
    b = []
    npos, nneg = int(y.sum()), int((y == 0).sum())
    for _ in range(20000):
        p = RNG.choice(V[y == 1], size=npos, replace=True)
        n = RNG.choice(V[y == 0], size=nneg, replace=True)
        b.append(auc_host_sample(p, n))
    b = np.array(b)
    print(f"  U1 host-level bootstrap    sd={b.std(ddof=1):.4f}  "
          f"90% CI [{np.percentile(b,5):.4f}, {np.percentile(b,95):.4f}]")

    # U1b the *right* host-level unit for the EDGE metric: block bootstrap over
    # hosts, recomputing the edge AUC on the resampled host set.
    print(f"\n  edges {len(e):,}  positive {int(e['y'].sum()):,}")
    r0 = win_rank(pd.Series(E_arr), pd.Series(win_arr), tie_safe=True)
    base = auc(y_arr, r0)
    print(f"  edge AUC, host-flow-count scorer (tie-safe rank) = {base:.4f}")
    r0b = win_rank(pd.Series(E_arr), pd.Series(win_arr), tie_safe=False)
    print(f"  same, E43's non-tie-averaging r01              = {auc(y_arr, r0b):.4f}")
    idx_by_host = {h: np.where(hs_arr == h)[0] for h in hosts}
    c = []
    for _ in range(3000):
        hs = RNG.choice(hosts, size=len(hosts), replace=True)
        rows = np.concatenate([idx_by_host[h] for h in hs])
        yy = y_arr[rows]
        if yy.min() == yy.max():
            continue
        sc = pd.Series(E_arr[rows])
        rr = win_rank(sc, pd.Series(win_arr[rows]), tie_safe=True).to_numpy()
        if np.all(sc.to_numpy() == sc.to_numpy()[0]):
            continue
        c.append(auc(yy, rr))
    c = np.array(c)
    print(f"  U1b host BLOCK bootstrap (edge metric) sd={c.std(ddof=1):.4f}  "
          f"90% CI [{np.percentile(c,5):.4f}, {np.percentile(c,95):.4f}]  "
          f"(n={len(c)} draws)")

    # U2 window block bootstrap
    W = np.array(sorted(e["_win"].unique()))
    idx_by_win = {w: np.where(win_arr == w)[0] for w in W}
    f = []
    for _ in range(3000):
        ws = RNG.choice(W, size=len(W), replace=True)
        rows = np.concatenate([idx_by_win[w] for w in ws])
        yy = y_arr[rows]
        if yy.min() == yy.max():
            continue
        rr = win_rank(pd.Series(E_arr[rows]), pd.Series(win_arr[rows]),
                      tie_safe=True).to_numpy()
        f.append(auc(yy, rr))
    f = np.array(f)
    print(f"  U2 window block bootstrap  sd={f.std(ddof=1):.4f}  "
          f"90% CI [{np.percentile(f,5):.4f}, {np.percentile(f,95):.4f}]  "
          f"(n={len(f)} draws)")

    # U3 leave-one-positive-host-out on the EDGE metric: the most honest unit
    # available on a single capture. 5 folds, each dropping one infected host.
    e_aucs = []
    pos_hosts = [h for h, lab in zip(hosts, y) if lab == 1]
    for p in pos_hosts:
        keep = hs_arr != p
        rows = np.where(keep)[0]
        rr = win_rank(pd.Series(E_arr[rows]), pd.Series(win_arr[rows]),
                      tie_safe=True).to_numpy()
        e_aucs.append(auc(y_arr[rows], rr))
    e_aucs = np.array(e_aucs)
    print(f"\n  U3 leave-one-INFECTED-HOST-out, edge AUC per fold: "
          f"{np.round(e_aucs,4).tolist()}")
    print(f"     mean {e_aucs.mean():.4f}  sd {e_aucs.std(ddof=1):.4f}  "
          f"range [{e_aucs.min():.4f}, {e_aucs.max():.4f}]")
    print(f"     -> this is the SD that would apply to ANY scorer, because it")
    print(f"        measures how much the answer moves when one of the 5")
    print(f"        positives is removed. It is the honest 'is 0.9 real' scale.")

    print("\n  P(host-level AUC >= 0.9) under U1 bootstrap of the observed "
          "flow-count scorer:")
    print(f"    {np.mean(b >= 0.9):.6f}")
    print(f"  P(host-level AUC >= 0.9) under U0 (negatives only): "
          f"{np.mean(a >= 0.9):.6f}")

    # =====================================================================
    # PART B -- the flow-oracle ceiling, and its own uncertainty
    # =====================================================================
    print("\n" + "=" * 82)
    print("PART B -- the FLOW-ORACLE ceiling on the shipped edge metric")
    print("=" * 82)
    
    ey = e["y"].astype(int).to_numpy()

    # per-edge oracle: the score an edge gets if the detector knows exactly
    # which of THAT EDGE's own flows are botnet. Alignment is by merge, not by
    # positional map, and the length is asserted.
    eb = (d.assign(b=d["bot"]).groupby(["_win", "Src IP", "Dst IP"], sort=False)
            .agg(nb=("b", "sum"), nfl=("b", "size")).reset_index())
    ee2 = e.merge(eb, on=["_win", "Src IP", "Dst IP"], how="left")
    assert len(ee2) == len(e) and ee2["nb"].notna().all(), "edge oracle misaligned"
    ee2["edge_botfrac"] = ee2["nb"] / ee2["nfl"]
    for nm, col in (("PER-EDGE mean-pooled", "edge_botfrac"),
                    ("PER-EDGE max-pooled (presence)", "nb")):
        rr = win_rank(ee2[col].astype(float), ee2["_win"], tie_safe=True)
        print(f"  PERFECT flow detector, {nm:<30s} edge AUC = {auc(ey, rr):.4f}")

    # per-HOST oracle: pooled over the host's whole day, then broadcast to that
    # host's edges. This is the strongest oracle a HOST-representation can have.
    hm_frac = d.groupby("Src IP").apply(
        lambda s: float((s["_lab"] == BOTNET_LABEL).mean()), include_groups=False)
    hm_any = d.groupby("Src IP").apply(
        lambda s: float((s["_lab"] == BOTNET_LABEL).any()), include_groups=False)
    for nm, S in (("HOST-mean-pooled (day)", hm_frac),
                  ("HOST-max-pooled (day)", hm_any)):
        rr = win_rank(e["Src IP"].map(S).astype(float), e["_win"], tie_safe=True)
        print(f"  PERFECT flow detector, {nm:<30s} edge AUC = {auc(ey, rr):.4f}")

    print("\n  Same oracles, HOST-level target:")
    print(f"    host AUC (mean-pooled) = "
          f"{auc_host_sample(hm_frac[y == 1].to_numpy(), hm_frac[y == 0].to_numpy()):.4f}")
    print("  Same oracles, FLOW-level target: 1.0000 by construction")

    # =====================================================================
    # PART C -- how many independent units does Friday actually have?
    # =====================================================================
    print("\n" + "=" * 82)
    print("PART C -- effective sample size")
    print("=" * 82)
    print(f"  captures containing any Botnet-labelled flow: 1 (friday)")
    print(f"  infected hosts: {int(y.sum())}")
    print(f"  distinct C2 endpoints in those flows: "
          f"{d.loc[d['bot']==1,'Dst IP'].nunique()}  "
          f"ports: {d.loc[d['bot']==1,'Dst Port'].nunique()}")
    print(f"  distinct infected *IP addresses* that could ever be held out: "
          f"{d.loc[d['bot']==1,'Src IP'].nunique()}")
    print(f"  botnet flows per infected host: "
          f"{d[d['bot']==1].groupby('Src IP').size().to_dict()}")
    print("\n  => the 5 positives are 5 machines running the SAME tool talking")
    print("     to the SAME single endpoint. Their effective independence is")
    print("     far below 5, and the whole class has n_capture = 1.")


if __name__ == "__main__":
    main()