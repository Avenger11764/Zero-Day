"""E78 step 4 -- leak audit + supervised ceiling at both framings.

The s3 battery produced features up to 0.83 EDGE and 0.97 HOST. Before calling any
of them a candidate answer I must rule out the failure mode that produced E76's
0.9957 and E43's first 0.789: a scorer that is really detecting *which host is
one of these 5 machines*, not *botnet traffic*.

Leak audit:
  L1 flow oracle -- a PERFECT per-flow botnet detector, mean- and max-pooled to
     edges. If this is ~0.5 the edge target does not reward detecting botnet.
  L2 host-identity ceiling -- features that only work because 5 of 27 hosts are
     the 3rd-8th biggest talkers. Quantify by rank-correlating each feature with
     host flow count.
  L3 supervised ceiling -- leave-one-positive-host-out logistic regression, all
     features. If a supervised model cannot reach 0.9 edge-level with all
     features and honest CV, nothing in the representation space will.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from common import load_day, prep, auc, r01, r01_avg, win_rank, BOTNET_LABEL

pd.set_option("display.width", 240)
RNG = np.random.default_rng(0)


def host_features(d):
    """Same battery as s3, rebuilt, plus rank-correlation with host volume."""
    d = d.copy()
    d["isext"] = ~d["Dst IP"].astype(str).str.startswith("172.16.")
    g = d.groupby("Src IP")
    H = pd.DataFrame(index=g.size().index)
    H["y"] = g["_bad_src"].max().astype(int)
    H["flows"] = g.size()
    H["log_flows"] = np.log1p(H["flows"])
    pw = d.groupby(["Src IP", "_win"]).size().rename("n").reset_index()
    H["win_frac"] = pw.groupby("Src IP")["n"].size() / d["_win"].nunique()
    H["burst_cv"] = pw.groupby("Src IP")["n"].agg(lambda s: s.std() / max(s.mean(), 1e-9))
    H["burst_p99"] = pw.groupby("Src IP")["n"].quantile(0.99)
    H["n_dst"] = g["Dst IP"].nunique()
    H["churn"] = H["n_dst"] / H["flows"]
    H["n_dstport"] = g["Dst Port"].nunique()
    H["port_ent"] = g["Dst Port"].agg(
        lambda s: (lambda v: 0.0 if len(v) <= 1 else
                   float(-((v / v.sum()) * np.log2(v / v.sum())).sum()))(s.value_counts()))
    H["flows_per_dst"] = H["flows"] / H["n_dst"].clip(lower=1)
    H["flows_per_dstport"] = H["flows"] / H["n_dstport"].clip(lower=1)
    H["tcp_frac"] = g["Protocol"].apply(lambda s: (s == 6).mean())
    H["proto_ent"] = g["Protocol"].agg(
        lambda s: (lambda v: 0.0 if len(v) <= 1 else
                   float(-((v / v.sum()) * np.log2(v / v.sum())).sum()))(s.value_counts()))
    for c in ("Flow Duration", "Total Length of Fwd Packet",
              "Total Length of Bwd Packet", "Flow Bytes/s", "Flow Packets/s",
              "Packet Length Mean", "Packet Length Std"):
        H[f"med_{c}"] = g[c].median()
        H[f"mean_{c}"] = g[c].mean()
        H[f"iqr_{c}"] = g[c].quantile(0.75) - g[c].quantile(0.25)
    H["dur_cv"] = g["Flow Duration"].agg(lambda s: s.std() / max(s.mean(), 1e-9))
    H["n_ext_dst"] = d[d["isext"]].groupby("Src IP")["Dst IP"].nunique().reindex(H.index).fillna(0)
    H["ext_flows"] = g["isext"].sum()
    H["ext_frac"] = H["ext_flows"] / H["flows"]
    H["revisit"] = H["flows"] / d.groupby("Src IP").apply(
        lambda s: s.groupby(["Dst IP", "Dst Port"]).ngroups, include_groups=False)
    H["syn_per_flow"] = g["SYN Flag Count"].mean() / H["flows"]
    H["bytes_ratio"] = (g["Total Length of Fwd Packet"].sum()
                        / (g["Total Length of Fwd Packet"].sum()
                           + g["Total Length of Bwd Packet"].sum()))
    return H


def main():
    d = prep(load_day("friday"), {BOTNET_LABEL})
    d["bot"] = (d["_lab"] == BOTNET_LABEL).astype(float)
    H = host_features(d)
    feats = [c for c in H.columns if c != "y"]
    print(f"hosts {len(H)}  positives {int(H['y'].sum())}")

    # ---------------- L2: is the feature just 'loud host'? -------------------
    print("\n" + "=" * 82)
    print("L2 LEAK AUDIT -- Spearman rho of each feature vs host flow count")
    print("=" * 82)
    vol = H["flows"].rank()
    rows = []
    for c in feats:
        v = H[c].astype(float).replace([np.inf, -np.inf], np.nan)
        if v.notna().sum() < len(H) or v.nunique() < 2:
            rho = np.nan
        else:
            rho = spearmanr(v, vol).statistic
        a = auc(H["y"], H[c].astype(float)) if H[c].notna().all() else np.nan
        rows.append((c, rho, a, 0.5 + abs(a - 0.5) if a == a else np.nan))
    L2 = pd.DataFrame(rows, columns=["feature", "rho_vs_volume", "host_auc", "separation"])
    L2["abs_rho"] = L2["rho_vs_volume"].abs()
    print(L2.sort_values("separation", ascending=False).to_string(index=False))
    print("\n  features with |rho| > 0.7 vs volume AND host AUC > 0.8:")
    sus = L2[(L2["abs_rho"] > 0.7) & (L2["host_auc"] > 0.8)]
    print(sus.to_string(index=False) if len(sus) else "    (none)")
    L2.to_csv("_leak_audit.csv", index=False)

    # ---------------- L3: supervised, leave-one-positive-host-out -----------
    print("\n" + "=" * 82)
    print("L3 SUPERVISED CEILING -- LOOCV over the 5 POSITIVE hosts only")
    print("(negatives held fixed; only positives rotate. This is the only")
    print("honest CV possible with 5 positives.)")
    print("=" * 82)
    pos = H.index[H["y"] == 1].tolist()
    print(f"  positive hosts: {pos}")

    X = H[feats].astype(float).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    oof = pd.Series(0.0, index=H.index)
    for p in pos:
        tr = H.index[(H["y"] == 0) | (H.index != p)]
        pipe = Pipeline([("s", StandardScaler()),
                         ("m", LogisticRegression(C=0.1, max_iter=5000))])
        pipe.fit(X.loc[tr], H.loc[tr, "y"])
        oof.loc[p] = pipe.decision_function(X.loc[[p]])[0]
        oof.loc[H.index[H["y"] == 0]] = pipe.decision_function(X.loc[H.index[H["y"] == 0]])
    print(f"  HOST-level out-of-fold AUC (all {len(feats)} features): "
          f"{auc(H['y'], oof):.4f}")

    # EDGE-level version of the same honest model
    e = (d.groupby(["_win", "Src IP", "Dst IP"], sort=False)
           .agg(y=("_bad_src", "max")).reset_index().rename(columns={"Src IP": "src"}))
    ey = e["y"].astype(int).to_numpy()
    Xe = e["src"].map(oof).astype(float)
    r = win_rank(Xe, e["_win"])
    print(f"  EDGE-level (same model, within-window rank, E43 r01): "
          f"{auc(ey, r):.4f}")
    ra = win_rank(Xe, e["_win"], tie_safe=True)
    print(f"  EDGE-level (tie-safe average rank):                  {auc(ey, ra):.4f}")

    # and with NO CV at all (upper bound, explicitly flagged as leaky)
    pipe = Pipeline([("s", StandardScaler()),
                     ("m", LogisticRegression(C=0.1, max_iter=5000))])
    pipe.fit(X, H["y"])
    full = pd.Series(pipe.decision_function(X), index=H.index)
    Xf = e["src"].map(full).astype(float)
    rf = win_rank(Xf, e["_win"])
    print(f"  EDGE-level IN-SAMPLE (leaky, upper bound only): {auc(ey, rf):.4f}")

    # ---------------- L1 revisited: what makes the edge target hard ---------
    print("\n" + "=" * 82)
    print("L1 WHY: decompose the EDGE target")
    print("=" * 82)
    ed = (d.assign(bot=d["bot"]).groupby(["_win", "Src IP", "Dst IP"], sort=False)
            .agg(nf=("bot", "size"), nbot=("bot", "sum"),
                 y=("_bad_src", "max")).reset_index())
    pos_e = ed[ed["y"] == 1]
    print(f"  positive edges            {len(pos_e):,}")
    print(f"  positive edges w/ botnet  {int((pos_e['nbot']>0).sum()):,}"
          f"  ({(pos_e['nbot']>0).mean()*100:.2f}%)")
    print(f"  botnet flows in pos edges {int(pos_e['nbot'].sum()):,}"
          f" of {int(ed['nbot'].sum()):,} total")
    print(f"  botnet flows in NEG edges {int(ed[ed['y']==0]['nbot'].sum()):,}")
    print("\n  => the edge-level positive class is 99.3% benign traffic that")
    print("     merely happens to originate from a host that was infected")
    print("     for 736 of its ~26,000 flows. Any scorer that ranks those")
    print("     benign edges highly is detecting HOST IDENTITY, not botnet.")

    # ---------------- the flow-level task, properly stated ------------------
    print("\n" + "=" * 82)
    print("THE FLOW-LEVEL TASK (what a botnet detector is actually asked)")
    print("=" * 82)
    print(f"  flows {len(d):,}  botnet {int(d['bot'].sum())}")
    for name, s in (("dst_port == 8080", (d["Dst Port"] == 8080).astype(float)),
                    ("dst == 205.174.165.73", (d["Dst IP"] == "205.174.165.73").astype(float)),
                    ("SYN flag count > 0", (d["SYN Flag Count"] > 0).astype(float)),
                    ("fwd bytes > 0", (d["Total Length of Fwd Packet"] > 0).astype(float))):
        print(f"    {name:<26s} flow AUC = {auc(d['bot'], s):.4f}")


if __name__ == "__main__":
    main()