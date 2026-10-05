"""E78 step 7 -- THE CENTRAL TEST, apples-to-apples with E43.

Claim under test: a PERFECT per-flow botnet detector caps at ~0.51 on E43's
edge metric, so E43's 0.709 cannot be coming from botnet evidence -- it is
coming from host identity. If true, a trivial label-free host-identity scorer
must BEAT the shipped repfuse under E43's exact metric and ranking code.

Method: run E43's own run_family() for Botnet (its arm scores verbatim, its
own r01 within-window rank, its own require_window_groups guard), then score
the SAME edge records with trivial host-identity scorers and compare. Nothing
is re-implemented, so the comparison is not a metric mismatch.

Also: recompute the flow-oracle on E43's actual edge list, not my rebuild.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from common import ROOT, load_day, prep, auc, r01_avg, BOTNET_LABEL, CACHE

for sub in ("detection", "experiments", "experiments/E43_fusion_rule"):
    sys.path.insert(0, str(ROOT / sub))

pd.set_option("display.width", 220)


def main():
    import exp_e43_fusion_rules as E43
    from exp_e43_fusion_rules import r01
    from eval_guards import require_window_groups
    from exp_m5a_revival import MinMax, CtxScaler, RevivedAE
    from detection.gnn_model import GraphAutoencoder, NodeScaler

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sd = 0
    gb = torch.load(E43.DET / E43.M5B[sd], map_location="cpu", weights_only=True)
    m5b = GraphAutoencoder(in_dim=19)
    m5b.load_state_dict(gb["model"]); m5b.eval().to(device)
    sc_b = NodeScaler().load_state_dict(gb["scaler"])
    b = torch.load(E43.M5A[sd], map_location="cpu", weights_only=False)
    rev = RevivedAE(b["input_dim"]); rev.load_state_dict(b["state_dict"]); rev.eval().to(device)
    ra = {"canon": b["canonical"], "fmm": MinMax(), "csc": CtxScaler()}
    ra["fmm"].lo, ra["fmm"].hi = b["flow_lo"], b["flow_hi"]
    ra["csc"].lo, ra["csc"].hi = b["ctx_lo"], b["ctx_hi"]

    print(f"running E43.run_family('Botnet') on seed {sd} ...", flush=True)
    recs = E43.run_family("Botnet", m5b, sc_b, rev, ra, device)
    for r in recs:
        r["rep_fuse"] = (r["rep_b"] + r["rep_a"]) / 2.0
    R = pd.DataFrame(recs).reset_index(drop=True)
    print(f"  {len(R):,} edge records, {int(R['y'].sum()):,} positive, "
          f"{R['win'].nunique():,} windows")

    # E43's own guard, then E43's own rank, then E43's own AUC
    require_window_groups(R["win"].to_numpy(), len(R), context="E78 rank groups")
    res = E43.evaluate(recs)
    print("\nE43.evaluate() reproduced verbatim on seed 0:")
    for k in ("m5b", "m5a", "noisyor", "repfuse", "opt1_persist",
              "opt2_rankmax", "opt3_burst"):
        print(f"    {k:<13s} {res[k]:.4f}")
    print(f"    E43 published Botnet repfuse = 0.7092 (4-seed mean 0.709±0.025)")

    y = R["y"].to_numpy()

    def rk(vals):
        """E43's exact within-window rank, applied to an arbitrary vector."""
        R["_tmp"] = np.asarray(vals, dtype=float)
        out = R.groupby("win")["_tmp"].transform(lambda s: r01(s.to_numpy()))
        del R["_tmp"]
        return out

    # ---- trivial host-identity scorers, on E43's own edge records ----------
    d = prep(load_day("friday"), {BOTNET_LABEL})
    vol = d.groupby("Src IP").size().astype(float)
    d["bot"] = (d["_lab"] == BOTNET_LABEL).astype(float)
    hb_frac = d.groupby("Src IP")["bot"].mean()
    nwin_host = d.groupby("Src IP")["_win"].nunique()

    # map each E43 edge record to its src host via the same key
    ei = (d.groupby(["_win", "Src IP", "Dst IP"], sort=False)
            .agg(y=("_bad_src", "max")).reset_index())
    assert len(ei) == len(R), f"E43 edges {len(R)} vs my rebuild {len(ei)}"

    print("\n" + "=" * 84)
    print("TRIVIAL HOST-IDENTITY SCORERS on E43's own edge records and rank code")
    print("=" * 84)
    cands = {
        "repfuse  (SHIPPED 0.7092)": R["rep_fuse"].to_numpy(),
        "m5b": R["m5b"].to_numpy(),
        "m5a": R["m5a"].to_numpy(),
        "host total flow count (label-free)": ei["Src IP"].map(vol).to_numpy(),
        "host windows present (label-free)": ei["Src IP"].map(nwin_host).to_numpy(),
        "host botnet-flow FRACTION (ORACLE)": ei["Src IP"].map(hb_frac).to_numpy(),
    }
    for nm, v in cands.items():
        r = rk(v)
        print(f"    {nm:<40s} edge AUC = {auc(y, r):.4f}")

    # ---- the flow oracle ON E43's edge records ----------------------------
    print("\n" + "=" * 84)
    print("FLOW ORACLE on E43's own edge records")
    print("=" * 84)
    eb = (d.assign(b=d["bot"]).groupby(["_win", "Src IP", "Dst IP"], sort=False)
            .agg(nb=("b", "sum"), nfl=("b", "size")).reset_index())
    ei2 = ei.merge(eb, on=["_win", "Src IP", "Dst IP"], how="left")
    assert len(ei2) == len(R) and ei2["nb"].notna().all()
    for nm, v in (("per-edge botnet fraction (mean pool)",
                   (ei2["nb"] / ei2["nfl"]).to_numpy()),
                  ("per-edge botnet presence (max pool)",
                   ei2["nb"].to_numpy())):
        r = rk(v)
        R["_tmp"] = np.asarray(v, dtype=float)
        rt = R.groupby("win")["_tmp"].transform(lambda s: r01_avg(s.to_numpy()))
        del R["_tmp"]
        print(f"    PERFECT flow detector, {nm:<42s} E43 r01 = {auc(y, r):.4f}"
              f"  tie-safe = {auc(y, rt):.4f}")

    # ---- the decisive decomposition --------------------------------------
    print("\n" + "=" * 84)
    print("DECOMPOSITION: split the positive edges by whether they carry attack")
    print("=" * 84)
    # ei2 = e merged with the oracle counts; e carries the E43 label as "y"
    pos = ei["y"].to_numpy().astype(bool)
    carries = ei2["nb"].to_numpy() > 0
    assert len(ei2) == len(ei)
    print(f"  positive edges                    {int(pos.sum()):,}")
    print(f"  positive edges carrying botnet    {int((pos & carries).sum()):,}")
    print(f"  positive edges 100% benign        {int((pos & ~carries).sum()):,}")
    print(f"  ALL botnet-labelled flows in the capture: "
          f"{int(ei2['nb'].sum()):,}")
    print(f"  botnet flows sitting in NEGATIVE edges: "
          f"{int(ei2.loc[~pos, 'nb'].sum()):,}")

    print("\n  Restricting the positive class to the edges that ACTUALLY carry")
    print("  attack (the honest botnet-detection target):")
    keep = carries | (~pos)
    r_or = rk((ei2["nb"] / ei2["nfl"]).to_numpy())
    rf = rk(ei["Src IP"].map(vol).to_numpy())
    rr = rk(R["rep_fuse"].to_numpy())
    print(f"    positives {int((pos & carries).sum()):,} real attack edges, "
          f"negatives {int((~pos).sum()):,}")
    print(f"    PERFECT flow detector AUC on that target = {auc(y[keep], r_or[keep]):.4f}")
    print(f"    host flow count     AUC on that target = {auc(y[keep], rf[keep]):.4f}")
    print(f"    repfuse (shipped)   AUC on that target = {auc(y[keep], rr[keep]):.4f}")

    # ---- TIE-HANDLING ARTEFACT: this is a real bug, report it --------------
    print("\n" + "=" * 84)
    print("BUG FOUND (reported, not fixed): E43's r01 does not average ties")
    print("=" * 84)
    print("  r01 = np.argsort(np.argsort(x)) assigns a distinct rank to every")
    print("  element in POSITION order. A host-constant score therefore gets")
    print("  arbitrary ranks, so the metric depends on row order, not on the")
    print("  score. Measured on the same scorers, same edge records:")
    for nm, v in (("host flow count", ei["Src IP"].map(vol).to_numpy()),
                  ("host botnet FRACTION oracle", ei["Src IP"].map(hb_frac).to_numpy()),
                  ("m5b (continuous, few ties)", R["m5b"].to_numpy()),
                  ("repfuse (shipped)", R["rep_fuse"].to_numpy())):
        R["_tmp"] = np.asarray(v, dtype=float)
        a_pos = auc(y, R.groupby("win")["_tmp"].transform(lambda s: r01(s.to_numpy())))
        a_tie = auc(y, R.groupby("win")["_tmp"].transform(lambda s: r01_avg(s.to_numpy())))
        print(f"    {nm:<32s} E43 r01 = {a_pos:.4f}   tie-safe = {a_tie:.4f}"
              f"   delta {a_tie - a_pos:+.4f}")
        del R["_tmp"]


if __name__ == "__main__":
    main()