"""E89: the 12 fusion operators, re-run against a k=5 graph arm.

WHY THIS RUN EXISTS
-------------------
E88 established the thing this session was missing. E43's README states "E21 chose
`repfuse` as the production fusion rule", and repfuse fuses the two reputation views
WITHOUT reading m5b. So Botnet's shipped 0.709 is graph-free, which is why the
graph arm sitting at 0.442 went unnoticed for the whole project.

E86/E87 then took m5b from 0.4663 to 0.8929 with similarity edges (k=5), improving
all five families, with k chosen on the four non-Botnet families.

But a better single arm does not automatically give a better fusion. The operators
E43 and E74 rejected were rejected for a specific, stated reason: they route through
a useless m5b. E43's own Botnet row --
    m5b 0.442 | m5a 0.586 | noisyor 0.504 | repfuse 0.709 | OPT1 0.638 | OPT2 0.543
-- shows every m5b-dependent operator losing to the graph-free repfuse. With m5b at
0.89 that reason no longer holds, so the sweep has to be repeated rather than
inherited.

THE OPERATOR OF INTEREST
------------------------
`mean_m5b_rep` = mean of the two ranks (m5b, repfuse). This is the "mean, not max"
conclusion E68/E69 reached and E74 confirmed in E43's own pipeline, and it is the
operator that treats the graph arm as a peer of the reputation arm instead of
routing everything through noisy-or/max. If k=5 helps anywhere, it helps here.

PROTOCOL, AND WHY IT IS COMPARABLE
----------------------------------
`operators()` and `r01` are imported from E74 unchanged, including its rep_fuse
order-of-operations fix (E43 averages the RAW reputation views, then ranks; E74's
first version ranked first and misreported Botnet repfuse as 0.526). The graph arm
is the ONLY thing that varies with k: same training routine (E17's 400-epoch
last-20%-windows val holdout), same Monday benign set, same seeds.

The k=0 column is therefore a within-run control that must reproduce E43/E74's
published numbers, not a fresh baseline to be trusted blindly.

    python experiments/E89_operators_k5/exp_e89_ops.py --seeds 0 --ks 0 5
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "detection"))
sys.path.insert(0, str(ROOT / "experiments" / "E43_fusion_rule"))
sys.path.insert(0, str(ROOT / "experiments" / "E74_edge_level_rule"))
sys.path.insert(0, str(ROOT / "experiments" / "E88_fused_k"))

import exp_e43_fusion_rules as E43                                       # noqa: E402
from exp_e74_edge import operators                                         # noqa: E402
from detection.graph_builder import build_graphs as _real                # noqa: E402
from exp_e88_fused import train_e17, load_m5a                             # noqa: E402

OUT = Path(__file__).resolve().parent / "exp_e89_ops.json"

# E74's published Botnet operators, for the k=0 control check.
E74_BOTNET = {"single_m5b": 0.468, "single_m5a": 0.580, "repfuse": 0.723}


def patch_k(k):
    def patched(df, window_seconds, feature_set):
        return _real(df, window_seconds=window_seconds, feature_set=feature_set, k=k)
    E43.build_graphs = patched


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="*", default=[0])
    ap.add_argument("--ks", type=int, nargs="*", default=[0, 5])
    a = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    from detection.graph_builder import normalize_columns, read_flows
    d = normalize_columns(read_flows(
        ROOT / "data" / "CICIDS2017_improved" / "monday.csv"))
    d = d[d["label"].astype(str).str.strip().str.upper() == "BENIGN"]
    d = d[d["src_ip"].map(lambda v: isinstance(v, str))
          & d["dst_ip"].map(lambda v: isinstance(v, str))]

    import exp_e43_fusion_rules as E43
    # E43.M5A only registers seeds 0-3, so `--seeds 4 5` previously died on a KeyError.
    # Checkpoints s4/s5 were trained with E18's recipe (60 epochs, improved Monday
    # canonical) and now live beside s1-s3 in the E21_band folder. Registering them
    # here rather than editing E43 keeps the shipped module untouched.
    band = ROOT / "experiments" / "E21_band"
    for s in range(0, 8):
        p = band / f"m5a_revived_improved_s{s}.pt"
        if s not in E43.M5A and p.exists():
            E43.M5A[s] = p
    missing = [s for s in a.seeds if s not in E43.M5A]
    if missing:
        raise SystemExit(f"no m5a checkpoint for seed(s) {missing}; train them with "
                         f"exp_e18_retrain_m5a_improved.main(60, seed, out)")

    res: dict = {"cells": {}}
    if OUT.exists():
        try:
            res["cells"] = json.loads(OUT.read_text(encoding="utf-8")).get("cells", {})
            print(f"resuming -- cached k: {list(res['cells'])}")
        except json.JSONDecodeError:
            pass

    for k in a.ks:
        ck = res["cells"].setdefault(str(k), {})
        patch_k(k)
        graphs = _real(d, window_seconds=60, feature_set="v2", k=k)
        print(f"\n{'=' * 72}\nk={k}: {len(graphs)} Monday benign graphs, mean edges "
              f"{np.mean([g.edge_index.shape[1] for g in graphs]):.0f}\n{'=' * 72}")
        for sd in a.seeds:
            if str(sd) in ck:
                print(f"  seed {sd} cached")
                continue
            torch.manual_seed(sd)
            m5b, sc_b, best, ntr, nva = train_e17(graphs, sd, device)
            rev, ra = load_m5a(sd, device)
            print(f"  seed {sd} graph arm: {ntr}/{nva} windows, best val {best:.6f}")
            row = {}
            for fam in E43.FAMS:
                recs = E43.run_family(fam, m5b, sc_b, rev, ra, device)
                row[fam] = operators(recs)
                bt = ("m5b %.3f  repfuse %.3f  mean_m5b_rep %.3f"
                      % (row[fam]["single_m5b"], row[fam]["repfuse"],
                         row[fam]["mean_m5b_rep"]))
                print(f"    {fam:13s} {bt}", flush=True)
                OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
            ck[str(sd)] = row
            OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")

    # Operators are SKIPPED per family when a family has <2 distinct labels, so the
    # available key set differs between cells. Taking keys from one arbitrary cell
    # (the first version did exactly that) raises KeyError on the rest. Intersect.
    avail = None
    for k in a.ks:
        for s in a.seeds:
            for fam in E43.FAMS:
                keys = {o for o in res["cells"].get(str(k), {}).get(str(s), {})
                        .get(fam, {}) if not o.startswith("_")}
                avail = keys if avail is None else (avail & keys)
    ops = sorted(avail or [])

    seeds_done = [s for s in a.seeds]
    print(f"\n{'operator':16s}" + "".join(f"{'Botnet k=' + str(k):>14s}"
                                          for k in a.ks)
          + f"{'delta':>10s}" + "".join(f"{'other-fam k=' + str(k):>16s}"
                                         for k in a.ks))
    for op in ops:
        # Seeds come from argparse as ints but JSON object keys are strings. The
        # first two versions of this table indexed with the raw int and raised
        # KeyError: 0 after every cell had already been computed and cached.
        bt = [float(np.mean([res["cells"][str(k)][str(s)]["Botnet"][op]
                             for s in seeds_done
                             if str(s) in res["cells"][str(k)]])) for k in a.ks]
        oth = []
        for k in a.ks:
            fam_m = []
            for fam in E43.FAMS:
                if fam == "Botnet":
                    continue
                v = [res["cells"][str(k)][str(s)][fam][op] for s in seeds_done
                     if str(s) in res["cells"][str(k)]
                     and op in res["cells"][str(k)][str(s)][fam]]
                if v:
                    fam_m.append(float(np.mean(v)))
            oth.append(float(np.mean(fam_m)) if fam_m else float("nan"))
        d = bt[-1] - bt[0] if len(bt) > 1 else float("nan")
        sd = [float(np.std([res["cells"][str(k)][str(s)]["Botnet"][op]
                            for s in seeds_done
                            if str(s) in res["cells"][str(k)]], ddof=1))
              for k in a.ks]
        print(f"{op:16s}" + "".join(f"{v:>9.4f}+-{e:<4.2f}" for v, e in zip(bt, sd))
              + f"{d:>10.4f}" + "".join(f"{v:>16.4f}" for v in oth))
    print("  (other-fam = mean over PortScan, DDoS, Infiltration, WebAttacks)")

    if "0" in res["cells"]:
        print("\nK=0 CONTROL vs E74's published Botnet operators:")
        for op, pub in E74_BOTNET.items():
            v = [res["cells"]["0"][str(s)]["Botnet"][op] for s in seeds_done
                 if str(s) in res["cells"]["0"]]
            got = float(np.mean(v)) if v else float("nan")
            print(f"  {op:16s} here {got:.4f}   E74 {pub:.3f}   "
                  f"{'MATCH' if abs(got - pub) <= 0.03 else 'MISMATCH'}")
    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"\n-> {OUT.name}")


if __name__ == "__main__":
    main()