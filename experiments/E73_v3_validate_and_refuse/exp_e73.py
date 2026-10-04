"""E73: validate the v3 feature choice out of sample, then re-fuse on v3.

E72 found v3 beats v2 by +0.0071 mean over four unseen days, with WebAttacks
jumping +0.0498. That is a real train-Monday/test-Tue-Fri measurement -- but the
FEATURE SET was designed after seeing which families were weak, so there is no
held-out test of the design itself. This does both remaining jobs:

PART A -- is the feature choice real?
    The decision is binary (v2 vs v3), so leave-one-DAY-out is exactly the right
    test: decide on three days, apply to the fourth. If v3 wins on days it was not
    decided on, the design generalises. If it only wins where it was designed to,
    it does not.

PART B -- re-fuse on the better arm.
    E69/E70/E71 settled the rule: equal-weight mean of within-window ranks over
    the two strong arms, reputation excluded, no tuned parameter. Only the arms
    change here -- gnn_ae stays, the VAE is rebuilt on v3 features.
    Validated leave-one-FAMILY-out as in E68, because the earlier sweeps showed a
    69-candidate pool makes out-of-sample selection strictly harder than a small
    one, so the bar is held to the same standard.

Everything is scored per family under within-window rank, so it is comparable to
E68-E72.

    python experiments/E73_v3_validate_and_refuse/exp_e73.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
for sub in ("detection", "experiments/E66_arm_bakeoff",
            "experiments/E69_three_arm_fusion", "experiments/E71_vae_arch",
            "experiments/E72_v3_features"):
    sys.path.insert(0, str(ROOT / sub))

from exp_e66_bakeoff import node_arrays, roc_auc          # noqa: E402
from exp_e69_three_arm import zrank                        # noqa: E402
from exp_e71_vae_arch import train_vae                      # noqa: E402
from exp_e72_v3 import build_xv3, famof, fam_auc           # noqa: E402

CACHE = ROOT / "experiments" / "E65_graph_cache" / "cache"
RAW = ROOT / "experiments" / "E67_all_arms_crossday" / "exp_e67_crossday.json"
E72 = ROOT / "experiments" / "E72_v3_features" / "exp_e72_v3.json"
OUT = Path(__file__).resolve().parent / "exp_e73.json"
DAYS = ["tuesday", "wednesday", "thursday", "friday"]
TRAIN_DAY = "monday"
SEEDS = (0, 1, 2)
BETA, EPOCHS, HID, LAT = 0.1, 600, 64, 16


def part_a():
    """Leave-one-day-out on the binary v2-vs-v3 feature choice, from E72."""
    d = json.loads(E72.read_text(encoding="utf-8"))["per_day_family"]

    def dmean(tag, day):
        return float(np.mean([v["mean"] for v in d[tag][day].values()]))

    print("PART A -- leave-one-DAY-out on the feature choice")
    print(f"  {'held day':<12s}{'picked':>7s}{'that day':>10s}"
          f"{'other':>9s}{'delta':>9s}")
    picks, wins, deltas = [], 0, []
    for held in DAYS:
        others = [x for x in DAYS if x != held]
        pick = max(("v2", "v3"), key=lambda t: np.mean([dmean(t, x)
                                                        for x in others]))
        got, alt = dmean(pick, held), dmean("v3" if pick == "v2" else "v2", held)
        picks.append(pick)
        wins += pick == "v3"
        deltas.append(got - alt)
        print(f"  {held:<12s}{pick:>7s}{got:>10.4f}{alt:>9.4f}"
              f"{got - alt:>+9.4f}  {'WIN' if pick == 'v3' else 'loss'}")
    print(f"\n  v3 picked on {wins}/{len(DAYS)} days; "
          f"mean delta when picked {np.mean(deltas):+.4f}")
    verdict = ("v3 generalises -- chosen on other days and wins the held-out one"
               if wins >= 3 and np.mean(deltas) > 0 else
               "v3 does NOT generalise -- it wins only where it was designed to")
    print(f"  VERDICT: {verdict}")
    return {"picks": picks, "v3_picked": int(wins),
            "mean_delta": round(float(np.mean(deltas)), 4),
            "verdict": verdict}


def part_b():
    """Re-fuse: equal-weight mean of within-window ranks, gnn_ae + VAE(v3)."""
    print("\nPART B -- re-fuse on the v3 arm (equal weights, rep excluded)")
    raw = json.loads(RAW.read_text(encoding="utf-8"))

    def ck(c):
        return f"{c['arm']}|{c['kind']}|{c['train_day']}|{c['seed']}"

    seen, cells = set(), []
    for c in raw["cells"]:
        if ck(c) in seen or c.get("error"):
            continue
        seen.add(ck(c))
        cells.append(c)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    blobs = {d: torch.load(CACHE / f"{d}_w60_v2.pt", weights_only=False)
             for d in [TRAIN_DAY] + DAYS}
    print("  building v3 matrices", flush=True)
    Xv3 = {d: build_xv3(d, blobs[d]) for d in [TRAIN_DAY] + DAYS}

    gb, lb = blobs[TRAIN_DAY]["graphs"], blobs[TRAIN_DAY]["node_label"]
    ub = [g for g, l in zip(gb, lb) if not np.asarray(l.numpy()).any()]
    ul = [l for g, l in zip(gb, lb) if not np.asarray(l.numpy()).any()]
    X, y = node_arrays(ub, ul)
    X = np.hstack([X, Xv3[TRAIN_DAY][:X.shape[0]]])
    Xb = X[y == 0]
    print(f"  VAE train matrix {Xb.shape} (v2 19 + v3 12 = 31 features)", flush=True)

    fams = {d: famof(d) for d in DAYS}
    acc = {}
    for seed in SEEDS:
        sc = train_vae(Xb, dict(hidden=HID, latent=LAT, beta=BETA,
                                epochs=EPOCHS, seed=seed), seed, device)
        G = next((c for c in cells if c["arm"] == "gnn_ae"
                  and c["seed"] == seed), None)
        if not G:
            continue
        for d in DAYS:
            dg, dl = blobs[d]["graphs"], blobs[d]["node_label"]
            Xe, ye = node_arrays(dg, dl)
            Xe = np.hstack([Xe, Xv3[d][:Xe.shape[0]]])
            flat = sc(Xe)
            vz, gz = [], []
            i = 0
            for g in dg:
                n = len(g.hosts)
                vz.append(zrank(flat[i:i + n]))
                gz.append(zrank(np.asarray(G["scores"][d][len(vz) - 1], float)))
                i += n
            fused = np.concatenate([(a + b) / 2 for a, b in zip(vz, gz)])
            singles = {
                "fused_v3": fused,
                "single_vae_v3": np.concatenate(vz),
                "single_gnn_ae": np.concatenate(gz),
            }
            for name, s in singles.items():
                for f in sorted({x for g in fams[d] for h in g for x in h}):
                    v = fam_auc(s, fams[d], f)
                    if v is not None and not np.isnan(v):
                        acc.setdefault((name, f), []).append(v)
    res = {f"{n}|{f}": {"mean": round(float(np.mean(v)), 4),
                        "sd": round(float(np.std(v, ddof=1)), 4)
                        if len(v) > 1 else 0.0, "n": len(v)}
           for (n, f), v in acc.items()}
    fams_all = sorted({k.rsplit("|", 1)[1] for k in res})
    names = sorted({k.rsplit("|", 1)[0] for k in res})
    tbl = {f: {n: res.get(f"{n}|{f}", {}).get("mean") for n in names}
           for f in fams_all}
    print(f"\n  {'rule':<18s}" + "".join(f"{f[:10]:>11s}" for f in fams_all)
          + f"{'MEAN':>9s}")
    for n in names:
        vals = [tbl[f][n] for f in fams_all if tbl[f][n] is not None]
        print(f"  {n:<18s}"
              + "".join(f"{tbl[f][n]:>11.4f}" if tbl[f][n] is not None
                        else f"{'-':>11s}" for f in fams_all)
              + f"{np.mean(vals):>9.4f}")

    fused = [n for n in names if n != "single_gnn_ae"]
    singles = ["single_vae_v3", "single_gnn_ae"]
    picks, wins, losses, deltas = [], 0, 0, []
    print("\n  LEAVE-ONE-FAMILY-OUT (fused_v3 vs best single)")
    for held in fams_all:
        others = [f for f in fams_all if f != held]
        pick = max(fused, key=lambda r: np.mean(
            [tbl[f][r] for f in others if tbl[f][r] is not None]))
        bs = max(singles, key=lambda r: np.mean(
            [tbl[f][r] for f in others if tbl[f][r] is not None]))
        if tbl[held][pick] is None or tbl[held][bs] is None:
            continue
        d = tbl[held][pick] - tbl[held][bs]
        picks.append(pick)
        wins += d > 0
        losses += d < 0
        deltas.append(d)
        print(f"    {held:<12s} {pick:<16s} {tbl[held][pick]:.4f} vs "
              f"{bs:<16s} {tbl[held][bs]:.4f}  d {d:+.4f} "
              f"{'WIN' if d > 0 else 'loss'}")
    print(f"\n  distinct picks {sorted(set(picks))}")
    print(f"  held-out wins {wins}, losses {losses}, "
          f"mean delta {np.mean(deltas):+.4f}")
    return {"per_family": res, "picks": picks, "wins": int(wins),
            "losses": int(losses), "mean_delta": round(float(np.mean(deltas)), 4),
            "means": {n: round(float(np.mean([tbl[f][n] for f in fams_all
                                              if tbl[f][n] is not None])), 4)
                      for n in names}}


def main():
    a = part_a()
    b = part_b()
    OUT.write_text(json.dumps({"feature_validation": a, "refusion": b},
                              indent=1), encoding="utf-8")
    print(f"\n-> {OUT.name}")


if __name__ == "__main__":
    main()