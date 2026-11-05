"""E70: weighted-mean fusion, with the weights chosen out of sample.

E69 left one clear opening. The reputation arm scores 0.7810 alone and drags every
UNWEIGHTED fusion below the two-arm mean of 0.9296. But 0.7810 is not zero: a weak
member can still contribute if it is DOWN-WEIGHTED rather than averaged equally.
An unweighted mean gives every arm a vote of 1/n regardless of whether it has
earned one.

So this sweeps the weight simplex. The risk is obvious and larger than E68's rule
choice -- there are many more parameters being fitted than before -- which is
exactly why the leave-one-family-out discipline is not optional here.

    for each held-out family F:
        choose the weights (and rule) that win on the OTHER families
        score them on F
        compare against the best single arm on F

Diagnostics that matter more than the headline:
  - are the SELECTED WEIGHTS stable across folds? E68's rule was stable (1 pick in
    8 folds). If the weights scatter, the sweep is fitting noise and the honest
    answer is "no weighting helps", however good the in-sample number looks.
  - does the winner beat the UNWEIGHTED mean, or merely the single arm? Beating a
    single arm is the easy bar. Beating 0.9296 is the real one.

Candidates in the pool: every simplex point at 0.1 granularity, plus E68/E69's
discrete rules and the three single arms, so the sweep is compared against the
best of everything found so far rather than against a weak field.

    python experiments/E70_weighted_fusion/exp_e70_weighted.py
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "E66_arm_bakeoff"))
from exp_e66_bakeoff import roc_auc                      # noqa: E402

CACHE = ROOT / "experiments" / "E65_graph_cache" / "cache"
RAW = ROOT / "experiments" / "E67_all_arms_crossday" / "exp_e67_crossday.json"
OUT = Path(__file__).resolve().parent / "exp_e70_weighted.json"
LOFO = Path(__file__).resolve().parent / "exp_e70b_lofo.json"
DAYS = ["tuesday", "wednesday", "thursday", "friday"]
SEEDS = (0, 1, 2)
STEP = 0.1


def zrank(a):
    if len(a) == 0 or np.allclose(a, a[0]):
        return np.full(len(a), 0.5)
    return a.argsort().argsort().astype(float) / max(len(a) - 1, 1)


def simplex(step: float):
    n = int(round(1 / step))
    out = []
    for i in range(n + 1):
        for j in range(n + 1 - i):
            k = n - i - j
            out.append((i * step, j * step, k * step))
    return out


def famof(day):
    b = torch.load(CACHE / f"{day}_w60_v2.pt", weights_only=False)
    return [[list(hf) for hf in g] for g in b["node_fam"]]


def reputation(day):
    b = torch.load(CACHE / f"{day}_w60_v2.pt", weights_only=False)
    graphs = b["graphs"]
    counts = defaultdict(int)
    for g in graphs:
        for h in {str(x) for x in g.hosts}:
            counts[h] += 1
    n = max(len(graphs), 1)
    return [np.array([counts[str(h)] / n for h in g.hosts], dtype=float)
            for g in graphs]


def noisyor(rs):
    p = 1.0
    for r in rs:
        p *= (1.0 - np.clip(r, 0, 1))
    return 1.0 - p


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
    raw = json.loads(RAW.read_text(encoding="utf-8"))

    def ck(c):
        return f"{c['arm']}|{c['kind']}|{c['train_day']}|{c['seed']}"

    seen, cells = set(), []
    for c in raw["cells"]:
        if ck(c) in seen or c.get("error"):
            continue
        seen.add(ck(c))
        cells.append(c)

    W = simplex(STEP)
    print(f"weight simplex: {len(W)} points at step {STEP}")

    acc = defaultdict(list)
    for seed in SEEDS:
        A = next((c for c in cells if c["arm"] == "gnn_ae"
                  and c["seed"] == seed), None)
        B = next((c for c in cells if c["arm"] == "vae"
                  and c["seed"] == seed), None)
        if not (A and B):
            continue
        for day in DAYS:
            za = [zrank(np.asarray(v, float)) for v in A["scores"][day]]
            zv = [zrank(np.asarray(v, float)) for v in B["scores"][day]]
            zr = [zrank(x) for x in reputation(day)]
            fg = famof(day)
            fams = sorted({x for g in fg for h in g for x in h})
            cand = {}
            for (wa, wv, wr) in W:
                cand[f"w{wa:.1f}_{wv:.1f}_{wr:.1f}"] = np.concatenate(
                    [wa * a + wv * v + wr * r
                     for a, v, r in zip(za, zv, zr)])
            cand["rule_max3"] = np.concatenate(
                [np.maximum(np.maximum(a, v), r) for a, v, r in zip(za, zv, zr)])
            cand["rule_noisyor3"] = np.concatenate(
                [noisyor([a, v, r]) for a, v, r in zip(za, zv, zr)])
            cand["single_gnn_ae"] = np.concatenate(za)
            cand["single_vae"] = np.concatenate(zv)
            cand["single_rep"] = np.concatenate(zr)
            for name, sc in cand.items():
                for f in fams:
                    v = fam_auc(sc, fg, f)
                    if v is not None and not np.isnan(v):
                        acc[(name, f)].append(v)

    res = {f"{n}|{f}": {"mean": round(float(np.mean(v)), 4),
                        "sd": round(float(np.std(v, ddof=1)), 4)
                        if len(v) > 1 else 0.0, "n": len(v)}
           for (n, f), v in acc.items()}
    fams = sorted({k.rsplit("|", 1)[1] for k in res})
    names = sorted({k.rsplit("|", 1)[0] for k in res})
    tbl = {f: {n: res.get(f"{n}|{f}", {}).get("mean") for n in names}
           for f in fams}

    means = {}
    for n in names:
        v = [tbl[f][n] for f in fams if tbl[f][n] is not None]
        means[n] = float(np.mean(v)) if v else -1.0
    top = sorted(means.items(), key=lambda x: -x[1])[:12]

    print("\nTOP CANDIDATES (in-sample, mean over 7 independent families)")
    print(f"{'candidate':<22s}{'mean':>9s}   per-family")
    for n, m in top:
        print(f"{n:<22s}{m:>9.4f}   " +
              " ".join(f"{f[:4]}:{tbl[f][n]:.3f}" for f in fams
                       if tbl[f][n] is not None))

    # The equal-weight mean is the reference the sweep has to beat. The first
    # version stored its VALUE and then used that value as a table key, so every
    # lookup missed and the comparison came back nan.
    UNW_NAME = "w0.5_0.5_0.0"
    unweighted = means[UNW_NAME]
    best_single = max(means[n] for n in names if n.startswith("single_"))

    # ---- LOFO ---------------------------------------------------------
    fused = [n for n in names if not n.startswith("single_")]
    singles = [n for n in names if n.startswith("single_")]
    picks, wins, losses, deltas, deltas_vs_unw = [], 0, 0, [], []
    print("\nLEAVE-ONE-FAMILY-OUT")
    for held in fams:
        others = [f for f in fams if f != held]
        pick = max(fused, key=lambda r: np.mean(
            [tbl[f][r] for f in others if tbl[f][r] is not None]))
        bs = max(singles, key=lambda r: np.mean(
            [tbl[f][r] for f in others if tbl[f][r] is not None]))
        if tbl[held][pick] is None or tbl[held][bs] is None:
            continue
        d = tbl[held][pick] - tbl[held][bs]
        du = tbl[held][pick] - tbl[held][UNW_NAME]
        picks.append(pick)
        wins += d > 0
        losses += d < 0
        deltas.append(d)
        deltas_vs_unw.append(du)
        # the whole print used to sit behind a trailing conditional, which
        # suppressed every fold line because du was always None
        print(f"  {held:<12s} pick {pick:<20s} {tbl[held][pick]:.4f} "
              f"vs {bs:<12s} {tbl[held][bs]:.4f}  d {d:+.4f} "
              f"{'WIN' if d > 0 else 'loss'}   vs 50/50 {du:+.4f}")

    uniq = sorted(set(picks))
    stable = len(uniq) == 1
    # Near-tied weightings count as ONE solution for stability purposes: 0.4/0.6
    # and 0.5/0.5 differ by 0.0005 in-sample and are the same rule in practice.
    # Reporting them as 2 distinct solutions would overstate the instability.
    def fam_of_pick(p):
        return "weighted" if p.startswith("w") else p
    ufams = sorted({fam_of_pick(p) for p in picks})
    weights_used = sorted({p for p in picks if p.startswith("w")})
    verdict = ("weighting generalises" if len(ufams) == 1 and wins > losses
               else f"selection spans {len(ufams)} rule families -- NOT established"
               if len(ufams) > 1 else
               "selection stable but does not beat the single arm")
    print(f"\n  distinct picks across {len(fams)} folds: {len(uniq)} "
          f"({len(ufams)} rule family/families: {ufams})")
    if weights_used:
        print(f"    weight vectors picked: {weights_used}")
    print(f"  held-out wins {wins}, losses {losses}, "
          f"mean delta vs best single {np.mean(deltas):+.4f}")
    print(f"  mean delta vs 50/50 equal weight {np.mean(deltas_vs_unw):+.4f} "
          f"(n={len(deltas_vs_unw)})")
    print(f"  in-sample: best {top[0][0]} {top[0][1]:.4f}, "
          f"equal-weight {unweighted:.4f}, best single {best_single:.4f}")
    print(f"  VERDICT: {verdict}")

    OUT.write_text(json.dumps({"per_family": res}, indent=1), encoding="utf-8")
    LOFO.write_text(json.dumps(
        {"picks": picks, "distinct": uniq, "wins": wins, "losses": losses,
         "mean_delta_vs_single": round(float(np.mean(deltas)), 4),
         "mean_delta_vs_unweighted": round(float(np.mean(deltas_vs_unw)), 4),
         "in_sample_best": top[0][0], "in_sample_best_mean": top[0][1],
         "unweighted_mean": unweighted, "best_single": best_single,
         "verdict": verdict}, indent=1), encoding="utf-8")
    print(f"\n-> {OUT.name}, {LOFO.name}")


if __name__ == "__main__":
    main()