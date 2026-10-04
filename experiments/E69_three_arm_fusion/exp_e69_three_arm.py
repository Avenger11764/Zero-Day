"""E69: three-arm fusion including a reputation input, with noisy-or included.

E68 found that `mean` beats the best single arm on 8 of 8 held-out families, and
that the shipped rank-max rule is the worst sensible one. But E68 had only two
arms and, critically, **no reputation input** -- and reputation is what produced
Botnet 0.709 in E43. So the open question is real:

    does `mean` still win once a reputation-type signal is in the mix, and does it
    beat the operator E43 actually ships (noisy-or)?

THE REPUTATION ARM
------------------
E43 computes reputation at EDGE level from a running mean over windows. This is
node level over the E65 cache, so it cannot be E43's exact quantity and does not
claim to be. It is the same idea reduced to what the cache supports and, crucially,
it is **label-free**: a host's persistence = the fraction of that day's windows in
which it appears at all.

Botnet and PortScan hosts persist across the day; ordinary clients churn in and
out. That is the signal reputation exploits, and it needs no attack labels.

This is a proxy, not a reproduction. Stated as such, because the alternative --
bridging E43's edge-level pipeline onto the node-level cache -- is a different
experiment and would not test the same question.

RULES, including the one E43 ships
----------------------------------
  singles                  each arm alone
  mean / min / max         elementwise over within-window ranks
  noisyor                  1 - prod(1 - r_i)     <-- E43's actual operator
  mean2 variants           mean of each PAIR, to see what each arm contributes
  mean3 / noisyor2         all three

Then leave-one-family-out on the winner, as E68b did, so the chosen rule is never
scored on the family that selected it.

    python experiments/E69_three_arm_fusion/exp_e69_three_arm.py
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
OUT = Path(__file__).resolve().parent / "exp_e69_three_arm.json"
LOFO = Path(__file__).resolve().parent / "exp_e69b_lofo.json"
DAYS = ["tuesday", "wednesday", "thursday", "friday"]
SEEDS = (0, 1, 2)


def zrank(a):
    if len(a) == 0 or np.allclose(a, a[0]):
        return np.full(len(a), 0.5)
    return a.argsort().argsort().astype(float) / max(len(a) - 1, 1)


def famof(day):
    b = torch.load(CACHE / f"{day}_w60_v2.pt", weights_only=False)
    return [[list(hf) for hf in g] for g in b["node_fam"]]


def reputation(day):
    """Label-free persistence: fraction of the day's windows containing the host.

    Returns per-graph list of float arrays, matching the stored arms' layout.
    Computed from the cache's `hosts` only -- never from labels.
    """
    b = torch.load(CACHE / f"{day}_w60_v2.pt", weights_only=False)
    graphs = b["graphs"]
    counts: dict[str, int] = defaultdict(int)
    for g in graphs:
        for h in {str(x) for x in g.hosts}:
            counts[h] += 1
    n = max(len(graphs), 1)
    out = []
    for g in graphs:
        out.append(np.array([counts[str(h)] / n for h in g.hosts], dtype=float))
    return out


def noisyor(rs):
    p = 1.0
    for r in rs:
        p *= (1.0 - np.clip(r, 0, 1))
    return 1.0 - p


def build_rules(A, V, R):
    """A, V, R: per-graph lists of float arrays. Returns {name: flat scores}.

    PROTOCOL CONSISTENCY -- this is the second version. The first left the three
    SINGLE arms on raw pooled scores while every fused rule used within-window
    ranks, so the leave-one-family-out comparison was rank-fusion against a
    raw-pooled single and the LOFO reported a false negative. Both are now
    within-window ranked, matching E68's wwrank protocol, so singles and fusions
    are on the same footing.
    """
    out = {}
    ca = lambda d: [zrank(x) for x in d]                  # noqa: E731
    za, zv, zr = ca(A), ca(V), ca(R)
    out["single_gnn_ae"] = np.concatenate(za)
    out["single_vae"] = np.concatenate(zv)
    out["single_rep"] = np.concatenate(zr)
    cat = lambda d: np.concatenate(d)                    # noqa: E731
    out["mean3"] = cat([(a + v + r) / 3 for a, v, r in zip(za, zv, zr)])
    out["mean_gnn_vae"] = cat([(a + v) / 2 for a, v in zip(za, zv)])
    out["mean_gnn_rep"] = cat([(a + r) / 2 for a, r in zip(za, zr)])
    out["mean_vae_rep"] = cat([(v + r) / 2 for v, r in zip(zv, zr)])
    out["max3"] = cat([np.maximum(np.maximum(a, v), r)
                       for a, v, r in zip(za, zv, zr)])
    out["min3"] = cat([np.minimum(np.minimum(a, v), r)
                       for a, v, r in zip(za, zv, zr)])
    out["noisyor3"] = cat([noisyor([a, v, r]) for a, v, r in zip(za, zv, zr)])
    out["noisyor_gnn_vae"] = cat([noisyor([a, v]) for a, v in zip(za, zv)])
    out["noisyor_gnn_rep"] = cat([noisyor([a, r]) for a, r in zip(za, zr)])
    out["noisyor_vae_rep"] = cat([noisyor([v, r]) for v, r in zip(zv, zr)])
    # raw-pooled variants, kept ONLY so the protocol difference stays visible
    out["_rawpool_single_vae"] = np.concatenate(V)
    out["_rawpool_single_rep"] = np.concatenate(R)
    return out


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
    if 1 not in lb:
        return None
    return roc_auc(sc, lb)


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

    acc = defaultdict(list)
    for seed in SEEDS:
        A = next((c for c in cells if c["arm"] == "gnn_ae"
                  and c["seed"] == seed), None)
        B = next((c for c in cells if c["arm"] == "vae"
                  and c["seed"] == seed), None)
        if not (A and B):
            continue
        for day in DAYS:
            a = [np.asarray(v, float) for v in A["scores"][day]]
            b = [np.asarray(v, float) for v in B["scores"][day]]
            r = reputation(day)
            fg = famof(day)
            rules = build_rules(a, b, r)
            for name, sc in rules.items():
                for f in sorted({x for g in fg for h in g for x in h}):
                    v = fam_auc(sc, fg, f)
                    if v is not None and not np.isnan(v):
                        acc[(name, f)].append(v)

    res = {f"{n}|{f}": {"mean": round(float(np.mean(v)), 4),
                        "sd": round(float(np.std(v, ddof=1)), 4)
                        if len(v) > 1 else 0.0, "n": len(v)}
           for (n, f), v in acc.items()}
    OUT.write_text(json.dumps({"per_family": res}, indent=1), encoding="utf-8")

    fams = sorted({k.rsplit("|", 1)[1] for k in res})
    names = sorted({k.rsplit("|", 1)[0] for k in res})
    tbl = {f: {n: res.get(f"{n}|{f}", {}).get("mean") for n in names}
           for f in fams}
    print("THREE-ARM FUSION (node level, within-window rank, mean over 3 seeds)")
    print("rep = label-free host persistence. noisyor* = E43's shipped operator.")
    print()
    print(f"{'rule':<18s}" + "".join(f"{f[:11]:>12s}" for f in fams)
          + f"{'MEAN':>10s}")
    order = []
    for n in names:
        vals = [tbl[f][n] for f in fams if tbl[f][n] is not None]
        order.append((n, float(np.mean(vals)) if vals else -1))
    for n, m in sorted(order, key=lambda x: -x[1]):
        cells_ = "".join(
            f"{tbl[f][n]:>12.4f}" if tbl[f][n] is not None else f"{'-':>12s}"
            for f in fams)
        print(f"{n:<18s}{cells_}{m:>10.4f}")

    # ---- leave-one-family-out on the winner --------------------------
    # Rules prefixed "_" are diagnostics showing what raw-pooling does; they are
    # neither fusion candidates nor singles. Leaving them in let the LOFO "pick"
    # a single arm twice and compare it against itself.
    fused = [n for n in names
             if not n.startswith("single_") and not n.startswith("_")]
    singles = [n for n in names
               if n.startswith("single_") and not n.startswith("_")]
    picks, wins, losses, deltas = [], 0, 0, []
    for held in fams:
        others = [f for f in fams if f != held]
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
        print(f"  held out {held:<12s} picked {pick:<16s} "
              f"{tbl[held][pick]:.4f} vs {bs:<16s} {tbl[held][bs]:.4f} "
              f"delta {d:+.4f} {'WIN' if d > 0 else 'loss'}")
    verdict = ("generalises" if len(set(picks)) == 1 and wins > losses
               else "NOT established")
    print(f"\n  distinct picks: {sorted(set(picks))}")
    print(f"  held-out wins {wins}, losses {losses}, "
          f"mean delta {np.mean(deltas):+.4f}")
    print(f"  VERDICT: {verdict}")
    LOFO.write_text(json.dumps(
        {"picks": picks, "wins": wins, "losses": losses,
         "mean_delta": round(float(np.mean(deltas)), 4),
         "verdict": verdict}, indent=1), encoding="utf-8")
    print(f"\n-> {OUT.name}, {LOFO.name}")


if __name__ == "__main__":
    main()