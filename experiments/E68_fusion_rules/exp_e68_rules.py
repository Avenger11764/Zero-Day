"""E68: can ANY fusion rule beat the better single arm?

E67's negative result was narrow and worth testing properly. It showed that ONE
rule -- OPT2 rank-max over within-window ranks -- loses to the better arm on all
four days. That is evidence about a rule, not about fusion. Before writing fusion
off, sweep the rule space on the scores E67 already computed.

This costs no training: E67 stored per-node scores for gnn_ae and vae on every
day, for 3 seeds. Everything here is arithmetic on those numbers.

TWO PROTOCOLS, because the difference is the whole story
-------------------------------------------------------
  raw   : pool raw scores across the whole day          (what E67 reported)
  wwrank: rank nodes WITHIN each window, then pool      (E43's shipped protocol)

E43's protocol is not cosmetic. Ranking within a window makes the score scale-free
per window, which removes day-level and window-level offsets that a pooled raw
score can pick up instead of signal. If fusion helps at all, it should help under
wwrank, and E67's raw-pooling result may simply have measured the wrong thing.

RULES SWEPT
-----------
  single_a / single_b : the two arms alone, as references
  mean                : average of within-window ranks
  max                 : E43's OPT2 rank-max
  or                  : flag if EITHER arm ranks in its top q%  (a union rule --
                        closer to how an analyst would actually triage two alarms)
  topk                : the k-th highest within-window rank across the arms
  and                 : flag only if BOTH arms agree (an intersection rule)

EVALUATED PER FAMILY, because that is the granularity the archive quotes and
because pooling hid structure badly in E66 (pairs ranged 0.60 to 0.99).

    python experiments/E68_fusion_rules/exp_e68_rules.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "E66_arm_bakeoff"))
from exp_e66_bakeoff import roc_auc                      # noqa: E402

CACHE = ROOT / "experiments" / "E65_graph_cache" / "cache"
RAW = ROOT / "experiments" / "E67_all_arms_crossday" / "exp_e67_crossday.json"
OUT = Path(__file__).resolve().parent / "exp_e68_rules.json"
DAYS = ["tuesday", "wednesday", "thursday", "friday"]
QS = [0.01, 0.05, 0.10, 0.20]


def zrank(a):
    if len(a) == 0 or np.allclose(a, a[0]):
        return np.full(len(a), 0.5)
    return a.argsort().argsort().astype(float) / max(len(a) - 1, 1)


def rules(sa, sb, labels_by_graph):
    """sa/sb: list (per graph) of float arrays. Returns {rule_name: flat scores}."""
    out = {}
    g = lambda d: np.concatenate([np.asarray(v, float).ravel() for v in d])
    out["single_gnn_ae"] = g(sa)
    out["single_vae"] = g(sb)
    out["mean"] = np.concatenate(
        [(zrank(a) + zrank(b)) / 2 for a, b in zip(sa, sb)])
    out["max"] = np.concatenate([np.maximum(zrank(a), zrank(b))
                                 for a, b in zip(sa, sb)])
    out["min"] = np.concatenate([np.minimum(zrank(a), zrank(b))
                                 for a, b in zip(sa, sb)])
    # union / intersection on within-window rank thresholds
    for q in QS:
        out[f"or_q{q}"] = np.concatenate(
            [np.maximum(zrank(a) >= 1 - q, zrank(b) >= 1 - q).astype(float)
             for a, b in zip(sa, sb)])
        out[f"and_q{q}"] = np.concatenate(
            [((zrank(a) >= 1 - q) & (zrank(b) >= 1 - q)).astype(float)
             for a, b in zip(sa, sb)])
    return out


def wwrank(sa, sb):
    """Within-window rank, then pool -- E43's protocol."""
    g = lambda d: np.concatenate([zrank(np.asarray(v, float)) for v in d])
    return g(sa), g(sb)


def per_family_auc(flat_scores, fam_per_graph, family=None):
    sc, lb = [], []
    i = 0
    for hf in fam_per_graph:
        n = len(hf)
        s = flat_scores[i:i + n]
        i += n
        pos = np.array([not any(x) for x in hf]) if family is None else \
            np.array([family in x for x in hf])
        if family is None:
            sc += list(s); lb += [0] * int(pos.sum())
        else:
            neg = np.array([not any(x) for x in hf])
            sc += list(s[pos]) + list(s[neg])
            lb += [1] * int(pos.sum()) + [0] * int(neg.sum())
    if family is not None and 1 not in lb:
        return None
    if family is None and 1 not in lb:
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

    def famof(day):
        b = torch.load(CACHE / f"{day}_w60_v2.pt", weights_only=False)
        return [[list(hf) for hf in g] for g in b["node_fam"]]

    res = {}
    for proto in ("raw", "wwrank"):
        acc = {}
        for seed in (0, 1, 2):
            A = next((c for c in cells if c["arm"] == "gnn_ae"
                      and c["seed"] == seed), None)
            B = next((c for c in cells if c["arm"] == "vae"
                      and c["seed"] == seed), None)
            if not (A and B):
                continue
            for day in DAYS:
                sa = [np.asarray(v, float) for v in A["scores"][day]]
                sb = [np.asarray(v, float) for v in B["scores"][day]]
                if proto == "wwrank":
                    sa = [zrank(x) for x in sa]
                    sb = [zrank(x) for x in sb]
                rf = rules(sa, sb, None)
                fg = famof(day)
                fams = sorted({f for g in fg for h in g for f in h})
                for name, sc in rf.items():
                    key = (name, day)
                    for f in fams:
                        a = per_family_auc(sc, fg, f)
                        if a is not None and not np.isnan(a):
                            acc.setdefault((name, f), []).append(a)
        res[proto] = {f"{n}|{f}": {"mean": round(float(np.mean(v)), 4),
                                   "sd": round(float(np.std(v, ddof=1)), 4)
                                   if len(v) > 1 else 0.0, "n": len(v)}
                      for (n, f), v in acc.items()}

    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")

    for proto in ("raw", "wwrank"):
        print("\n" + "=" * 74)
        print(f"PROTOCOL: {proto}   (mean per-family AUC over 3 seeds)")
        print("=" * 74)
        rows = res[proto]
        fams = sorted({k.split("|", 1)[1] for k in rows})
        names = ["single_gnn_ae", "single_vae", "mean", "max", "min"] + \
                [f"{p}_q{q}" for p in ("or", "and") for q in QS]
        hdr = "  ".join(f"{n[:11]:>11s}" for n in names)
        print(f"{'family':<12s} {hdr}")
        table = {}
        for f in fams:
            vals = []
            for n in names:
                k = f"{n}|{f}"
                vals.append(rows[k]["mean"] if k in rows else None)
            table[f] = vals
            cells_ = "  ".join(f"{v:>11.4f}" if v is not None else f"{'-':>11s}"
                               for v in vals)
            print(f"{f:<12s} {cells_}")
        means = []
        for i, n in enumerate(names):
            v = [table[f][i] for f in fams if table[f][i] is not None]
            if v:
                means.append((n, float(np.mean(v))))
        print(f"\n  {'rule':<14s} mean over families   families won")
        best_single = max(means[0][1], means[1][1])
        for n, m in sorted(means, key=lambda x: -x[1]):
            won = sum(1 for f in fams
                      if table[f][names.index(n)] is not None
                      and table[f][names.index(n)] == max(
                          x for x in table[f] if x is not None))
            flag = ""
            if m > best_single + 0.001:
                flag = "  <-- BEATS best single arm"
            print(f"  {n:<14s} {m:.4f}              {won}/{len(fams)}{flag}")
    print(f"\n-> {OUT.name}")


if __name__ == "__main__":
    main()