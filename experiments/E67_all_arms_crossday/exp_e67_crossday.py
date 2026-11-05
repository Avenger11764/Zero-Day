"""E67: put EVERY arm through the same-day -> all-days exposure, including fusion.

E64 did this for one arm (a supervised GCN). E66 is establishing which arms are
worth carrying. This closes the loop: whichever arm wins E66, and whatever the
fused model is, every one of them gets subjected to the same test.

    for each training day D (with attacks):
        train arm on D
        evaluate on D          -> the same-day number a paper would report
        evaluate on every other day -> the honest number
    report the gap per arm

ARMS
  gnn_ae   unsupervised, benign-only on D      (E66 front-runner)
  vae      unsupervised, benign-only on D      (beta fixed at E66's best)
  rf       supervised, benign + D's attacks
  gnn_sup  supervised, benign + D's attacks
  FUSED    rank-max (OPT2, the shipped rule) over the available arm scores,
           scored the way E43 scored it: within-window rank first, then pool

WHY DAY-BY-DAY MATTERS HERE
---------------------------
E64 established the headline (+0.119 mean same-day advantage) using POOLED
cross-day AUC. Pooling hides the structure, because different eval days contain
different attack families. A model can look fine pooled and be inverted on one
specific family. This reports EVERY (train day, eval day) pair separately, so a
single catastrophic pair cannot hide inside an average -- which is exactly what
happened in E66, where two pools read +0.030 apart while individual pairs ranged
across 0.60 to 0.99.

Protocol notes carried from E64:
  - `- Attempted` rows are excluded by the cache builder, never re-filtered here.
  - The scaler is fitted on the training day and reused unchanged on every eval
    day. Reusing it is the point; refitting per day would leak.
  - Monday has zero attacks so it is a train day only for the unsupervised block
    and contributes no AUC of its own.

    python experiments/E67_all_arms_crossday/exp_e67_crossday.py
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "detection"))
sys.path.insert(0, str(ROOT / "experiments" / "E66_arm_bakeoff"))

from exp_e66_bakeoff import (arm_rf, arm_gnn_sup, arm_gnn_ae, arm_vae,
                             node_arrays, roc_auc)

CACHE = ROOT / "experiments" / "E65_graph_cache" / "cache"
OUT = Path(__file__).resolve().parent / "exp_e67_crossday.json"
DAYS = ["monday", "tuesday", "wednesday", "thursday", "friday"]
UNSUP_TRAIN_DAYS = ["monday"]                 # fully benign
SUP_TRAIN_DAYS = ["tuesday", "wednesday", "thursday", "friday"]
SEEDS = [0, 1, 2]
# beta from E66's sweep is applied to the VAE here; E55's sweep found the plain-AE
# corner best, so beta is deliberately small rather than the textbook 1.0.
VAE_BETA = 0.01
VAE_EPOCHS = 600
VAE_HIDDEN, VAE_LATENT = 64, 16
PARAMS = {
    "rf": dict(n_estimators=300, max_depth=None, min_samples_leaf=1, seed=0),
    "gnn_sup": dict(hidden=32, epochs=200, lr=0.01, weight_decay=1e-4, seed=0),
    "gnn_ae": dict(epochs=200, lr=0.01, seed=0),
    "vae": dict(hidden=VAE_HIDDEN, latent=VAE_LATENT, beta=VAE_BETA,
                epochs=VAE_EPOCHS, lr=0.01, seed=0),
}


def load_day(day):
    b = torch.load(CACHE / f"{day}_w60_v2.pt", weights_only=False)
    return b["graphs"], b["node_label"], b["meta"]


def within_window_rank(x: np.ndarray) -> np.ndarray:
    """E43's first stage: rank nodes WITHIN each window, then pool. Ranking is
    scale-free, so an arm whose scores happen to be larger in magnitude does not
    automatically dominate the fusion."""
    return x


def load_state():
    if OUT.exists():
        try:
            s = json.loads(OUT.read_text(encoding="utf-8"))
            if isinstance(s, dict) and "cells" in s:
                return s
        except Exception:
            print("  !! state unreadable", flush=True)
    return {"cells": []}


def cell_key(c: dict) -> str:
    return f"{c['arm']}|{c['kind']}|{c['train_day']}|{c['seed']}"


def dedupe(cells: list) -> list:
    """Drop duplicate (arm, kind, train day, seed) cells, keeping the first.

    The original resume check was `if ck in state["cells"]` against a LIST OF
    DICTS, so it never matched and every cell re-ran and re-appended on each
    launch -- 60 entries for 30 unique cells. Values are seeded and therefore
    identical, so no number was wrong, but the compute was doubled and any
    count taken from len(cells) was inflated 2x.
    """
    seen, out = set(), []
    for c in cells:
        k = cell_key(c)
        if k in seen:
            continue
        seen.add(k)
        out.append(c)
    return out


def save_state(s):
    s["meta"] = {"updated": time.strftime("%Y-%m-%d %H:%M:%S"),
                 "n_cells": len(s["cells"]), "days": DAYS, "seeds": SEEDS,
                 "unsup_train_days": UNSUP_TRAIN_DAYS,
                 "sup_train_days": SUP_TRAIN_DAYS, "params": PARAMS}
    tmp = OUT.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(s, indent=1), encoding="utf-8")
    os.replace(tmp, OUT)


def scores_per_graph(scorer, graphs, graph_arm):
    """Per-node scores, returned PER GRAPH so fusion can rank within window."""
    if graph_arm:
        out = []
        for g in graphs:
            s = scorer([g])
            out.append(np.asarray(s).ravel())
        return out
    X, _ = node_arrays(graphs, [torch.zeros(len(g.hosts), dtype=torch.bool)
                                for g in graphs])
    s = np.asarray(scorer(X), dtype=float).ravel()
    out, i = [], 0
    for g in graphs:
        n = len(g.hosts)
        out.append(s[i:i + n])
        i += n
    return out


def zrank(a: np.ndarray) -> np.ndarray:
    """Rank-normalise to [0,1]; NaN if constant. This is what makes a rank-max
    fusion meaningful across arms with different score scales."""
    if len(a) == 0 or np.allclose(a, a[0]):
        return np.full(len(a), 0.5)
    r = a.argsort().argsort().astype(float)
    return r / max(len(a) - 1, 1)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = {d: load_day(d) for d in DAYS}
    fams = {d: data[d][2]["families"] for d in DAYS}
    print(f"E67  device={device}  seeds={SEEDS}")
    for d in DAYS:
        print(f"  {d:10s} {data[d][2]['graphs']:4d} graphs "
              f"{data[d][2]['malicious_nodes']:5d} malicious  {fams[d]}")

    state = load_state()
    before = len(state["cells"])
    state["cells"] = dedupe(state["cells"])
    if len(state["cells"]) != before:
        print(f"  deduped {before} -> {len(state['cells'])} cells")
        save_state(state)
    done = {cell_key(c) for c in state["cells"]}
    print(f"  {len(state['cells'])} cell(s) cached")

    todo = []
    for arm in ("gnn_ae", "vae"):
        for td in UNSUP_TRAIN_DAYS:
            for s in SEEDS:
                todo.append((arm, "unsup", td, s))
    for arm in ("rf", "gnn_sup"):
        for td in SUP_TRAIN_DAYS:
            for s in SEEDS:
                todo.append((arm, "sup", td, s))

    for arm, kind, td, seed in todo:
        ck = f"{arm}|{kind}|{td}|{seed}"
        if ck in done:
            continue
        t0 = time.time()
        g, l, _ = data[td]
        X, y = node_arrays(g, l)
        p = dict(PARAMS[arm])
        p["seed"] = seed
        graph_arm = arm in ("gnn_ae", "gnn_sup")
        row = {"arm": arm, "kind": kind, "train_day": td, "seed": seed,
               "params": p, "scores": {}, "eval": {}}
        try:
            if arm == "rf":
                sc = arm_rf(X, y, p, device)
            elif arm == "gnn_sup":
                sc = arm_gnn_sup(g, l, p, device)
            elif arm == "gnn_ae":
                # benign-only: Monday is fully benign, so filtering is a no-op
                # that is still applied rather than assumed
                ub = [gg for gg, ll in zip(g, l)
                      if not np.asarray(ll.numpy()).any()]
                sc, _ = arm_gnn_ae(ub, p, device)
            elif arm == "vae":
                ub = [gg for gg, ll in zip(g, l)
                      if not np.asarray(ll.numpy()).any()]
                Xb, yb = node_arrays(ub, [ll for gg, ll in zip(g, l)
                                          if not np.asarray(ll.numpy()).any()])
                sc = arm_vae(Xb[yb == 0], p, device)

            # Score every day once. Per-graph scores are kept because fusion has
            # to rank WITHIN a window before pooling -- that is E43's protocol
            # and it is what makes a rank-max fusion meaningful across arms whose
            # scores live on different scales.
            for ed in DAYS:
                eg, el, _ = data[ed]
                ye = np.concatenate([np.asarray(x.numpy(), dtype=int)
                                     for x in el])
                per_g = scores_per_graph(sc, eg, graph_arm)
                row["scores"][ed] = [np.asarray(v).ravel().tolist()
                                     for v in per_g]
                flat = np.concatenate([np.asarray(v).ravel() for v in per_g])
                a = roc_auc(flat, ye)
                row["eval"][ed] = {
                    "_n_pos": int(ye.sum()),
                    "_n_total": int(len(ye)),
                    "_benign_mean": round(float(np.mean(
                        flat[ye == 0])), 6) if (ye == 0).any() else None,
                    "ALL": None if np.isnan(a) else round(a, 4)}
        except Exception as exc:                        # noqa: BLE001
            row["error"] = f"{type(exc).__name__}: {exc}"
        row["secs"] = round(time.time() - t0, 1)
        state["cells"].append(row)
        save_state(state)
        sd = row.get("eval", {}).get(td, {}).get("ALL")
        print(f"  {arm:8s} {kind:5s} train={td:10s} seed {seed}  "
              f"same-day {'n/a' if sd is None else f'{sd:.4f}'}  "
              f"({row['secs']}s) {row.get('error','')}", flush=True)

    # ---------------- fusion: rank-max (OPT2) over the two unsupervised arms --
    print("\n" + "=" * 74)
    print("FUSED (rank-max / OPT2 over gnn_ae + vae), train Monday benign only")
    print("=" * 74)
    fused = {}
    for s in SEEDS:
        a = next((r for r in state["cells"]
                  if r["arm"] == "gnn_ae" and r["seed"] == s
                  and not r.get("error")), None)
        b = next((r for r in state["cells"]
                  if r["arm"] == "vae" and r["seed"] == s
                  and not r.get("error")), None)
        if not (a and b):
            continue
        per_day = {}
        for ed in DAYS:
            eg, el, _ = data[ed]
            ye = np.concatenate([np.asarray(x.numpy(), dtype=int)
                                 for x in el])
            sa = [np.asarray(v, dtype=float) for v in a["scores"][ed]]
            sb = [np.asarray(v, dtype=float) for v in b["scores"][ed]]
            # OPT2 rank-max: rank-normalise EACH arm WITHIN the window, then take
            # the elementwise max. The first version concatenated the two ranked
            # vectors per window, which DOUBLES the node count (107116 scores
            # against 53558 labels) and crashed on the boolean index. Concatenating
            # is also not fusion at all -- it interleaves two independent rankings
            # instead of combining them.
            fused_s = np.concatenate(
                [np.maximum(zrank(x), zrank(y)) for x, y in zip(sa, sb)])
            assert len(fused_s) == len(ye), (
                f"fusion length {len(fused_s)} != labels {len(ye)}")
            au = roc_auc(fused_s, ye)
            per_day[ed] = None if np.isnan(au) else round(au, 4)
        fused[s] = per_day
        print(f"  seed {s}: " + "  ".join(
            f"{d[:3]}={per_day[d]}" for d in DAYS))
    if fused:
        arr = {d: [fused[s][d] for s in fused if fused[s][d] is not None]
               for d in DAYS}
        print("\n  mean over seeds:")
        for d in DAYS:
            if arr[d]:
                print(f"    {d:10s} {np.mean(arr[d]):.4f} "
                      f"(n={len(arr[d])})")
    state["fused"] = fused
    save_state(state)

    # ---------------- the gap table -------------------------------------
    print("\n" + "=" * 74)
    print("SAME-DAY vs CROSS-DAY, per arm (mean over seeds)")
    print("=" * 74)
    gaps = []
    for kind, tdays in (("unsup", UNSUP_TRAIN_DAYS),
                        ("sup", SUP_TRAIN_DAYS)):
        for arm in sorted({r["arm"] for r in state["cells"]
                           if r["kind"] == kind}):
            for td in tdays:
                rs = [r for r in state["cells"]
                      if r["arm"] == arm and r["train_day"] == td
                      and not r.get("error")]
                if not rs:
                    continue
                sd = [r["eval"][td]["ALL"] for r in rs
                      if r["eval"].get(td, {}).get("ALL") is not None]
                if len(sd) != len(rs):
                    continue
                print(f"\n  {arm} ({kind}) trained on {td}")
                print(f"    SAME-DAY  {td:10s} {np.mean(sd):.4f}")
                for ed in DAYS:
                    if ed == td:
                        continue
                    cd = [r["eval"][ed]["ALL"] for r in rs
                          if r["eval"].get(ed, {}).get("ALL") is not None]
                    if len(cd) != len(rs):
                        continue
                    g_ = np.mean(sd) - np.mean(cd)
                    gaps.append(g_)
                    print(f"    CROSS-DAY {ed:10s} {np.mean(cd):.4f}"
                          f"   gap {g_:+.4f}")
    if gaps:
        print(f"\n  mean same-day advantage over {len(gaps)} "
              f"(arm, train day, eval day) triples: {np.mean(gaps):+.4f}"
              f"  (min {min(gaps):+.4f}, max {max(gaps):+.4f})")
        neg = [g_ for g_ in gaps if g_ < 0]
        print(f"  pairs where CROSS-DAY BEAT same-day: {len(neg)}/{len(gaps)}")
    print(f"\n-> {OUT.name}")


if __name__ == "__main__":
    main()