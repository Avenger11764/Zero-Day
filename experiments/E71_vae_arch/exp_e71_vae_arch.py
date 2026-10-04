"""E71: sweep the VAE's ARCHITECTURE, not just its beta.

E66 swept one axis -- beta -- and that produced the only clean interior optimum in
the whole study (E69/E70 then showed beta=0.1 over two strong arms beats the
shipped rule). But `hidden=64` and `latent=16` were never tuned: they were the
first values written down. The VAE is the best single arm, so its architecture is
the most promising untested lever left, and it trains in ~1.6s, which makes a wide
sweep affordable for the first time.

VALIDATION, and this is the part that matters
--------------------------------------------
With ~40 configurations there is no room to pick the winner in-sample and call it
an improvement -- that is precisely the error behind E60, E62 and E70. So the
architecture is selected under LEAVE-ONE-DAY-OUT:

    for each held-out day D:
        choose the architecture that wins on the OTHER three days
        score it on D, against the incumbent architecture (hidden 64, latent 16,
        beta 0.1) on the same day

Days, not seeds, are the split unit: seeds are noise, days are different attack
populations, and CIC-IDS2017 confounds family with day (E67), so holding out a
day is the only split that tests transfer.

Everything is within-window ranked and per family, matching E68-E70, so the
numbers are comparable to the fusion results. The fusion is NOT re-run here --
if the best arm moves, E72 re-fuses.

    python experiments/E71_vae_arch/exp_e71_vae_arch.py
"""

from __future__ import annotations

import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "E66_arm_bakeoff"))
sys.path.insert(0, str(ROOT / "experiments" / "E69_three_arm_fusion"))
from exp_e66_bakeoff import node_arrays, roc_auc      # noqa: E402
from exp_e69_three_arm import (famof, zrank)           # noqa: E402

CACHE = ROOT / "experiments" / "E65_graph_cache" / "cache"
OUT = Path(__file__).resolve().parent / "exp_e71_vae_arch.json"
LOFO = Path(__file__).resolve().parent / "exp_e71b_lodo.json"
DAYS = ["tuesday", "wednesday", "thursday", "friday"]
TRAIN_DAY = "monday"
SEEDS = (0, 1, 2)
BETA = 0.1                       # E66/E69/E70 winner
EPOCHS = 600
INCUMBENT = dict(hidden=64, latent=16)


def grids():
    out = []
    for hidden in (16, 64, 256):
        for latent in (4, 8, 16, 32):
            out.append(dict(hidden=hidden, latent=latent))
    # one capacity outlier and one very small, to bracket the space
    out.append(dict(hidden=512, latent=8))
    out.append(dict(hidden=32, latent=2))
    return out


def train_vae(Xb, p, seed, device):
    """Same estimator as E66/E69 (mean reduction, so beta actually bites)."""
    import torch.nn as nn
    import torch.nn.functional as F

    torch.manual_seed(seed)
    np.random.seed(seed)

    class VAE(nn.Module):
        def __init__(self, d_in, d_h, lat):
            super().__init__()
            self.enc = nn.Sequential(nn.Linear(d_in, d_h), nn.ReLU(),
                                     nn.Linear(d_h, lat * 2))
            self.dec = nn.Sequential(nn.Linear(lat, d_h), nn.ReLU(),
                                     nn.Linear(d_h, d_in))
            self.lat = lat

        def forward(self, x):
            h = self.enc(x)
            mu, logv = h[:, :self.lat], h[:, self.lat:]
            z = mu + torch.randn_like(mu) * torch.exp(0.5 * logv)
            return self.dec(z), mu, logv

    mu, sd = Xb.mean(0), Xb.std(0) + 1e-8
    X = torch.tensor((Xb - mu) / sd, dtype=torch.float32, device=device)
    m = VAE(Xb.shape[1], p["hidden"], p["latent"]).to(device)
    opt = torch.optim.Adam(m.parameters(), lr=0.01)
    m.train()
    for _ in range(p["epochs"]):
        opt.zero_grad()
        rec, mm, lv = m(X)
        loss = (F.mse_loss(rec, X, reduction="mean")
                + p["beta"] * (-0.5 * torch.mean(1 + lv - mm ** 2 - lv.exp())))
        loss.backward()
        opt.step()
    m.eval()

    def score(Xte):
        Xt = torch.tensor((Xte - mu) / sd, dtype=torch.float32, device=device)
        with torch.no_grad():
            rec, _, _ = m(Xt)
            return ((rec - Xt) ** 2).sum(1).cpu().numpy()
    return score


def load_day(day):
    b = torch.load(CACHE / f"{day}_w60_v2.pt", weights_only=False)
    return b["graphs"], b["node_label"]


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    g, l = load_day(TRAIN_DAY)
    # Monday is fully benign, but filter rather than assume
    ub = [gg for gg, ll in zip(g, l) if not np.asarray(ll.numpy()).any()]
    ul = [ll for gg, ll in zip(g, l) if not np.asarray(ll.numpy()).any()]
    Xb, yb = node_arrays(ub, ul)
    Xb = Xb[yb == 0]
    print(f"train {TRAIN_DAY}: {Xb.shape[0]} benign nodes, "
          f"{Xb.shape[1]} features, device={device}")

    days = {d: load_day(d) for d in DAYS}
    fams = {d: famof(d) for d in DAYS}
    grid = grids()
    print(f"sweeping {len(grid)} architectures x {len(SEEDS)} seeds")

    # acc[(cfg, day, family)] -> list of AUCs
    acc = defaultdict(list)
    t0 = time.time()
    for p in grid:
        cfg = f"h{p['hidden']}_l{p['latent']}"
        for seed in SEEDS:
            pp = dict(p, beta=BETA, epochs=EPOCHS, seed=seed)
            sc = train_vae(Xb, pp, seed, device)
            for d in DAYS:
                dg, dl = days[d]
                Xe, ye = node_arrays(dg, dl)
                flat = np.concatenate([zrank(x) for x in
                                       _split_by_graph(sc(Xe), dg)])
                fg = fams[d]
                for f in sorted({x for g2 in fg for h in g2 for x in h}):
                    v = _fam_auc(flat, fg, f)
                    if v is not None and not np.isnan(v):
                        acc[(cfg, d, f)].append(v)
        print(f"  {cfg} done ({time.time()-t0:.0f}s)", flush=True)

    res = {}
    for (cfg, d, f), v in acc.items():
        res.setdefault(cfg, {}).setdefault(d, {})[f] = {
            "mean": round(float(np.mean(v)), 4),
            "sd": round(float(np.std(v, ddof=1)), 4) if len(v) > 1 else 0.0}
    OUT.write_text(json.dumps({"per_day_family": res}, indent=1),
                   encoding="utf-8")

    cfgs = sorted(res)
    allfams = sorted({f for c in res.values() for d in c.values() for f in d})
    day_mean = {c: {d: float(np.mean([v["mean"] for v in dd.values()]))
                    for d, dd in res[c].items()} for c in cfgs}

    print("\nIN-SAMPLE, mean over families per day")
    hdr = "".join(f"{d[:4]:>8s}" for d in DAYS)
    print(f"{'arch':<12s}{hdr}{'ALL':>9s}")
    for c in sorted(cfgs, key=lambda x: -np.mean(list(day_mean[x].values()))):
        vals = [day_mean[c][d] for d in DAYS]
        print(f"{c:<12s}" + "".join(f"{v:>8.4f}" for v in vals)
              + f"{np.mean(vals):>9.4f}")

    # ---- leave-one-DAY-out -------------------------------------------
    inc = f"h{INCUMBENT['hidden']}_l{INCUMBENT['latent']}"
    print(f"\nLEAVE-ONE-DAY-OUT  (incumbent = {inc})")
    picks, wins, losses, deltas = [], 0, 0, []
    for held in DAYS:
        others = [d for d in DAYS if d != held]
        pick = max(cfgs, key=lambda c: np.mean([day_mean[c][d] for d in others]))
        a = np.mean([v["mean"] for v in res[pick][held].values()])
        b = np.mean([v["mean"] for v in res[inc][held].values()])
        d_ = a - b
        picks.append(pick)
        wins += d_ > 0
        losses += d_ < 0
        deltas.append(d_)
        print(f"  held {held:<10s} pick {pick:<12s} {a:.4f}  "
              f"incumbent {b:.4f}  delta {d_:+.4f} {'WIN' if d_ > 0 else 'loss'}")
    uniq = sorted(set(picks))
    print(f"\n  distinct architectures picked: {uniq}")
    print(f"  held-out wins {wins}, losses {losses}, "
          f"mean delta {np.mean(deltas):+.4f}")
    verdict = ("architecture choice generalises" if len(uniq) == 1 and wins > losses
               else "NOT established -- selection unstable" if len(uniq) > 1
               else "stable but does not beat the incumbent")
    print(f"  in-sample best: "
          f"{max(cfgs, key=lambda c: np.mean(list(day_mean[c].values())))}")
    print(f"  VERDICT: {verdict}")
    LOFO.write_text(json.dumps(
        {"picks": picks, "distinct": uniq,
         # int() casts: these come from numpy comparisons and int64 is not JSON
         # serialisable, which crashed the write at the very end of the run
         "wins": int(wins), "losses": int(losses),
         "mean_delta": round(float(np.mean(deltas)), 4),
         "incumbent": inc, "beta": BETA, "epochs": EPOCHS,
         "verdict": verdict}, indent=1), encoding="utf-8")
    print(f"\n-> {OUT.name}, {LOFO.name}")


def _split_by_graph(flat, graphs):
    out, i = [], 0
    for gg in graphs:
        n = len(gg.hosts)
        out.append(flat[i:i + n])
        i += n
    return out


def _fam_auc(flat, fg, family):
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


if __name__ == "__main__":
    main()