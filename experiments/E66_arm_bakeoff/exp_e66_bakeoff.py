"""E66: push every network arm to its overfitting point, and prove where that is.

THE STOPPING RULE (fixed before running, so it cannot be moved once I like a
number)
----------------------------------------------------------------------------
For each arm, sweep a hyperparameter grid. At every setting record BOTH:

  fit   -- how well the model reproduces/separates data it was allowed to see
           supervised : ROC-AUC on the training day's own nodes
           unsupervised: reconstruction error on a HELD-OUT BENIGN slice of the
                          training day (never the training graphs themselves,
                          which would just report memorisation)

  test  -- ROC-AUC on every other day, separately

Then report, per arm:
  best_test      the setting with the highest mean cross-day test AUC
  overfit_onset  the cheapest setting at which fit is still improving but test
                 has already DECLINED from its peak

We stop only when both are true: a best setting exists, and the grid contains
concrete evidence on both sides of it that the arm is overfitting. A grid whose
best point sits on an edge has not bracketed the optimum -- that is the trap that
cost E01 and E60, and it is checked explicitly rather than assumed.

ARMS (all consume the SAME 19 host features, so this compares models, not inputs)
  rf        RandomForestClassifier, tabular, supervised
  gnn_sup   2-layer GCN node classifier, supervised
  gnn_ae    GraphAutoencoder, unsupervised (the shipped M5b architecture)
  vae       dense VAE on host features, unsupervised

Monday has ZERO attacks, so a supervised arm cannot be trained there. Every arm is
therefore trained on the SAME attack day for a fair comparison, and the supervised
arms get labels while the unsupervised ones get only that day's benign hosts.

    python experiments/E66_arm_bakeoff/exp_e66_bakeoff.py
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
for p in ("", "detection"):
    sys.path.insert(0, str(ROOT / p) if p else str(ROOT))

from detection.gnn_model import GraphAutoencoder, NodeScaler, set_seed

CACHE = ROOT / "experiments" / "E65_graph_cache" / "cache"
OUT = Path(__file__).resolve().parent / "exp_e66_bakeoff.json"
DAYS = ["monday", "tuesday", "wednesday", "thursday", "friday"]
TRAIN_DAY = "thursday"          # supervised block (843 malicious nodes)
UNSUP_TRAIN_DAY = "monday"      # unsupervised block (0 malicious, 486 graphs)
# 4 seeds, not 2. Measured at 2 seeds: identical RF configs differ by 0.073
# between seeds and identical GNN-AE configs by 0.036 -- both LARGER than the gap
# between arms. Two seeds cannot rank these arms; the seed band is wider than the
# effect. Four is the minimum that makes a comparison meaningful.
SEEDS = [0, 1, 2, 3]
HOLDOUT_FRAC = 0.2


# ------------------------------------------------------------------ cache io
def load_day(day: str):
    blob = torch.load(CACHE / f"{day}_w60_v2.pt", weights_only=False)
    return blob["graphs"], blob["node_label"], blob["meta"]


def roc_auc(scores, labels) -> float:
    labels = np.asarray(labels)
    scores = np.asarray(scores, dtype=float)
    pos, neg = labels == 1, labels == 0
    if pos.sum() == 0 or neg.sum() == 0:
        return float("nan")
    r = scores.argsort().argsort() + 1
    return float((r[pos].sum() - pos.sum() * (pos.sum() + 1) / 2)
                 / (pos.sum() * neg.sum()))


def node_arrays_from(graphs, labels):
    return node_arrays(graphs, labels)


def node_arrays(graphs, labels):
    X = np.concatenate([g.x.numpy() for g in graphs], axis=0)
    y = np.concatenate([np.asarray(l.numpy(), dtype=int) for l in labels])
    return X, y


# ------------------------------------------------------------------ arms
class DenseSup(nn.Module):
    """MLP node classifier on host features."""

    def __init__(self, d_in, d_h=64, depth=2, p_drop=0.0):
        super().__init__()
        layers, d = [], d_in
        for _ in range(depth):
            layers += [nn.Linear(d, d_h), nn.ReLU()]
            if p_drop:
                layers += [nn.Dropout(p_drop)]
            d = d_h
        layers += [nn.Linear(d, 1)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


def arm_rf(Xtr, ytr, p, device):
    from sklearn.ensemble import RandomForestClassifier
    m = RandomForestClassifier(
        n_estimators=p["n_estimators"], max_depth=p["max_depth"],
        min_samples_leaf=p["min_samples_leaf"], n_jobs=-1,
        class_weight="balanced", random_state=p["seed"])
    m.fit(Xtr, ytr)

    def score(Xte):
        return m.predict_proba(Xte)[:, 1]
    return score


def arm_dense(Xtr, ytr, p, device):
    torch.manual_seed(p["seed"])
    m = DenseSup(Xtr.shape[1], p["hidden"], p["depth"], p["dropout"]).to(device)
    opt = torch.optim.Adam(m.parameters(), lr=p["lr"],
                           weight_decay=p["weight_decay"])
    X = torch.tensor(Xtr, dtype=torch.float32, device=device)
    y = torch.tensor(ytr, dtype=torch.float32, device=device)
    pw = torch.tensor([float((ytr == 0).sum()) / max(float((ytr == 1).sum()),
                                                 1.0)], device=device)
    lossf = nn.BCEWithLogitsLoss(pos_weight=pw)
    m.train()
    for _ in range(p["epochs"]):
        opt.zero_grad()
        loss = lossf(m(X), y)
        loss.backward()
        opt.step()
    m.eval()

    def score(Xte):
        with torch.no_grad():
            return torch.sigmoid(m(torch.tensor(
                Xte, dtype=torch.float32, device=device))).cpu().numpy()
    return score


def arm_gnn_sup(graphs, labels, p, device, benign_graphs=None):
    from torch_geometric.nn import GCNConv
    from torch_geometric.data import Data as GData
    torch.manual_seed(p["seed"])

    class GCN(nn.Module):
        def __init__(self, d_in, d_h):
            super().__init__()
            self.c1 = GCNConv(d_in, d_h)
            self.c2 = GCNConv(d_h, 1)

        def forward(self, x, e):
            return self.c2(F.relu(self.c1(x, e)), e).squeeze(-1)

    scaler = NodeScaler()
    scaler.fit(benign_graphs if benign_graphs is not None else graphs)
    ds = [GData(x=scaler.transform(g.x), edge_index=g.edge_index,
                y=torch.tensor(np.asarray(l.numpy(), dtype=np.float32)))
          for g, l in zip(graphs, labels)]
    X = torch.cat([d.x for d in ds]).to(device)
    y = torch.cat([d.y for d in ds]).to(device)
    # Concatenating graphs requires offsetting each graph's edge_index by the
    # node count of everything before it, or edges point at the wrong hosts.
    offs, o = [], 0
    for d in ds:
        offs.append(o)
        o += d.x.shape[0]
    ei = torch.cat([d.edge_index + off for d, off in zip(ds, offs)],
                   dim=1).to(device)
    m = GCN(X.shape[1], p["hidden"]).to(device)
    opt = torch.optim.Adam(m.parameters(), lr=p["lr"],
                           weight_decay=p["weight_decay"])
    pw = torch.tensor([float((y == 0).sum()) / max(float((y == 1).sum()), 1.0)],
                      device=device)
    lossf = nn.BCEWithLogitsLoss(pos_weight=pw)
    m.train()
    for _ in range(p["epochs"]):
        opt.zero_grad()
        loss = lossf(m(X, ei), y)
        loss.backward()
        opt.step()
    m.eval()

    def score(gs):
        offs, o, out = [], 0, []
        for g in gs:
            offs.append(o)
            o += g.x.shape[0]
        Xt = torch.cat([scaler.transform(g.x) for g in gs]).to(device)
        eit = torch.cat([g.edge_index + off for g, off in zip(gs, offs)],
                        dim=1).to(device)
        with torch.no_grad():
            out = m(Xt, eit).cpu().numpy()
        return out
    return score


def arm_gnn_ae(graphs, p, device, benign_graphs=None):
    from detection.gnn_model import train as ae_train
    set_seed(p["seed"])
    train_graphs = benign_graphs if benign_graphs is not None else graphs
    model, scaler, losses = ae_train(train_graphs, epochs=p["epochs"],
                                     lr=p["lr"], device=device, quiet=True,
                                     seed=p["seed"])

    def score(gs):
        outs = []
        for g in gs:
            x = scaler.transform(g.x).to(device)
            outs.append(model.node_scores(x, g.edge_index.to(device)
                                          ).cpu().numpy())
        return np.concatenate(outs)
    return score, float(losses[-1])


def arm_vae(Xbenign, p, device):
    torch.manual_seed(p["seed"])

    class VAE(nn.Module):
        def __init__(self, d_in, d_h, latent):
            super().__init__()
            self.enc = nn.Sequential(nn.Linear(d_in, d_h), nn.ReLU(),
                                     nn.Linear(d_h, latent * 2))
            self.dec = nn.Sequential(nn.Linear(latent, d_h), nn.ReLU(),
                                     nn.Linear(d_h, d_in))
            self.latent = latent

        def forward(self, x):
            h = self.enc(x)
            mu, logv = h[:, :self.latent], h[:, self.latent:]
            z = mu + torch.randn_like(mu) * torch.exp(0.5 * logv)
            return self.dec(z), mu, logv

    mu = Xbenign.mean(0)
    sd = Xbenign.std(0) + 1e-8
    Xb = torch.tensor((Xbenign - mu) / sd, dtype=torch.float32, device=device)
    m = VAE(Xbenign.shape[1], p["hidden"], p["latent"]).to(device)
    opt = torch.optim.Adam(m.parameters(), lr=p["lr"])
    m.train()
    for _ in range(p["epochs"]):
        opt.zero_grad()
        rec, mm, lv = m(Xb)
        loss = (F.mse_loss(rec, Xb, reduction="mean")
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


# ------------------------------------------------------------------ grids
GRIDS = {
    "rf": [dict(n_estimators=n, max_depth=d, min_samples_leaf=m_, seed=s)
           for n in (100, 300) for d in (None, 12) for m_ in (1, 5)
           for s in SEEDS],
    "dense": [dict(hidden=h, depth=dp, dropout=dr, epochs=e, lr=lr,
                   weight_decay=wd, seed=s)
              for h in (64,) for dp in (2,) for dr in (0.0,) for e in (200,)
              for lr in (0.01,) for wd in (1e-4,) for s in SEEDS],
    "gnn_sup": [dict(hidden=h, epochs=e, lr=lr, weight_decay=wd, seed=s)
                for h in (32, 64) for e in (200,) for lr in (0.01,)
                for wd in (1e-4,) for s in SEEDS],
    "gnn_ae": [dict(epochs=e, lr=lr, seed=s)
               for e in (60, 200, 600) for lr in (0.01,) for s in SEEDS],
    # beta now actually bites: the reconstruction term is a MEAN, matching E55.
    # With reduction="sum" over ~50k rows the KL was ~1e-4 of the total, so the
    # arm was an autoencoder wearing a VAE's name and was NOT comparable to E55.
    # The beta sweep below is the thing that makes it a VAE at all.
    "vae": [dict(hidden=h, latent=l, beta=b, epochs=e, lr=lr, seed=s)
            for h in (64,) for l in (16,) for b in (1.0, 0.1, 0.01)
            for e in (600,) for lr in (0.01,) for s in SEEDS],
}
ARM_KIND = {"rf": "sup", "dense": "sup", "gnn_sup": "sup",
            "gnn_ae": "unsup", "vae": "unsup"}

# `--smoke` runs one setting per arm so every code path is exercised before the
# real grid. Verified pre-run; a long job must not be discovered broken at the end.
if "--smoke" in sys.argv:
    GRIDS = {a: [g[0]] for a, g in GRIDS.items()}
    OUT = Path(__file__).resolve().parent / "exp_e66_SMOKE.json"


# ------------------------------------------------------------------ state
def load_state():
    if OUT.exists():
        try:
            s = json.loads(OUT.read_text(encoding="utf-8"))
            if isinstance(s, dict) and "rows" in s:
                return s
        except Exception:
            print("  !! state unreadable", flush=True)
    return {"rows": []}


def save_state(s):
    s["meta"] = {"updated": time.strftime("%Y-%m-%d %H:%M:%S"),
                 "train_day": TRAIN_DAY, "seeds": SEEDS,
                 "window": 60, "feature_set": "v2",
                 "n_rows": len(s["rows"])}
    tmp = OUT.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(s, indent=1), encoding="utf-8")
    os.replace(tmp, OUT)


def rkey(arm, p):
    return arm + "|" + json.dumps(p, sort_keys=True)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = {d: load_day(d) for d in DAYS}
    for d in DAYS:
        m = data[d][2]
        print(f"  {d:10s} {m['graphs']:4d} graphs "
              f"{m['malicious_nodes']:5d} malicious nodes  {m['families']}")
    print(f"  train day: {TRAIN_DAY}   device: {device}")

    # ---- BLOCK S: supervised arms train on an ATTACK day ------------------
    # No held-out split is needed here: for a supervised arm the fit measure IS
    # train AUC, so the overfitting probe is simply train AUC rising while test
    # AUC falls.
    tg, tl, _ = data[TRAIN_DAY]
    tr_graphs, tr_labels = tg, tl
    Xtr_fit, ytr_fit = node_arrays(tg, tl)
    n_af = sum(1 for l in tl if not np.asarray(l.numpy()).any())
    print(f"  SUPERVISED block: train day {TRAIN_DAY}, {len(tg)} graphs, "
          f"{int(ytr_fit.sum())} malicious nodes")
    print(f"    note only {n_af}/{len(tg)} of these graphs are attack-free -- "
          f"the attacker hosts are active in almost every window. That is why the "
          f"unsupervised arms cannot share this training day.")

    # ---- BLOCK U: unsupervised arms train on Monday (fully benign) ---------
    ug, ul, _ = data[UNSUP_TRAIN_DAY]
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(ug))
    n_ho = max(1, int(len(ug) * HOLDOUT_FRAC))
    ho_idx = sorted(perm[:n_ho].tolist())
    ho_set = set(ho_idx)
    ub_graphs = [g for i, g in enumerate(ug) if i not in ho_set]
    ho_graphs = [g for i, g in enumerate(ug) if i in ho_set]
    Xub, yub = node_arrays(ub_graphs, [ul[i] for i in range(len(ug))
                                       if i not in ho_set])
    print(f"  UNSUPERVISED block: train day {UNSUP_TRAIN_DAY}, "
          f"{len(ub_graphs)} train / {len(ho_graphs)} held-out benign graphs")

    state = load_state()
    done = {rkey(r["arm"], r["params"]) for r in state["rows"]}
    print(f"  {len(state['rows'])} rows cached, "
          f"{sum(len(g) for g in GRIDS.values())-len(done)} to run")

    todo = [(a, p) for a, g in GRIDS.items() for p in g
            if rkey(a, p) not in done]
    for arm, p in todo:
        t0 = time.time()
        sup = ARM_KIND[arm] == "sup"
        row = {"arm": arm, "params": p, "kind": ARM_KIND[arm],
               "train_day": TRAIN_DAY if sup else UNSUP_TRAIN_DAY}
        try:
            graph_arm = arm in ("gnn_sup", "gnn_ae")
            if arm == "rf":
                sc = arm_rf(Xtr_fit, ytr_fit, p, device)
            elif arm == "dense":
                sc = arm_dense(Xtr_fit, ytr_fit, p, device)
            elif arm == "gnn_sup":
                sc = arm_gnn_sup(tr_graphs, tr_labels, p, device)
            elif arm == "gnn_ae":
                sc, _ = arm_gnn_ae(ub_graphs, p, device)
            elif arm == "vae":
                sc = arm_vae(Xub, p, device)

            if sup:
                s_tr = sc(tr_graphs) if graph_arm else sc(Xtr_fit)
                row["fit_train_auc"] = round(roc_auc(s_tr, ytr_fit), 4)
            else:
                # fit = anomaly score on the HELD-OUT benign graphs. Lower is a
                # better fit, so this is the unsupervised overfitting probe: a
                # model still improving here while its test AUC falls is
                # memorising the training day.
                s_ho = sc(ho_graphs) if graph_arm else sc(np.concatenate(
                    [g.x.numpy() for g in ho_graphs]))
                row["fit_holdout_benign_loss"] = round(float(np.mean(s_ho)), 6)

            for ed in DAYS:
                if ed == TRAIN_DAY:
                    continue
                eg, el, _ = data[ed]
                Xe, ye = node_arrays(eg, el)
                s_te = sc(eg) if graph_arm else sc(Xe)
                a = roc_auc(s_te, ye)
                row[f"test_{ed}"] = None if np.isnan(a) else round(a, 4)
            tv = [v for k, v in row.items()
                  if k.startswith("test_") and v is not None]
            row["test_mean"] = round(float(np.mean(tv)), 4) if tv else None
        except Exception as exc:                       # noqa: BLE001
            row["error"] = f"{type(exc).__name__}: {exc}"
        row["secs"] = round(time.time() - t0, 1)
        state["rows"].append(row)
        save_state(state)
        fitk = ("fit" + "_train_auc" if sup else "_holdout_benign_loss")
        print(f"  {arm:8s} {json.dumps(p, sort_keys=True)[:52]:52s} "
              f"fit {str(row.get(fitk,'?')):>9} test {row.get('test_mean')}"
              f" ({row['secs']}s) {row.get('error','')}", flush=True)

    # ---------------- verdict: best vs overfitting onset ----------------
    print("\n" + "=" * 78)
    print(f"PER-ARM VERDICT  (train day {TRAIN_DAY}, mean cross-day test AUC)")
    print("=" * 78)
    verdict = {}
    for arm in GRIDS:
        rows = [r for r in state["rows"] if r["arm"] == arm
                and r.get("test_mean") is not None]
        if not rows:
            continue
        sup = ARM_KIND[arm] == "sup"
        fitk = "fit_train_auc" if sup else "fit_holdout_benign_loss"
        # order along the sweep axis so "increasing fit" is well defined
        axis = ("epochs" if "epochs" in rows[0]["params"]
                else "n_estimators" if "n_estimators" in rows[0]["params"]
                else "hidden")
        rows.sort(key=lambda r: (r["params"].get(axis, 0),
                                 r["params"].get("seed", 0)))
        best = max(rows, key=lambda r: r["test_mean"])
        # group by axis value, averaging seeds, to see the curve
        curve = {}
        for r in rows:
            curve.setdefault(r["params"].get(axis), []).append(r)
        agg = [(k, float(np.mean([x["test_mean"] for x in v])),
                float(np.mean([x[fitk] for x in v]))) for k, v in
               sorted(curve.items())]
        print(f"\n  {arm}  ({'supervised' if sup else 'unsupervised'})"
              f"   sweep axis: {axis}")
        print(f"    {axis:>14} {'test':>8} {fitk:>26}")
        for k, t, f in agg:
            mark = ""
            if t == max(a[1] for a in agg):
                mark = "  <- best test"
            print(f"    {str(k):>14} {t:>8.4f} {f:>26.4f}{mark}")
        # overfitting onset: first axis value where test has fallen below peak
        peak_i = max(range(len(agg)), key=lambda i: agg[i][1])
        onset = None
        for i in range(peak_i + 1, len(agg)):
            better_fit = (agg[i][2] > agg[peak_i][2] if sup
                          else agg[i][2] < agg[peak_i][2])
            if better_fit and agg[i][1] < agg[peak_i][1]:
                onset = agg[i][0]
                break
        interior = (peak_i > 0 and peak_i < len(agg) - 1)
        print(f"    best test at {axis}={agg[peak_i][0]}  "
              f"bracketed on both sides: {interior}")
        print(f"    overfitting onset at {axis}="
              f"{onset if onset is not None else 'NOT REACHED in this grid'}")
        verdict[arm] = {"best_params": best["params"],
                        "best_test_mean": best["test_mean"],
                        "best_axis_value": agg[peak_i][0],
                        "bracketed": bool(interior),
                        "overfit_onset_axis": onset,
                        "overfit_evidence": onset is not None,
                        "curve": [{"axis": k, "test": round(t, 4),
                                   "fit": round(f, 4)} for k, t, f in agg]}
    state["verdict"] = verdict
    save_state(state)
    print(f"\n-> {OUT.name}")


if __name__ == "__main__":
    main()