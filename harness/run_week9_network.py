"""
run_week9_network.py -- Week 9: evasion gap and hardening on the production M5b
==============================================================================
Role D: Adversarial Eval & Delivery (Person D - Avinash)

Part 1, evasion gap. The four techniques in graph_techniques.py against the
SHIPPED checkpoint (gnn_autoencoder_v1_logscale_v2.pt, 19 features).
`run_graph_harness.py` trains a fresh 8-feature model instead, so its table
describes a different model. Each setting is repeated with four samples of
benign flows.

Part 2, hardening as a measured test. The settings that evade in part 1 are used
to fine-tune a COPY of the checkpoint. Three arms:
    pre       the shipped checkpoint, untouched
    control   fine-tuned on benign graphs only (same epochs, order, learning rate)
    hardened  the same, plus a hinge that pushes the evading host's error above
              a margin
`control` is what separates "hardening helped" from "more training helped".
Evaded samples are never added as benign data: an autoencoder would learn to
reconstruct them, which is poisoning, not hardening.
Fine-tuning uses other flow samples and other time windows than the test.
No checkpoint is written. The production file is only read.

Rules
-----
* Threshold = 99th percentile of benign host-windows in the calibration slice,
  recomputed for each arm. No attack data is used to set it.
* A technique counts as detected if ANY of the attacker's machines is above it.
* Hardening settings below were fixed before the first run and not tuned.

    python harness/run_week9_network.py --cache <folder outside the repo>
"""

from __future__ import annotations

import argparse
import copy
import json
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
for p in (REPO_ROOT / "legacy", REPO_ROOT / "detection", REPO_ROOT):
    sys.path.insert(0, str(p))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from graph_builder import build_graph, normalize_columns, read_flows  # noqa: E402
from gnn_model import set_seed  # noqa: E402
from harness.graph_techniques import ALL_TECHNIQUES  # noqa: E402

FLOWS = REPO_ROOT / "data" / "GeneratedLabelledFlows" / "TrafficLabelling"
MONDAY = "Monday-WorkingHours.pcap_ISCX.csv"
REAL_ATTACKS = {
    "PortScan": "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
    "DDoS": "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
}
REAL_ATTACKER = "172.16.0.1"
COLUMNS = ["src_ip", "dst_ip", "src_port", "dst_port", "protocol",
           "flow_duration", "fwd_bytes", "bwd_bytes", "timestamp", "label"]
RESULTS = REPO_ROOT / "harness" / "results"

WINDOW = 60
CALIBRATION_ROWS = 150_000   # same slice as run_graph_harness.py
HOLDOUT_ROWS = 100_000
TARGETS = 200
TEST_SAMPLES = (0, 1, 2, 3)
HARDEN_SAMPLES = (100, 101)
TRAIN_SEEDS = (0, 1, 2, 3)
EPOCHS, LR, MARGIN_X, HINGE_WEIGHT = 10, 1e-3, 2.0, 1.0


def load(file: str, limit: int | None = None) -> pd.DataFrame:
    df = normalize_columns(read_flows(FLOWS / file, limit=limit))[COLUMNS].copy()
    df["label"] = df["label"].astype(str).str.strip()
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce", format="mixed")
    df = df.dropna(subset=["timestamp", "src_ip", "dst_ip"])
    df["win"] = ((df["timestamp"] - df["timestamp"].min()).dt.total_seconds() // WINDOW).astype(int)
    return df


def _one(window_df: pd.DataFrame):
    torch.set_num_threads(1)
    g = build_graph(window_df, k=30, feature_set="v2")
    return None if g is None else (g.x, g.edge_index, g.hosts)


def prepare(cache: Path, workers: int) -> dict:
    """Build every graph once. Only windows an attack touches are rebuilt."""
    path = cache / "week9_graphs.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())

    monday = load(MONDAY, CALIBRATION_ROWS + HOLDOUT_ROWS)
    monday = monday[monday["label"].str.upper() == "BENIGN"]
    split = int(monday["win"].iloc[min(CALIBRATION_ROWS, len(monday) - 1)])
    slices = {"calibration": monday[monday["win"] < split],
              "holdout": monday[monday["win"] > split]}
    t0 = monday["timestamp"].min()

    jobs, frames = [], []

    def add(key, frame):
        jobs.append(key)
        frames.append(frame)

    for name, part in slices.items():
        for w, f in part.groupby("win"):
            add(("benign", name, int(w)), f)

    def add_attacks(name: str, samples):
        part = slices[name]
        windows = dict(tuple(part.groupby("win")))
        first = int(part["win"].min())
        for sample in samples:
            for technique in ALL_TECHNIQUES:
                tech, variants = technique(
                    part, n_targets=TARGETS, seed=sample, window_seconds=WINDOW,
                    base_time=t0 + pd.Timedelta(seconds=first * WINDOW))
                for param, flows in variants:
                    flows = flows.assign(win=(
                        (flows["timestamp"] - t0).dt.total_seconds() // WINDOW).astype(int))
                    for w, f in flows.groupby("win"):
                        both = pd.concat([windows[w], f]) if w in windows else f
                        add(("attack", name, sample, tech, param, int(w),
                             tuple(sorted(set(f["src_ip"])))), both)

    add_attacks("calibration", TEST_SAMPLES + HARDEN_SAMPLES)
    add_attacks("holdout", TEST_SAMPLES)

    for fam, file in REAL_ATTACKS.items():
        day = load(file)
        for w, f in day.groupby("win"):
            bad = tuple(sorted(set(f.loc[f["label"].str.upper() != "BENIGN", "src_ip"])))
            add(("real", fam, int(w), bad), f)

    print(f"building {len(frames)} window graphs on {workers} processes ...", flush=True)
    with ProcessPoolExecutor(workers) as pool:
        graphs = list(pool.map(_one, frames, chunksize=4))
    out = {k: g for k, g in zip(jobs, graphs) if g is not None}
    cache.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(out))
    return out


def scores(model, scaler, g) -> np.ndarray:
    return model.node_scores(scaler.transform(g[0]), g[1]).numpy()


def evaluate(model, scaler, data: dict, slice_name: str) -> dict:
    """Threshold, false-alarm rate and every attack setting for one model."""
    benign = {k[2]: scores(model, scaler, g) for k, g in data.items()
              if k[:2] == ("benign", slice_name)}
    cal = benign if slice_name == "calibration" else {
        k[2]: scores(model, scaler, g) for k, g in data.items()
        if k[:2] == ("benign", "calibration")}
    threshold = float(np.percentile(np.concatenate(list(cal.values())), 99))

    runs: dict = {}
    for k, g in data.items():
        if k[0] == "attack" and k[1] == slice_name and k[2] in TEST_SAMPLES:
            _, _, sample, tech, param, w, attackers = k
            runs.setdefault((tech, param, sample), []).append(
                (w, scores(model, scaler, g), np.isin(g[2], attackers)))
    rows = []
    for (tech, param, sample), parts in runs.items():
        best = max(float(s[m].max()) for _, s, m in parts)
        touched = {w for w, _, _ in parts}
        rest = [s for w, s in benign.items() if w not in touched]
        pool = np.concatenate(rest + [s for _, s, _ in parts])
        rows.append({"technique": tech, "param": param, "sample": sample,
                     "score": best, "detected": best > threshold,
                     "rank": int((pool > best).sum()) + 1, "of": len(pool)})
    fpr = float((np.concatenate(list(benign.values())) > threshold).mean())
    return {"threshold": threshold, "benign_flag_rate": fpr, "rows": rows}


def real_attacks(model, scaler, data: dict) -> dict:
    """The undisguised CICIDS2017 attacks: did hardening cost anything?"""
    from sklearn.metrics import roc_auc_score
    out = {}
    for fam in REAL_ATTACKS:
        s, y = [], []
        for k, g in data.items():
            if k[:2] == ("real", fam):
                s.append(scores(model, scaler, g))
                y.append(np.isin(g[2], [h for h in k[3] if h == REAL_ATTACKER]))
        s, y = np.concatenate(s), np.concatenate(y)
        out[fam] = {"auc": float(roc_auc_score(y, s)),
                    "best_rank": int((s > s[y].max()).sum()) + 1, "of": len(s)}
    return out


def fine_tune(model, scaler, benign, evaded, margin: float, seed: int):
    set_seed(seed)
    model = copy.deepcopy(model)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    rng = np.random.default_rng(seed)
    evaded = [(scaler.transform(g[0]), g[1], torch.tensor(np.isin(g[2], a)))
              for g, a in evaded]
    benign = [(scaler.transform(g[0]), g[1]) for g in benign]
    model.train()
    for _ in range(EPOCHS):
        for i in rng.permutation(len(benign)):
            x, ei = benign[i]
            loss = ((model(x, ei) - x) ** 2).mean()
            if evaded:
                ex, eei, mask = evaded[rng.integers(len(evaded))]
                err = ((model(ex, eei) - ex) ** 2).mean(dim=1)[mask]
                loss = loss + HINGE_WEIGHT * torch.relu(margin - err).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model.eval()


def settings_table(rows: list[dict]) -> list[dict]:
    out = []
    for (tech, param), g in pd.DataFrame(rows).groupby(["technique", "param"], sort=False):
        out.append({"technique": tech, "param": int(param),
                    "detected": int(g["detected"].sum()), "of": len(g),
                    "rank_min": int(g["rank"].min()), "rank_max": int(g["rank"].max()),
                    "hosts": int(g["of"].iloc[0])})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    data = prepare(args.cache, args.workers)

    from alert_pipeline import V2_LOGSCALE_PATH, _load_m5b
    model, scaler = _load_m5b("v2")

    # ---- part 1 -----------------------------------------------------------
    gap = evaluate(model, scaler, data, "calibration")
    table = settings_table(gap["rows"])
    print(f"\nPART 1  {V2_LOGSCALE_PATH.name}  threshold {gap['threshold']:.6f}")
    for r in table:
        print(f"  {r['technique']:17s} {r['param']:5d}  detected {r['detected']}/{r['of']}  "
              f"rank {r['rank_min']}-{r['rank_max']} of {r['hosts']}")

    # ---- part 2 -----------------------------------------------------------
    evading = {(r["technique"], r["param"]) for r in table if r["detected"] < r["of"]}
    benign = [g for k, g in data.items() if k[:2] == ("benign", "calibration")]
    evaded = [(g, k[6]) for k, g in data.items()
              if k[0] == "attack" and k[1] == "calibration"
              and k[2] in HARDEN_SAMPLES and (k[3], k[4]) in evading]
    margin = MARGIN_X * gap["threshold"]
    print(f"\nPART 2  {len(evading)} evading settings -> {len(evaded)} hardening graphs, "
          f"margin {margin:.6f}")

    arms = {"pre": [model]}
    arms["control"] = [fine_tune(model, scaler, benign, [], margin, s) for s in TRAIN_SEEDS]
    arms["hardened"] = [fine_tune(model, scaler, benign, evaded, margin, s) for s in TRAIN_SEEDS]
    hardening = {}
    for arm, models in arms.items():
        evals = [evaluate(m, scaler, data, "holdout") for m in models]
        real = [real_attacks(m, scaler, data) for m in models]
        hardening[arm] = {
            "settings": settings_table([r for e in evals for r in e["rows"]]),
            "detected_share_per_seed": [
                float(np.mean([r["detected"] for r in e["rows"]
                               if (r["technique"], r["param"]) in evading])) for e in evals],
            "benign_flag_rate_per_seed": [e["benign_flag_rate"] for e in evals],
            "real_attacks_per_seed": real,
        }
        h = hardening[arm]
        print(f"  {arm:9s} evading settings caught "
              f"{np.mean(h['detected_share_per_seed']):.1%} ± {np.std(h['detected_share_per_seed']):.1%}  "
              f"benign flagged {np.mean(h['benign_flag_rate_per_seed']):.2%}  "
              + "  ".join(f"{f} AUC {np.mean([r[f]['auc'] for r in real]):.4f} "
                          f"rank {[r[f]['best_rank'] for r in real]}" for f in REAL_ATTACKS))

    out = RESULTS / "week9_network.json"
    out.write_text(json.dumps({
        "checkpoint": V2_LOGSCALE_PATH.name, "device": "cpu", "torch": torch.__version__,
        "targets": TARGETS, "window_seconds": WINDOW, "test_samples": TEST_SAMPLES,
        "evasion_gap": {"threshold": gap["threshold"], "settings": table, "rows": gap["rows"]},
        "hardening": {"epochs": EPOCHS, "lr": LR, "margin": margin,
                      "train_seeds": TRAIN_SEEDS, "arms": hardening,
                      "evading_settings": sorted([t, int(p)] for t, p in evading)},
    }, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote {out.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
