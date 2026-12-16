"""Experiment: LSTM autoencoder on ADFA-LD syscall sequences (E98, 4-seed).

Motivated by VLRAE4ID (2024): dynamic features (sequence order via an LSTM AE)
may improve detection over static count vectors. This tests whether an LSTM AE
on raw syscall-name sequences beats the feedforward SAE (AUC ~0.71) on ADFA-LD.

Protocol (same split/threshold convention as E96/E23):
  * tokens are syscall NAMES (so mock kill-chain JSONL "syscall" fields match)
  * vocab pinned from benign-train only; 0 = PAD, unseen -> rarest-train name
  * benign-only training, masked cross-entropy over the sequence
  * best state by validation ROC-AUC (strict >, tie keeps the earlier epoch)
  * threshold = 99th percentile of benign validation scores, computed AFTER
    restoring the best state (not from the last epoch)
  * val/test = split_traces() from detection.train_host_128d (per-family
    stratified attacks, same as E96/E23)

Usage:
    python detection/exp_host_lstm_ae.py --seeds 0 1 2 3 --epochs 20 \
        --out-json experiments/E98_host_lstm_ae/exp_e98_lstm_ae.json
    python detection/exp_host_lstm_ae.py --quick --no-canonical
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from detection.host_features import load_adfa, load_nr_map, pin_vocab, DATA_ROOT
from detection.host_ae import set_seed
from detection.train_host_128d import split_traces

MAX_LEN = 200
PAD_IDX = 0
THRESHOLD_SOURCE = "99th percentile of benign validation scores"
REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CANONICAL_CKPT = Path(__file__).resolve().parent / "host_lstm_ae.pt"

MOCK_TRACE_FILES = {
    "original_kill_chain": REPO_ROOT / "harness" / "results" / "host_attack_story_trace.jsonl",
    "feature_padding_variant": REPO_ROOT / "harness" / "results" / "evasion_variants" / "variant_padding.jsonl",
    "timing_morph_variant": REPO_ROOT / "harness" / "results" / "evasion_variants" / "variant_timing.jsonl",
}


class LSTMAutoencoder(nn.Module):
    def __init__(self, vocab_size, embed_dim=32, hidden=64, latent=32):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_IDX)
        self.enc = nn.LSTM(embed_dim, hidden, batch_first=True)
        self.to_latent = nn.Linear(hidden, latent)
        self.from_latent = nn.Linear(latent, hidden)
        self.dec = nn.LSTM(embed_dim, hidden, batch_first=True)
        self.out = nn.Linear(hidden, vocab_size)

    def forward(self, x, lengths):
        # x: (B, L) int64
        emb = self.embed(x)
        # encode
        packed = nn.utils.rnn.pack_padded_sequence(emb, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, (h, _) = self.enc(packed)
        z = self.to_latent(h[-1])  # (B, latent)
        # decode with teacher forcing
        dec_h = self.from_latent(z).unsqueeze(0)  # (1, B, hidden)
        dec_c = torch.zeros_like(dec_h)
        # input to decoder: shifted sequence (start with pad token)
        dec_input = torch.cat([torch.full((x.size(0), 1), PAD_IDX, dtype=torch.long, device=x.device), x[:, :-1]], dim=1)
        dec_emb = self.embed(dec_input)
        dec_out, _ = self.dec(dec_emb, (dec_h, dec_c))
        logits = self.out(dec_out)  # (B, L, vocab_size)
        return logits, z

    @torch.no_grad()
    def recon_error(self, x, lengths):
        self.eval()
        logits, _ = self.forward(x, lengths)
        # cross-entropy per position, masked
        B, L, V = logits.shape
        ce = nn.functional.cross_entropy(logits.reshape(-1, V), x.reshape(-1), reduction="none", ignore_index=PAD_IDX)
        ce = ce.reshape(B, L)
        mask = (x != PAD_IDX).float()
        err = (ce * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        return err.cpu().numpy()


def pad_seqs(seqs, max_len):
    out = np.zeros((len(seqs), max_len), dtype=np.int64)
    lens = []
    for i, s in enumerate(seqs):
        s = s[:max_len]
        out[i, :len(s)] = s
        lens.append(len(s))
    return out, np.array(lens, dtype=np.int64)


# ── token helpers ─────────────────────────────────────────────────────
def name_seq(trace, nr):
    """ADFA-LD syscall numbers -> syscall names (unknown numbers -> nr_<n>)."""
    return [nr.get(s, f"nr_{s}") for s in trace["seq"]]


def tokens_to_ids(names, vocab, unk_idx):
    """Names -> 1-based token ids (0 is PAD); unseen names -> rarest-train id."""
    return np.array([vocab.get(n, unk_idx) + 1 for n in names], dtype=np.int64)


def score_seqs(model, X, L, device, batch_size=256):
    """Reconstruction-error scores for padded id sequences (numpy in/out)."""
    model.eval()
    X = np.asarray(X, dtype=np.int64)
    L = np.maximum(np.asarray(L, dtype=np.int64), 1)
    scores = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            xb = torch.tensor(X[i:i + batch_size], dtype=torch.long, device=device)
            lb = torch.tensor(L[i:i + batch_size], dtype=torch.long, device=device)
            scores.append(model.recon_error(xb, lb))
    if not scores:
        return np.zeros(0, dtype=np.float64)
    return np.concatenate(scores)


def ckpt_vocab_size(ckpt):
    """True model vocab size (includes PAD slot); legacy-safe."""
    if "vocab_size" in ckpt:
        return int(ckpt["vocab_size"])
    state = ckpt.get("model", {})
    if "out.bias" in state:
        return int(state["out.bias"].shape[0])
    if "embed.weight" in state:
        return int(state["embed.weight"].shape[0])
    return int(ckpt["V"]) + 1


def model_from_ckpt(ckpt, device):
    """Build the LSTM AE from checkpoint metadata and load its weights."""
    vocab_size = ckpt_vocab_size(ckpt)
    model = LSTMAutoencoder(
        vocab_size,
        embed_dim=int(ckpt.get("embed_dim", 32)),
        hidden=int(ckpt.get("hidden", 64)),
        latent=int(ckpt.get("latent", 32)),
    )
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval()


def load_lstm_ae_ckpt(path, device=None):
    """Load a checkpoint written by run_experiment (or the legacy single-seed save)."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(Path(path), map_location="cpu")
    return model_from_ckpt(ckpt, device), ckpt, device


def score_trace_file(model, vocab, unk_idx, max_len, device, path):
    """Score one JSONL SyscallRecord trace file with the LSTM AE.

    Returns (score, n_records, n_used) where n_used = min(n_records, max_len).
    """
    path = Path(path)
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            rec = json.loads(line)
            if "syscall" not in rec:
                raise KeyError(f"{path}:{line_no}: record has no 'syscall' key")
            records.append(rec)
    ids = tokens_to_ids([str(r["syscall"]) for r in records], vocab, unk_idx)
    padded, lens = pad_seqs([ids], max_len)
    scores = score_seqs(model, padded, lens, device)
    return float(scores[0]), len(records), min(len(records), int(max_len))


def _mean_std(values):
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return float("nan"), float("nan")
    return float(arr.mean()), float(np.std(arr, ddof=0))


def run_mock_transfer(ckpts_or_paths, out=None, verbose=True):
    """Score the mock kill-chain + evasion variants with every seed checkpoint.

    `ckpts_or_paths` accepts checkpoint dicts (in-memory) or paths to `.pt`
    files (e.g. per-seed files in ckpt_dir, or the canonical seed-0 ckpt).
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    entries = {key: [] for key in MOCK_TRACE_FILES}

    for item in ckpts_or_paths:
        if isinstance(item, (str, Path)):
            model, ckpt, dev = load_lstm_ae_ckpt(item, device)
        else:
            ckpt = item
            model = model_from_ckpt(ckpt, device)
            dev = device
        vocab = ckpt["vocab"]
        unk_idx = int(ckpt.get("unk_idx", 0))
        max_len = int(ckpt.get("max_len", MAX_LEN))
        threshold = float(ckpt["threshold"])
        seed = int(ckpt.get("seed", -1))
        for key, path in MOCK_TRACE_FILES.items():
            if not Path(path).exists():
                entries[key].append({"seed": seed, "score": None, "threshold": threshold,
                                     "flagged": None, "n_records": 0, "n_used": 0,
                                     "error": f"missing file: {path}"})
                continue
            score, n_records, n_used = score_trace_file(
                model, vocab, unk_idx, max_len, dev, path)
            entries[key].append({
                "seed": seed,
                "score": float(score),
                "threshold": threshold,
                "flagged": bool(score > threshold),
                "n_records": int(n_records),
                "n_used": int(n_used),
            })

    variants = {}
    for key, rows in entries.items():
        scores = [r["score"] for r in rows if r.get("score") is not None]
        scores_mean, scores_std = _mean_std(scores)
        thresholds = [r["threshold"] for r in rows]
        threshold_mean = float(np.mean(thresholds)) if thresholds else float("nan")
        flagged_count = int(sum(1 for r in rows if r.get("flagged")))
        variants[key] = {
            "per_seed": rows,
            "scores": [float(s) for s in scores],
            "scores_mean": scores_mean,
            "scores_std": scores_std,
            "threshold_mean": threshold_mean,
            "flagged_count": flagged_count,
            "n_seeds": int(len(rows)),
        }

    n = len(entries["original_kill_chain"])
    base_flagged = variants["original_kill_chain"]["flagged_count"]
    pad_flagged = variants["feature_padding_variant"]["flagged_count"]
    tim_flagged = variants["timing_morph_variant"]["flagged_count"]
    if n == 0:
        verdict = "No seed checkpoints were available; mock transfer not evaluated."
    elif base_flagged == 0:
        verdict = (f"Baseline not detected; evasion not measurable "
                   f"(original kill-chain flagged in 0/{n} seeds).")
    elif base_flagged == n:
        verdict = (f"Baseline detected in all {n} seeds; evasion variants flagged "
                   f"{pad_flagged}/{n} (padding) and {tim_flagged}/{n} (timing).")
    else:
        verdict = (f"Baseline detected in {base_flagged}/{n} seeds; evasion variants "
                   f"flagged {pad_flagged}/{n} (padding) and {tim_flagged}/{n} (timing).")

    result = {"variants": variants, "verdict": verdict}
    if out is not None:
        out_path = Path(out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    if verbose:
        print("\nmock transfer (score > seed threshold => flagged):")
        for key, v in variants.items():
            print(f"  {key}: mean={v['scores_mean']:.6f} std={v['scores_std']:.6f} "
                  f"thr_mean={v['threshold_mean']:.6f} flagged={v['flagged_count']}/{v['n_seeds']}")
        print(f"  verdict: {verdict}")
    return result


def run_experiment(seeds=(0, 1, 2, 3), split_seed=0, epochs=20, max_len=200, batch=32,
                   lr=1e-3, out_json=None, ckpt_dir=None, canonical_ckpt=None,
                   verbose=True):
    """Train/evaluate the LSTM AE across seeds with the E96 split convention.

    Returns the JSON-serializable result dict and writes `out_json` if given.
    Per-seed checkpoints are written as `ckpt_seed{seed}.pt` in `ckpt_dir`;
    seed 0 is also written to `canonical_ckpt` when provided.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if verbose:
        print(f"device={device} torch={torch.__version__}")

    nr = load_nr_map(DATA_ROOT / "ADFA-LD+Syscall+List.txt")
    traces = load_adfa(DATA_ROOT)
    tr = [t for t in traces if t["split"] == "train"]

    pin = pin_vocab([name_seq(t, nr) for t in tr])
    vocab = dict(pin["vocab"])
    V = int(pin["V"])
    unk_idx = int(pin["unk_idx"])
    vocab_size = V + 1  # 0 = PAD, names -> 1..V
    assert V > 0, "empty training vocabulary"

    def to_ids(t):
        return tokens_to_ids(name_seq(t, nr), vocab, unk_idx)

    train_ids = [to_ids(t) for t in tr]
    max_train_id = max(int(a.max()) for a in train_ids if a.size)
    assert max_train_id == V, f"max token id {max_train_id} != V {V}"

    val_b, test_b, val_a, test_a = split_traces(traces, split_seed)
    Xtr, Ltr = pad_seqs(train_ids, max_len)
    Xvb, Lvb = pad_seqs([to_ids(t) for t in val_b], max_len)
    Xva, Lva = pad_seqs([to_ids(t) for t in val_a], max_len)
    Xtb, Ltb = pad_seqs([to_ids(t) for t in test_b], max_len)
    Xta, Lta = pad_seqs([to_ids(t) for t in test_a], max_len)

    yv = np.array([0] * len(val_b) + [1] * len(val_a))
    yt = np.array([0] * len(test_b) + [1] * len(test_a))

    counts = {
        "n_traces": int(len(traces)),
        "n_train": int(len(tr)),
        "n_val_benign": int(len(val_b)),
        "n_val_attack": int(len(val_a)),
        "n_test_benign": int(len(test_b)),
        "n_test_attack": int(len(test_a)),
        "n_val_benign_pool": int(sum(1 for t in traces if t["split"] == "val_benign")),
        "n_attack_total": int(sum(1 for t in traces if t["split"] == "attack")),
    }
    if verbose:
        print(f"traces: {len(traces)} (train benign {len(tr)}, "
              f"val benign {counts['n_val_benign_pool']}, attack {counts['n_attack_total']})")
        print(f"vocab V={V} vocab_size={vocab_size} unk_idx={unk_idx} (tokens = syscall names)")
        print(f"val {len(val_b)}b+{len(val_a)}a | test {len(test_b)}b+{len(test_a)}a "
              f"| max_len={max_len}")

    per_seed = []
    in_memory_ckpts = []
    for seed in seeds:
        sd = int(seed)
        # Seed BEFORE model init and DataLoader construction (shuffle order).
        set_seed(sd)
        train_ds = TensorDataset(torch.tensor(Xtr, dtype=torch.long),
                                 torch.tensor(Ltr, dtype=torch.long))
        train_dl = DataLoader(train_ds, batch_size=batch, shuffle=True)
        model = LSTMAutoencoder(vocab_size).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=lr)

        best_val_auc = -1.0
        best_state = None
        best_epoch = 0
        final_loss = float("nan")
        epochs_run = 0

        if verbose:
            print(f"\n[seed={sd}] training up to {epochs} epochs")
        for ep in range(int(epochs)):
            model.train()
            total_loss = 0.0
            n_batches = 0
            for xb, lb in train_dl:
                xb, lb = xb.to(device), lb.to(device)
                logits, _ = model(xb, lb)
                _, _, out_v = logits.shape
                loss = nn.functional.cross_entropy(
                    logits.reshape(-1, out_v), xb.reshape(-1),
                    reduction="mean", ignore_index=PAD_IDX)
                opt.zero_grad()
                loss.backward()
                opt.step()
                total_loss += float(loss.item())
                n_batches += 1
            final_loss = total_loss / max(n_batches, 1)
            epochs_run = ep + 1

            val_b_ep = score_seqs(model, Xvb, Lvb, device)
            val_a_ep = score_seqs(model, Xva, Lva, device)
            val_auc_ep = float(roc_auc_score(yv, np.concatenate([val_b_ep, val_a_ep])))

            if val_auc_ep > best_val_auc:
                best_val_auc = val_auc_ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_epoch = ep

            if verbose and (ep % 5 == 0 or ep == int(epochs) - 1):
                print(f"  epoch {ep:3d} | loss {final_loss:.4f} | val AUC {val_auc_ep:.4f} "
                      f"| best {best_val_auc:.4f} (ep {best_epoch})")

        if best_state is None:  # epochs <= 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(best_state)
        model.eval()

        # Recompute ALL scores AFTER restoring the best state.
        val_b_scores = score_seqs(model, Xvb, Lvb, device)
        val_a_scores = score_seqs(model, Xva, Lva, device)
        test_b_scores = score_seqs(model, Xtb, Ltb, device)
        test_a_scores = score_seqs(model, Xta, Lta, device)

        threshold = float(np.percentile(val_b_scores, 99))
        val_auc = float(roc_auc_score(yv, np.concatenate([val_b_scores, val_a_scores])))
        test_auc = float(roc_auc_score(yt, np.concatenate([test_b_scores, test_a_scores])))
        test_benign_fpr = float(np.mean(test_b_scores > threshold))
        test_attack_recall = float(np.mean(test_a_scores > threshold))
        test_benign_flagged = int(np.sum(test_b_scores > threshold))
        test_attack_flagged = int(np.sum(test_a_scores > threshold))
        val_benign_flagged = int(np.sum(val_b_scores > threshold))
        val_attack_flagged = int(np.sum(val_a_scores > threshold))

        if verbose:
            print(f"  best epoch={best_epoch} epochs_run={epochs_run} final_loss={final_loss:.6f}")
            print(f"  threshold (99th pct benign val, post-restore)={threshold:.6f}")
            print(f"  val AUC={val_auc:.4f} test AUC={test_auc:.4f}")
            print(f"  val benign flagged={val_benign_flagged}/{len(val_b)} "
                  f"attack flagged={val_attack_flagged}/{len(val_a)}")
            print(f"  test benign flagged={test_benign_flagged}/{len(test_b)} "
                  f"attack flagged={test_attack_flagged}/{len(test_a)} "
                  f"| FPR={test_benign_fpr:.4f} recall={test_attack_recall:.4f}")

        model_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        ckpt = {
            "model": model_cpu,
            "vocab": dict(pin["vocab"]),
            "unk_idx": int(unk_idx),
            "V": int(V),
            "vocab_size": int(vocab_size),
            "max_len": int(max_len),
            "threshold": float(threshold),
            "threshold_source": THRESHOLD_SOURCE,
            "val_auc": float(val_auc),
            "test_auc": float(test_auc),
            "best_epoch": int(best_epoch),
            "seed": int(sd),
            "split_seed": int(split_seed),
            "epochs_requested": int(epochs),
            "epochs_run": int(epochs_run),
            "embed_dim": 32,
            "hidden": 64,
            "latent": 32,
            "device": str(device),
        }

        if ckpt_dir is not None:
            ckpt_dir_p = Path(ckpt_dir)
            ckpt_dir_p.mkdir(parents=True, exist_ok=True)
            ckpt_path = ckpt_dir_p / f"ckpt_seed{sd}.pt"
            torch.save(ckpt, ckpt_path)
            if verbose:
                print(f"  saved checkpoint -> {ckpt_path}")
        if sd == 0 and canonical_ckpt is not None:
            canon_path = Path(canonical_ckpt)
            canon_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(ckpt, canon_path)
            if verbose:
                print(f"  saved canonical checkpoint -> {canon_path}")

        in_memory_ckpts.append(ckpt)
        per_seed.append({
            "seed": sd,
            "best_epoch": int(best_epoch),
            "epochs_run": int(epochs_run),
            "final_loss": float(final_loss),
            "val_auc": float(val_auc),
            "test_auc": float(test_auc),
            "threshold": float(threshold),
            "threshold_source": THRESHOLD_SOURCE,
            "test_benign_fpr": float(test_benign_fpr),
            "test_attack_recall": float(test_attack_recall),
            "test_benign_flagged": int(test_benign_flagged),
            "test_attack_flagged": int(test_attack_flagged),
            "val_benign_flagged": int(val_benign_flagged),
            "val_attack_flagged": int(val_attack_flagged),
            "n_train": int(len(tr)),
            "n_val_benign": int(len(val_b)),
            "n_val_attack": int(len(val_a)),
            "n_test_benign": int(len(test_b)),
            "n_test_attack": int(len(test_a)),
            "ben_val_mean": float(val_b_scores.mean()),
            "ben_val_max": float(val_b_scores.max()),
            "atk_val_mean": float(val_a_scores.mean()),
            "atk_val_max": float(val_a_scores.max()),
            "ben_test_mean": float(test_b_scores.mean()),
            "ben_test_max": float(test_b_scores.max()),
            "atk_test_mean": float(test_a_scores.mean()),
            "atk_test_max": float(test_a_scores.max()),
        })

    # Mock transfer: reload the per-seed checkpoint files when available so the
    # saved artifacts are what gets scored; otherwise use in-memory checkpoints.
    mock_inputs = in_memory_ckpts
    if ckpt_dir is not None:
        ckpt_paths = [Path(ckpt_dir) / f"ckpt_seed{int(s)}.pt" for s in seeds]
        if all(p.exists() for p in ckpt_paths):
            mock_inputs = ckpt_paths
    mock_transfer = run_mock_transfer(mock_inputs, verbose=verbose)

    val_auc_mean, val_auc_std = _mean_std([r["val_auc"] for r in per_seed])
    test_auc_mean, test_auc_std = _mean_std([r["test_auc"] for r in per_seed])
    threshold_mean, threshold_std = _mean_std([r["threshold"] for r in per_seed])
    fpr_mean, _ = _mean_std([r["test_benign_fpr"] for r in per_seed])
    recall_mean, recall_std = _mean_std([r["test_attack_recall"] for r in per_seed])

    result = {
        "experiment": "E98_host_lstm_ae",
        "description": ("LSTM autoencoder on raw ADFA-LD syscall-name sequences: "
                        "multi-seed benign-only training with validation-AUC best-state "
                        "selection and 99th-percentile benign-validation threshold."),
        "dataset": "ADFA-LD",
        "protocol": ("benign-only train; same split as E96/E23 (50/50 benign val/test, "
                     "per-family stratified attacks); tokens are syscall names; "
                     "val-AUC best state; threshold 99th pct benign val computed after "
                     "restoring best state"),
        "threshold_source": THRESHOLD_SOURCE,
        "split_seed": int(split_seed),
        "device": str(device),
        "torch_version": str(torch.__version__),
        "summary_std_ddof": 0,
        "hyperparameters": {
            "epochs_max": int(epochs),
            "max_len": int(max_len),
            "batch": int(batch),
            "lr": float(lr),
            "embed_dim": 32,
            "hidden": 64,
            "latent": 32,
        },
        "features": {
            "tokens": "syscall names",
            "vocab_size": int(vocab_size),
            "V": int(V),
            "unk_idx": int(unk_idx),
        },
        "counts": counts,
        "per_seed": per_seed,
        "summary": {
            "val_auc_mean": val_auc_mean,
            "val_auc_std": val_auc_std,
            "test_auc_mean": test_auc_mean,
            "test_auc_std": test_auc_std,
            "threshold_mean": threshold_mean,
            "threshold_std": threshold_std,
            "test_benign_fpr_mean": fpr_mean,
            "test_attack_recall_mean": recall_mean,
            "test_attack_recall_std": recall_std,
        },
        "mock_transfer": mock_transfer,
    }

    if out_json is not None:
        out_path = Path(out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        if verbose:
            print(f"\nwrote JSON -> {out_path}")

    if verbose:
        print(f"\nsummary ({len(per_seed)} seeds, std ddof=0): "
              f"val AUC {val_auc_mean:.4f}+-{val_auc_std:.4f} | "
              f"test AUC {test_auc_mean:.4f}+-{test_auc_std:.4f} | "
              f"recall {recall_mean:.4f}+-{recall_std:.4f} | "
              f"threshold {threshold_mean:.6f}+-{threshold_std:.6f}")

    return result


def main():
    ap = argparse.ArgumentParser(
        description="LSTM AE on ADFA-LD syscall sequences (E98: reproducible multi-seed).")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--split-seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--max-len", type=int, default=200)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--ckpt-dir", default=None)
    ap.add_argument("--canonical-ckpt", default=str(DEFAULT_CANONICAL_CKPT),
                    help="Path for the canonical seed-0 checkpoint.")
    ap.add_argument("--no-canonical", action="store_true",
                    help="Do not write the canonical checkpoint.")
    ap.add_argument("--quick", action="store_true",
                    help="Smoke run: seeds=[0], epochs=2")
    args = ap.parse_args()
    if args.quick:
        args.seeds = [0]
        args.epochs = 2

    canonical_ckpt = None if args.no_canonical else args.canonical_ckpt
    run_experiment(
        seeds=args.seeds,
        split_seed=args.split_seed,
        epochs=args.epochs,
        max_len=args.max_len,
        batch=args.batch,
        lr=args.lr,
        out_json=args.out_json,
        ckpt_dir=args.ckpt_dir,
        canonical_ckpt=canonical_ckpt,
        verbose=True,
    )


if __name__ == "__main__":
    main()
