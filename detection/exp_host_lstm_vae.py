"""Experiment: LSTM-VAE on ADFA-LD syscall sequences (E101, 4-seed).

The plain LSTM AE (E98, exp_host_lstm_ae.py) reached val AUC ~0.80 on dynamic
features. VLRAE4ID (2024) reports AUC ~0.93 with an LSTM *variational*
autoencoder + static features. E101 tests the variational version alone
(dynamic only, benign-only train) so the VAE-vs-AE delta is attributable.

Protocol (same split/threshold convention as E96/E98):
  * tokens are syscall NAMES (so mock kill-chain JSONL "syscall" fields match)
  * vocab pinned from benign-train only; 0 = PAD, unseen -> rarest-train name
  * benign-only training, masked cross-entropy + beta-weighted KL
  * max_len=200 (same as E98's plain LSTM AE) so the VAE-vs-AE delta is not
    confounded by a different truncation length
  * best state by validation ROC-AUC (strict >, tie keeps the earlier epoch)
  * threshold = 99th percentile of benign validation scores, computed AFTER
    restoring the best state (not from the last epoch)
  * val/test = split_traces() from detection.train_host_128d (per-family
    stratified attacks, same as E96/E98)
  * DETERMINISTIC EVAL: training samples z = mu + std*eps, but recon_error()
    encodes to mu and decodes mu directly (no sampling), so scores, AUC and
    thresholds are reproducible run to run (`eval_uses_mu`: true).
  * one model per seed; seed set before DataLoader/model construction.

Usage:
    python detection/exp_host_lstm_vae.py --seeds 0 1 2 3 --epochs 30 \
        --out-json experiments/E101_host_lstm_vae/exp_e101_lstm_vae.json
    python detection/exp_host_lstm_vae.py --quick --no-canonical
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
from detection.exp_host_lstm_ae import (
    MOCK_TRACE_FILES,
    _mean_std,
    ckpt_vocab_size,
    name_seq,
    pad_seqs,
    score_seqs,
    tokens_to_ids,
)

PAD_IDX = 0
THRESHOLD_SOURCE = "99th percentile of benign validation scores"
REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CANONICAL_CKPT = Path(__file__).resolve().parent / "host_lstm_vae.pt"


class LSTMVAE(nn.Module):
    """LSTM variational autoencoder over syscall-id sequences (latent=16)."""

    def __init__(self, vocab_size, embed_dim=32, hidden=64, latent=16):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_IDX)
        self.enc = nn.LSTM(embed_dim, hidden, batch_first=True)
        self.mu = nn.Linear(hidden, latent)
        self.logvar = nn.Linear(hidden, latent)
        self.from_latent = nn.Linear(latent, hidden)
        self.dec = nn.LSTM(embed_dim, hidden, batch_first=True)
        self.out = nn.Linear(hidden, vocab_size)

    def encode(self, x, lengths):
        # x: (B, L) int64, lengths: (B,)
        emb = self.embed(x)
        packed = nn.utils.rnn.pack_padded_sequence(
            emb, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, (h, _) = self.enc(packed)
        h = h[-1]
        return self.mu(h), self.logvar(h)

    def decode(self, z, x):
        # Teacher forcing: decoder input is the sequence shifted right by one.
        dec_h = self.from_latent(z).unsqueeze(0)  # (1, B, hidden)
        dec_c = torch.zeros_like(dec_h)
        dec_input = torch.cat(
            [torch.full((x.size(0), 1), PAD_IDX, dtype=torch.long, device=x.device),
             x[:, :-1]], dim=1)
        dec_emb = self.embed(dec_input)
        dec_out, _ = self.dec(dec_emb, (dec_h, dec_c))
        return self.out(dec_out)

    def forward(self, x, lengths, sample=True):
        """Encode, optionally sample z ~ N(mu, exp(logvar)), decode.

        Training passes sample=True (stochastic latent). Deterministic
        evaluation uses sample=False, i.e. z = mu.
        """
        mu, logvar = self.encode(x, lengths)
        if sample:
            std = torch.exp(0.5 * logvar)
            z = mu + std * torch.randn_like(std)
        else:
            z = mu
        return self.decode(z, x), mu, logvar

    @torch.no_grad()
    def recon_error(self, x, lengths):
        """Deterministic per-sequence reconstruction CE (decodes mu, no sampling)."""
        self.eval()
        logits, _, _ = self.forward(x, lengths, sample=False)
        B, L, V = logits.shape
        ce = nn.functional.cross_entropy(
            logits.reshape(-1, V), x.reshape(-1),
            reduction="none", ignore_index=PAD_IDX).reshape(B, L)
        mask = (x != PAD_IDX).float()
        return ((ce * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)).cpu().numpy()


# ── checkpoint helpers ────────────────────────────────────────────────
def vae_from_ckpt(ckpt, device):
    """Build the LSTM-VAE from checkpoint metadata and load its weights."""
    vocab_size = ckpt_vocab_size(ckpt)
    model = LSTMVAE(
        vocab_size,
        embed_dim=int(ckpt.get("embed_dim", 32)),
        hidden=int(ckpt.get("hidden", 64)),
        latent=int(ckpt.get("latent", 16)),
    )
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval()


def load_lstm_vae_ckpt(path, device=None):
    """Load a checkpoint written by run_experiment (or the legacy single-seed save)."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(Path(path), map_location="cpu")
    return vae_from_ckpt(ckpt, device), ckpt, device


def score_trace_file_vae(model, vocab, unk_idx, max_len, device, path):
    """Score one JSONL SyscallRecord trace file with the LSTM-VAE.

    Records are read from `syscall` NAME fields (matching the mock JSONL
    format), mapped through the pinned vocab, padded/truncated to `max_len`,
    and scored deterministically (mu decode, no sampling).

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


def run_mock_transfer_vae(ckpts_or_paths, out=None, verbose=True):
    """Score the mock kill-chain + evasion variants with every seed checkpoint.

    `ckpts_or_paths` accepts checkpoint dicts (in-memory) or paths to `.pt`
    files. Same structure/verdict convention as E98.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    entries = {key: [] for key in MOCK_TRACE_FILES}

    for item in ckpts_or_paths:
        if isinstance(item, (str, Path)):
            model, ckpt, dev = load_lstm_vae_ckpt(item, device)
        else:
            ckpt = item
            model = vae_from_ckpt(ckpt, device)
            dev = device
        vocab = ckpt["vocab"]
        unk_idx = int(ckpt.get("unk_idx", 0))
        max_len = int(ckpt.get("max_len", 200))
        threshold = float(ckpt["threshold"])
        seed = int(ckpt.get("seed", -1))
        for key, path in MOCK_TRACE_FILES.items():
            if not Path(path).exists():
                entries[key].append({"seed": seed, "score": None, "threshold": threshold,
                                     "flagged": None, "n_records": 0, "n_used": 0,
                                     "error": f"missing file: {path}"})
                continue
            score, n_records, n_used = score_trace_file_vae(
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


def run_experiment(seeds=(0, 1, 2, 3), split_seed=0, epochs=30, max_len=200, batch=32,
                   lr=1e-3, beta_max=0.5, out_json=None, ckpt_dir=None,
                   canonical_ckpt=None, verbose=True):
    """Train/evaluate the LSTM-VAE across seeds with the E96/E98 split convention.

    Returns the JSON-serializable result dict and writes `out_json` if given.
    Per-seed checkpoints are written as `ckpt_seed{seed}.pt` in `ckpt_dir`;
    seed 0 is also written to `canonical_ckpt` when provided. Evaluation is
    deterministic: recon_error decodes mu (no latent sampling).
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
        model = LSTMVAE(vocab_size).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=lr)

        best_val_auc = -1.0
        best_state = None
        best_epoch = 0
        final_loss = float("nan")
        final_beta = float("nan")
        epochs_run = 0

        if verbose:
            print(f"\n[seed={sd}] training up to {epochs} epochs (beta_max={beta_max})")
        for ep in range(int(epochs)):
            model.train()
            beta = float(beta_max) * min(1.0, (ep + 1) / max(1, int(epochs) // 2))
            total_loss = 0.0
            n_batches = 0
            for xb, lb in train_dl:
                xb, lb = xb.to(device), lb.to(device)
                logits, mu, logvar = model(xb, lb)  # sampled z during training
                _, _, out_v = logits.shape
                rec = nn.functional.cross_entropy(
                    logits.reshape(-1, out_v), xb.reshape(-1),
                    reduction="mean", ignore_index=PAD_IDX)
                kl = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
                loss = rec + beta * kl
                opt.zero_grad()
                loss.backward()
                opt.step()
                total_loss += float(loss.item())
                n_batches += 1
            final_loss = total_loss / max(n_batches, 1)
            final_beta = beta
            epochs_run = ep + 1

            # Deterministic validation scoring (mu decode, no sampling).
            val_b_ep = score_seqs(model, Xvb, Lvb, device)
            val_a_ep = score_seqs(model, Xva, Lva, device)
            val_auc_ep = float(roc_auc_score(yv, np.concatenate([val_b_ep, val_a_ep])))

            if val_auc_ep > best_val_auc:
                best_val_auc = val_auc_ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_epoch = ep

            if verbose and (ep % 5 == 0 or ep == int(epochs) - 1):
                print(f"  epoch {ep:3d} | loss {final_loss:.4f} | beta {beta:.3f} "
                      f"| val AUC {val_auc_ep:.4f} | best {best_val_auc:.4f} (ep {best_epoch})")

        if best_state is None:  # epochs <= 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(best_state)
        model.eval()

        # Recompute ALL scores AFTER restoring the best state (deterministic mu).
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
            print(f"  best epoch={best_epoch} epochs_run={epochs_run} "
                  f"final_loss={final_loss:.6f} final_beta={final_beta:.3f}")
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
            "beta_max": float(beta_max),
            "embed_dim": 32,
            "hidden": 64,
            "latent": 16,
            "eval_uses_mu": True,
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
            "final_beta": float(final_beta),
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
    mock_transfer = run_mock_transfer_vae(mock_inputs, verbose=verbose)

    val_auc_mean, val_auc_std = _mean_std([r["val_auc"] for r in per_seed])
    test_auc_mean, test_auc_std = _mean_std([r["test_auc"] for r in per_seed])
    threshold_mean, threshold_std = _mean_std([r["threshold"] for r in per_seed])
    fpr_mean, fpr_std = _mean_std([r["test_benign_fpr"] for r in per_seed])
    recall_mean, recall_std = _mean_std([r["test_attack_recall"] for r in per_seed])

    result = {
        "experiment": "E101_host_lstm_vae",
        "description": ("LSTM variational autoencoder on raw ADFA-LD syscall-name "
                        "sequences: multi-seed benign-only training with beta-KL, "
                        "validation-AUC best-state selection, deterministic mu-based "
                        "evaluation, and 99th-percentile benign-validation threshold. "
                        "max_len=200 matches E98's plain LSTM AE so the VAE-vs-AE "
                        "delta is attributable to the variational objective."),
        "dataset": "ADFA-LD",
        "protocol": ("benign-only train; same split as E96/E98 (50/50 benign val/test, "
                     "per-family stratified attacks); syscall-name tokens; beta-KL VAE; "
                     "deterministic eval via mu; best state by val AUC; threshold 99th "
                     "pct benign val computed after restoring best state"),
        "threshold_source": THRESHOLD_SOURCE,
        "split_seed": int(split_seed),
        "device": str(device),
        "torch_version": str(torch.__version__),
        "summary_std_ddof": 0,
        "eval_uses_mu": True,
        "hyperparameters": {
            "epochs_max": int(epochs),
            "max_len": int(max_len),
            "batch": int(batch),
            "lr": float(lr),
            "beta_max": float(beta_max),
            "embed_dim": 32,
            "hidden": 64,
            "latent": 16,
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
            "test_benign_fpr_std": fpr_std,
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
        description="LSTM-VAE on ADFA-LD syscall sequences (E101: reproducible multi-seed).")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--split-seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--max-len", type=int, default=200)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--beta", type=float, default=0.5)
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
        beta_max=args.beta,
        out_json=args.out_json,
        ckpt_dir=args.ckpt_dir,
        canonical_ckpt=canonical_ckpt,
        verbose=True,
    )


if __name__ == "__main__":
    main()
