"""Score the mock kill-chain + variants with the LSTM AE.

Usage: python detection/score_host_lstm_ae.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

REPO = Path(__file__).resolve().parent.parent
TRACE = REPO / "harness" / "results" / "host_attack_story_trace.jsonl"
PAD_V = REPO / "harness" / "results" / "evasion_variants" / "variant_padding.jsonl"
TIME_V = REPO / "harness" / "results" / "evasion_variants" / "variant_timing.jsonl"
CKPT = REPO / "detection" / "host_lstm_ae.pt"
MAX_LEN = 200
PAD_IDX = 0


def load_trace(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def pad(seq, max_len):
    out = np.zeros(max_len, dtype=np.int64)
    s = seq[:max_len]
    out[:len(s)] = s
    return out, len(s)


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
        emb = self.embed(x)
        packed = nn.utils.rnn.pack_padded_sequence(emb, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, (h, _) = self.enc(packed)
        z = self.to_latent(h[-1])
        dec_h = self.from_latent(z).unsqueeze(0)
        dec_c = torch.zeros_like(dec_h)
        dec_input = torch.cat([torch.full((x.size(0), 1), PAD_IDX, dtype=torch.long, device=x.device), x[:, :-1]], dim=1)
        dec_emb = self.embed(dec_input)
        dec_out, _ = self.dec(dec_emb, (dec_h, dec_c))
        logits = self.out(dec_out)
        return logits, z

    @torch.no_grad()
    def recon_error(self, x, lengths):
        self.eval()
        logits, _ = self.forward(x, lengths)
        B, L, V = logits.shape
        ce = nn.functional.cross_entropy(logits.reshape(-1, V), x.reshape(-1), reduction="none", ignore_index=PAD_IDX)
        ce = ce.reshape(B, L)
        mask = (x != PAD_IDX).float()
        err = (ce * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        return err.cpu().numpy()


def main():
    ckpt = torch.load(CKPT, map_location="cpu")
    vocab = ckpt["vocab"]
    V = ckpt["V"]  # vocab_size (includes PAD slot)
    threshold = float(ckpt["threshold"])
    print(f"model loaded: val AUC {ckpt['val_auc']:.4f}, threshold {threshold:.6f}, V {V}")

    model = LSTMAutoencoder(V, 32, 64, 32)
    model.load_state_dict(ckpt["model"])
    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    def to_idx(seq_names):
        return [vocab.get(s, 0) + 1 for s in seq_names]  # +1 for PAD

    def pad(seq, max_len):
        out = np.zeros(max_len, dtype=np.int64)
        s = seq[:max_len]
        out[:len(s)] = s
        return out, len(s)

    traces = {
        "original_kill_chain": TRACE,
        "feature_padding_variant": PAD_V,
        "timing_morph_variant": TIME_V,
    }
    if not PAD_V.exists():
        from harness.host_evasion_variants import generate_variants
        generate_variants(str(TRACE), str(PAD_V.parent))

    for name, path in traces.items():
        if not path.exists():
            print(f"  [!] {name}: file missing, skipping")
            continue
        records = load_trace(path)
        seq_names = [r["syscall"] for r in records]
        idx = to_idx(seq_names)
        padded, L = pad(idx, MAX_LEN)
        x = torch.tensor(padded, dtype=torch.long).unsqueeze(0).to(device)
        ln = torch.tensor([L], dtype=torch.long).to(device)
        err = float(model.recon_error(x, ln)[0])
        flagged = err > threshold
        print(f"  {name}: score={err:.6f} threshold={threshold:.6f} flagged={'YES' if flagged else 'NO'} ({len(records)} records)")


if __name__ == "__main__":
    main()
