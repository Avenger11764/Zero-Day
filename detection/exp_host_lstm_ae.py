"""Experiment: LSTM autoencoder on ADFA-LD syscall sequences (dynamic features).

Motivated by VLRAE4ID (2024): dynamic features (sequence order via LSTM VAE)
improve detection over static count vectors. This tests whether an LSTM AE on
raw syscall sequences beats the feedforward SAE (AUC 0.71) on ADFA-LD.

Usage: python detection/exp_host_lstm_ae.py [--epochs 20] [--max-len 200]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from detection.host_features import load_adfa, load_nr_map, pin_vocab, DATA_ROOT

MAX_LEN = 200
PAD_IDX = 0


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--max-len", type=int, default=200)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}")

    root = DATA_ROOT
    nr = load_nr_map(root / "ADFA-LD+Syscall+List.txt")
    traces = load_adfa(root)
    tr = [t for t in traces if t["split"] == "train"]
    val_b = [t for t in traces if t["split"] == "val_benign"]
    val_a = [t for t in traces if t["split"] == "attack"]

    pin = pin_vocab([t["seq"] for t in tr])
    V = pin["V"]
    vocab_size = V + 1  # +1 for PAD
    print(f"train {len(tr)} | V={V} vocab_size={vocab_size}")

    def to_idx(seq):
        return np.array([pin["vocab"].get(s, pin["unk_idx"]) + 1 for s in seq], dtype=np.int64)  # +1 so 0=PAD

    train_seqs = [to_idx(t["seq"]) for t in tr]
    val_b_seqs = [to_idx(t["seq"]) for t in val_b]
    val_a_seqs = [to_idx(t["seq"]) for t in val_a]

    Xtr, Ltr = pad_seqs(train_seqs, args.max_len)
    Xvb, Lvb = pad_seqs(val_b_seqs, args.max_len)
    Xva, Lva = pad_seqs(val_a_seqs, args.max_len)

    train_ds = TensorDataset(torch.tensor(Xtr), torch.tensor(Ltr))
    train_dl = DataLoader(train_ds, batch_size=args.batch, shuffle=True)

    model = LSTMAutoencoder(vocab_size).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    print(f"model params: {sum(p.numel() for p in model.parameters())}")

    # split val: 50/50 benign/attack
    rng = np.random.default_rng(0)
    perm_b = rng.permutation(len(val_b_seqs))
    hb = len(val_b_seqs) // 2
    val_b_idx = perm_b[:hb]
    test_b_idx = perm_b[hb:]
    perm_a = rng.permutation(len(val_a_seqs))
    ha = len(val_a_seqs) // 2
    val_a_idx = perm_a[:ha]
    test_a_idx = perm_a[ha:]

    Xvb_val, Lvb_val = pad_seqs([val_b_seqs[i] for i in val_b_idx], args.max_len)
    Xva_val, Lva_val = pad_seqs([val_a_seqs[i] for i in val_a_idx], args.max_len)
    Xvb_test, Lvb_test = pad_seqs([val_b_seqs[i] for i in test_b_idx], args.max_len)
    Xva_test, Lva_test = pad_seqs([val_a_seqs[i] for i in test_a_idx], args.max_len)

    yv = np.array([0]*len(val_b_idx) + [1]*len(val_a_idx))
    yt = np.array([0]*len(test_b_idx) + [1]*len(test_a_idx))

    best_val_auc = 0.0
    best_state = None
    best_epoch = 0

    for ep in range(args.epochs):
        model.train()
        total_loss = 0.0
        for xb, lb in train_dl:
            xb, lb = xb.to(device), lb.to(device)
            logits, _ = model(xb, lb)
            B, L, V = logits.shape
            loss = nn.functional.cross_entropy(logits.reshape(-1, V), xb.reshape(-1), reduction="mean", ignore_index=PAD_IDX)
            opt.zero_grad(); loss.backward(); opt.step()
            total_loss += loss.item()
        # val AUC
        model.eval()
        err_vb = model.recon_error(torch.tensor(Xvb_val).to(device), torch.tensor(Lvb_val).to(device))
        err_va = model.recon_error(torch.tensor(Xva_val).to(device), torch.tensor(Lva_val).to(device))
        sv = np.concatenate([err_vb, err_va])
        from sklearn.metrics import roc_auc_score
        val_auc = float(roc_auc_score(yv, sv))
        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = ep
        print(f"  epoch {ep:3d} | loss {total_loss/len(train_dl):.4f} | val AUC {val_auc:.4f} | best {best_val_auc:.4f} (ep {best_epoch})")

    # restore best
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()

    # test AUC
    err_tb = model.recon_error(torch.tensor(Xvb_test).to(device), torch.tensor(Lvb_test).to(device))
    err_ta = model.recon_error(torch.tensor(Xva_test).to(device), torch.tensor(Lva_test).to(device))
    st = np.concatenate([err_tb, err_ta])
    test_auc = float(roc_auc_score(yt, st))
    print(f"\nbest epoch={best_epoch} val AUC={best_val_auc:.4f} test AUC={test_auc:.4f}")

    # threshold = 99th pct of benign val errors
    thr = float(np.percentile(err_vb, 99))
    print(f"threshold (99th pct benign val)={thr:.6f}")
    print(f"  benign val err: mean={err_vb.mean():.6f} max={err_vb.max():.6f}")
    print(f"  attack val err: mean={err_va.mean():.6f} max={err_va.max():.6f}")
    print(f"  flagged benign={int((err_vb>thr).sum())}/{len(err_vb)} attack={int((err_va>thr).sum())}/{len(err_va)}")

    # save
    out = Path(__file__).resolve().parent / "host_lstm_ae.pt"
    torch.save({"model": model.state_dict(), "vocab": pin["vocab"], "V": V, "max_len": args.max_len,
                "val_auc": best_val_auc, "test_auc": test_auc, "threshold": thr}, out)
    print(f"saved -> {out.name}")


if __name__ == "__main__":
    main()
