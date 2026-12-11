"""Experiment: LSTM-VAE on ADFA-LD syscall sequences (dynamic features, KL).

The plain LSTM AE (exp_host_lstm_ae.py) reached val AUC 0.807. VLRAE4ID (2024)
reports AUC 0.93 with an LSTM *variational* autoencoder + static features. This
tests the variational version alone (dynamic only) so the delta is attributable.

Usage: python detection/exp_host_lstm_vae.py [--epochs 30] [--max-len 400]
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
from sklearn.metrics import roc_auc_score

PAD_IDX = 0


class LSTMVAE(nn.Module):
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
        emb = self.embed(x)
        packed = nn.utils.rnn.pack_padded_sequence(emb, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, (h, _) = self.enc(packed)
        h = h[-1]
        return self.mu(h), self.logvar(h)

    def decode(self, z, x):
        dec_h = self.from_latent(z).unsqueeze(0)
        dec_c = torch.zeros_like(dec_h)
        dec_input = torch.cat([torch.full((x.size(0), 1), PAD_IDX, dtype=torch.long, device=x.device), x[:, :-1]], dim=1)
        dec_emb = self.embed(dec_input)
        dec_out, _ = self.dec(dec_emb, (dec_h, dec_c))
        return self.out(dec_out)

    def forward(self, x, lengths):
        mu, logvar = self.encode(x, lengths)
        std = torch.exp(0.5 * logvar)
        z = mu + std * torch.randn_like(std)
        return self.decode(z, x), mu, logvar

    @torch.no_grad()
    def recon_error(self, x, lengths):
        self.eval()
        logits, _, _ = self.forward(x, lengths)
        B, L, V = logits.shape
        ce = nn.functional.cross_entropy(logits.reshape(-1, V), x.reshape(-1), reduction="none", ignore_index=PAD_IDX).reshape(B, L)
        mask = (x != PAD_IDX).float()
        return ((ce * mask).sum(1) / mask.sum(1).clamp(min=1)).cpu().numpy()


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
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--max-len", type=int, default=400)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--beta", type=float, default=0.5)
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
    vocab_size = V + 1
    print(f"train {len(tr)} | V={V} vocab_size={vocab_size}")

    def to_idx(seq):
        return np.array([pin["vocab"].get(s, pin["unk_idx"]) + 1 for s in seq], dtype=np.int64)

    train_seqs = [to_idx(t["seq"]) for t in tr]
    val_b_seqs = [to_idx(t["seq"]) for t in val_b]
    val_a_seqs = [to_idx(t["seq"]) for t in val_a]

    Xtr, Ltr = pad_seqs(train_seqs, args.max_len)
    train_dl = DataLoader(TensorDataset(torch.tensor(Xtr), torch.tensor(Ltr)), batch_size=args.batch, shuffle=True)

    rng = np.random.default_rng(0)
    pb = rng.permutation(len(val_b_seqs)); hb = len(val_b_seqs) // 2
    pa = rng.permutation(len(val_a_seqs)); ha = len(val_a_seqs) // 2
    Xvb_v, Lvb_v = pad_seqs([val_b_seqs[i] for i in pb[:hb]], args.max_len)
    Xva_v, Lva_v = pad_seqs([val_a_seqs[i] for i in pa[:ha]], args.max_len)
    Xvb_t, Lvb_t = pad_seqs([val_b_seqs[i] for i in pb[hb:]], args.max_len)
    Xva_t, Lva_t = pad_seqs([val_a_seqs[i] for i in pa[ha:]], args.max_len)
    yv = np.array([0] * hb + [1] * ha)
    yt = np.array([0] * (len(val_b_seqs) - hb) + [1] * (len(val_a_seqs) - ha))

    model = LSTMVAE(vocab_size).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    print(f"params: {sum(p.numel() for p in model.parameters())}")

    best_auc, best_state, best_ep = 0.0, None, 0
    for ep in range(args.epochs):
        model.train()
        beta = args.beta * min(1.0, (ep + 1) / max(1, args.epochs // 2))
        total = 0.0
        for xb, lb in train_dl:
            xb, lb = xb.to(device), lb.to(device)
            logits, mu, logvar = model(xb, lb)
            B, L, Vv = logits.shape
            rec = nn.functional.cross_entropy(logits.reshape(-1, Vv), xb.reshape(-1), ignore_index=PAD_IDX)
            kl = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
            loss = rec + beta * kl
            opt.zero_grad(); loss.backward(); opt.step()
            total += loss.item()
        ev = model.recon_error(torch.tensor(Xvb_v).to(device), torch.tensor(Lvb_v).to(device))
        ea = model.recon_error(torch.tensor(Xva_v).to(device), torch.tensor(Lva_v).to(device))
        auc = float(roc_auc_score(yv, np.concatenate([ev, ea])))
        if auc > best_auc:
            best_auc, best_ep = auc, ep
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        if ep % 2 == 0 or ep == args.epochs - 1:
            print(f"  ep {ep:3d} loss {total/len(train_dl):.4f} beta {beta:.2f} valAUC {auc:.4f} best {best_auc:.4f}")

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    etb = model.recon_error(torch.tensor(Xvb_t).to(device), torch.tensor(Lvb_t).to(device))
    eta = model.recon_error(torch.tensor(Xva_t).to(device), torch.tensor(Lva_t).to(device))
    test_auc = float(roc_auc_score(yt, np.concatenate([etb, eta])))
    ev = model.recon_error(torch.tensor(Xvb_v).to(device), torch.tensor(Lvb_v).to(device))
    ea = model.recon_error(torch.tensor(Xva_v).to(device), torch.tensor(Lva_v).to(device))
    thr = float(np.percentile(ev, 99))
    print(f"\nbest ep {best_ep} valAUC {best_auc:.4f} testAUC {test_auc:.4f} thr99 {thr:.6f}")
    print(f"  benign val mean {ev.mean():.4f} | attack val mean {ea.mean():.4f} | flag benign {int((ev>thr).sum())}/{len(ev)} attack {int((ea>thr).sum())}/{len(ea)}")
    out = Path(__file__).resolve().parent / "host_lstm_vae.pt"
    torch.save({"model": model.state_dict(), "vocab": pin["vocab"], "V": V, "max_len": args.max_len,
                "val_auc": best_auc, "test_auc": test_auc, "threshold": thr}, out)
    print(f"saved -> {out.name}")


if __name__ == "__main__":
    main()
