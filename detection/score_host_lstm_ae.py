"""Score the mock kill-chain + evasion variants with the LSTM AE.

Loads the canonical checkpoint written by detection/exp_host_lstm_ae.py,
rebuilds the model from checkpoint metadata (vocab_size = V + 1 with PAD),
and maps mock SyscallRecord `syscall` NAMES through the checkpoint vocab.

Usage:
    python detection/score_host_lstm_ae.py
    python detection/score_host_lstm_ae.py --ckpt experiments/E98_host_lstm_ae/ckpt_seed0.pt
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from detection.exp_host_lstm_ae import (  # noqa: E402
    MAX_LEN,
    MOCK_TRACE_FILES,
    ckpt_vocab_size,
    load_lstm_ae_ckpt,
    score_trace_file,
)

REPO = Path(__file__).resolve().parent.parent
PAD_V = REPO / "harness" / "results" / "evasion_variants" / "variant_padding.jsonl"
CKPT = REPO / "detection" / "host_lstm_ae.pt"


def main():
    ap = argparse.ArgumentParser(description="Score mock traces with the host LSTM AE.")
    ap.add_argument("--ckpt", default=str(CKPT),
                    help="Checkpoint written by detection/exp_host_lstm_ae.py")
    args = ap.parse_args()

    ckpt_path = Path(args.ckpt)
    if not ckpt_path.exists():
        print(f"[!] checkpoint missing: {ckpt_path}")
        print("    train one first: python detection/exp_host_lstm_ae.py --seeds 0 1 2 3")
        return 1

    model, ckpt, device = load_lstm_ae_ckpt(ckpt_path)
    vocab = ckpt["vocab"]
    unk_idx = int(ckpt.get("unk_idx", 0))
    max_len = int(ckpt.get("max_len", MAX_LEN))
    threshold = float(ckpt["threshold"])
    vocab_size = ckpt_vocab_size(ckpt)
    val_auc = ckpt.get("val_auc")
    test_auc = ckpt.get("test_auc")

    print(f"model loaded: {ckpt_path}")
    print(f"  V={int(ckpt['V'])} vocab_size={vocab_size} unk_idx={unk_idx} "
          f"max_len={max_len} device={device}")
    if val_auc is not None and test_auc is not None:
        print(f"  val AUC={float(val_auc):.4f} test AUC={float(test_auc):.4f}")
    print(f"  threshold={threshold:.6f} ({ckpt.get('threshold_source', 'n/a')})")
    if vocab and not all(isinstance(k, str) for k in vocab):
        print("  [!] legacy checkpoint: vocab keys are syscall numbers, not names.")
        print("      Mock tokens will all fall back to UNK; retrain with "
              "detection/exp_host_lstm_ae.py for meaningful scores.")

    if not PAD_V.exists():
        from harness.host_evasion_variants import generate_variants
        generate_variants(str(MOCK_TRACE_FILES["original_kill_chain"]), str(PAD_V.parent))

    for name, path in MOCK_TRACE_FILES.items():
        if not Path(path).exists():
            print(f"  [!] {name}: file missing, skipping")
            continue
        score, n_records, n_used = score_trace_file(
            model, vocab, unk_idx, max_len, device, path)
        flagged = score > threshold
        print(f"  {name}: score={score:.6f} threshold={threshold:.6f} "
              f"flagged={'YES' if flagged else 'NO'} "
              f"({n_records} records, {n_used} used)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
