"""
run_host_evasion_lstm.py -- Week 8: padding / timing against the sequence models
================================================================================
Role D: Adversarial Eval & Delivery (Person D - Avinash)

`run_host_evasion.py` covers the 128-D SAE (D1 option A), which misses the
original kill-chain, so evasion of it cannot be measured. This runner covers the
sequence models (D1 option B): LSTM AE (E98) and LSTM-VAE (E101).

METHOD RULE -- two conditions before any evasion claim
------------------------------------------------------
1. The ORIGINAL trace must be flagged (score > the checkpoint's threshold).
2. The SAME trace with only its labelled attack records removed must NOT be
   flagged. If the benign remainder is flagged too, the model is reacting to the
   background, not to the attack, and "the variant is still caught" says nothing
   about evasion.

No data is generated: the controls are the existing traces filtered on their own
`is_attack` label. The checkpoints and thresholds are Person B's, unchanged.

Seed 0 of each model is tracked in detection/. The four-seed checkpoints live on
the experiments branch; export them and pass the folders:
    python harness/run_host_evasion_lstm.py --ae-dir <dir> --vae-dir <dir>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "detection"))

from detection.exp_host_lstm_ae import (  # noqa: E402
    MOCK_TRACE_FILES, load_lstm_ae_ckpt, pad_seqs, score_seqs, tokens_to_ids)
from detection.exp_host_lstm_vae import load_lstm_vae_ckpt  # noqa: E402

RESULTS = REPO_ROOT / "harness" / "results"
SHORT = {"original_kill_chain": "original",
         "feature_padding_variant": "padding",
         "timing_morph_variant": "timing"}


def load_traces() -> dict[str, list[dict]]:
    """The three traces, plus each one with its labelled attack records removed."""
    out = {}
    for key, path in MOCK_TRACE_FILES.items():
        lines = Path(path).read_text(encoding="utf-8").splitlines()
        records = [json.loads(line) for line in lines if line.strip()]
        out[SHORT[key]] = records
        out[f"{SHORT[key]}_attack_removed"] = [r for r in records if not r.get("is_attack")]
    return out


def score_model(loader, paths: list[Path], traces: dict) -> dict:
    rows = []
    for path in paths:
        model, ckpt, device = loader(path, torch.device("cpu"))
        vocab, max_len = ckpt["vocab"], int(ckpt["max_len"])
        for name, records in traces.items():
            names = [str(r["syscall"]) for r in records]
            padded, lens = pad_seqs(
                [tokens_to_ids(names, vocab, int(ckpt["unk_idx"]))], max_len)
            score = float(score_seqs(model, padded, lens, device)[0])
            used = records[:max_len]
            rows.append({
                "seed": int(ckpt["seed"]), "trace": name, "score": score,
                "threshold": float(ckpt["threshold"]),
                "flagged": bool(score > float(ckpt["threshold"])),
                "records": len(records), "records_read": len(used),
                "attack_records": sum(bool(r.get("is_attack")) for r in records),
                "attack_records_read": sum(bool(r.get("is_attack")) for r in used),
                "unknown_syscall_share": float(np.mean(
                    [str(r["syscall"]) not in vocab for r in used])),
            })

    n = len(paths)
    flagged = {t: sum(r["flagged"] for r in rows if r["trace"] == t) for t in traces}
    if flagged["original"] < n:
        verdict = "NOT MEASURABLE: the original trace is not flagged in every seed"
    elif flagged["original_attack_removed"] > 0:
        verdict = ("NOT MEASURABLE: the trace is still flagged with the attack removed "
                   f"({flagged['original_attack_removed']}/{n} seeds), so the alarm is "
                   "not evidence of detecting the attack")
    else:
        verdict = (f"MEASURED: padding flagged {flagged['padding']}/{n}, "
                   f"timing flagged {flagged['timing']}/{n}")
    return {"n_seeds": n, "flagged": flagged, "verdict": verdict, "rows": rows}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--ae-dir", type=Path, help="folder of ckpt_seed*.pt for the LSTM AE")
    ap.add_argument("--vae-dir", type=Path, help="folder of ckpt_seed*.pt for the LSTM-VAE")
    args = ap.parse_args()

    def paths(folder: Path | None, tracked: str) -> list[Path]:
        if folder is None:
            return [REPO_ROOT / "detection" / tracked]
        found = sorted(folder.glob("ckpt_seed*.pt"))
        if not found:
            raise SystemExit(f"no ckpt_seed*.pt in {folder}")
        return found

    traces = load_traces()
    result = {
        "device": "cpu", "torch": torch.__version__,
        "models": {
            "LSTM AE (E98)": score_model(
                load_lstm_ae_ckpt, paths(args.ae_dir, "host_lstm_ae.pt"), traces),
            "LSTM-VAE (E101)": score_model(
                load_lstm_vae_ckpt, paths(args.vae_dir, "host_lstm_vae.pt"), traces),
        },
    }
    for name, m in result["models"].items():
        print(f"\n{name}  ({m['n_seeds']} seeds)")
        for t in traces:
            rs = [r for r in m["rows"] if r["trace"] == t]
            print(f"  {t:26s} score {np.mean([r['score'] for r in rs]):7.4f}  "
                  f"thr {np.mean([r['threshold'] for r in rs]):.4f}  "
                  f"flagged {m['flagged'][t]}/{m['n_seeds']}  "
                  f"attack records read {rs[0]['attack_records_read']}/{rs[0]['attack_records']}  "
                  f"unknown syscalls {rs[0]['unknown_syscall_share']:.0%}")
        print(f"  -> {m['verdict']}")

    out = RESULTS / "host_evasion_lstm.json"
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote {out.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
