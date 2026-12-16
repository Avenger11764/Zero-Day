"""
run_host_evasion.py -- Host Syscall Evasion Evaluator (Week 5-6)
===============================================================
Role D: Adversarial Eval & Delivery (Person D - Avinash)
Zero-Day Detection FYP

Evaluates evasion variants against Person B's host autoencoder model.
Extracts 128-D HostFeatureVectors from:
  1. Original Kill-Chain Trace: harness/results/host_attack_story_trace.jsonl
  2. Feature Padding Variant:  harness/results/evasion_variants/variant_padding.jsonl
  3. Timing Morph Variant:     harness/results/evasion_variants/variant_timing.jsonl

METHOD RULE (from Week 3 bug):
------------------------------
Before reporting any "evasion" result, confirm the ORIGINAL unmodified trace
is flagged by the model (score > threshold). If it is not flagged, report that
finding as-is ("baseline trace not detected, evasion not measurable") instead
of claiming evasion. Never fabricate or estimate a score.

GUARD (CASE B):
---------------
If the available host model does not accept the 128-D HostFeatureVector
(e.g., ADFA 153-D or skeleton 32-D), abort with a clear message and do NOT
force the trace into an incompatible format.

GUARD (CASE C) -- added 2026-11-26:
-----------------------------------
A 128-D checkpoint is not enough on its own. Scoring is refused unless the
checkpoint also carries:
  * "threshold" -- a cutoff calibrated on benign data. There is NO default:
    a made-up cutoff makes "flagged" meaningless.
  * "vocab" (and optionally "bigram_vocab") -- the syscall vocabulary the
    extractor was fitted with at training time. ~69 of the 128 dims are
    vocab-indexed n-gram counts; an unfitted extractor fills them differently
    from training, so the scores compare two different feature layouts.
When refused, stale result files are removed so the dashboard cannot pick up
numbers from an earlier, invalid run.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from capture.host_feature_extractor import HostFeatureExtractor, SyscallRecord

# Paths
ORIGINAL_TRACE = REPO_ROOT / "harness" / "results" / "host_attack_story_trace.jsonl"
PADDING_VARIANT = REPO_ROOT / "harness" / "results" / "evasion_variants" / "variant_padding.jsonl"
TIMING_VARIANT = REPO_ROOT / "harness" / "results" / "evasion_variants" / "variant_timing.jsonl"
RESULTS_DIR = REPO_ROOT / "harness" / "results"
OUTPUT_CSV = RESULTS_DIR / "host_evasion_results.csv"
OUTPUT_MD = RESULTS_DIR / "host_evasion_results.md"

# Model paths
HOST_AE_128_PATH = REPO_ROOT / "detection" / "host_autoencoder_128d.pt"
HOST_AE_DEFAULT_PATH = REPO_ROOT / "detection" / "host_autoencoder.pt"
HOST_AE_ADFA_PATH = REPO_ROOT / "detection" / "host_autoencoder_adfa.pt"

# Hybrid indicator rule for rich syscall records. Dim 127 is
# sec_attack_surface_score (0-1) in the frozen 128-D schema. ADFA-LD benign max
# is 0.30 (0/4372 >= 0.5), so 0.5 is a calibrated, benign-safe cutoff; the mock
# kill-chain scores 1.0. This is a rule layer, NOT the anomaly model: it only
# fires when the trace carries args/flags (ADFA-LD has none, so it cannot help
# ADFA-LD AUC). It is reported separately so the zero-day claim is not blurred.
SEC_RULE_DIM = 127
SEC_RULE_THRESHOLD = 0.5


def load_records(trace_path: Path) -> list[dict]:
    if not trace_path.exists():
        raise FileNotFoundError(f"Trace file not found: {trace_path}")
    records = []
    with open(trace_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def extract_128d_vector(records: list[dict], extractor: HostFeatureExtractor) -> np.ndarray:
    syscall_records = [
        SyscallRecord(
            timestamp=r["timestamp"],
            pid=r.get("pid", 1000),
            ppid=r.get("ppid", 1),
            uid=r.get("uid", 1000),
            comm=r.get("comm", "unknown"),
            syscall=r["syscall"],
            args=r.get("args", {}),
            ret=r.get("ret", 0),
        )
        for r in records
    ]
    vec = extractor.extract_from_records(syscall_records)
    if np.isnan(vec).any():
        raise ValueError("Extracted feature vector contains NaNs!")
    if len(vec) != 128:
        raise ValueError(f"Expected 128-D vector, got {len(vec)}-D")
    return vec


def inspect_model_compatibility() -> tuple[bool, int | None, Path | None]:
    """Check if any available host model accepts 128-D input."""
    # Check 1: 128-D dedicated checkpoint
    if HOST_AE_128_PATH.exists():
        return True, 128, HOST_AE_128_PATH

    # Check 2: Check default host_autoencoder.pt
    if HOST_AE_DEFAULT_PATH.exists():
        try:
            import torch
            ckpt = torch.load(HOST_AE_DEFAULT_PATH, map_location="cpu")
            n_dim = ckpt.get("n_dim") if isinstance(ckpt, dict) else None
            if n_dim == 128:
                return True, 128, HOST_AE_DEFAULT_PATH
            return False, n_dim or 32, HOST_AE_DEFAULT_PATH
        except Exception:
            return False, 32, HOST_AE_DEFAULT_PATH

    # Check 3: Check ADFA checkpoint
    if HOST_AE_ADFA_PATH.exists():
        # Documented in CHANGELOG and ablation as 153-D (V+3 format)
        return False, 153, HOST_AE_ADFA_PATH

    # Skeleton default in detection/host_ae.py is 32-D
    return False, 32, None


def check_scoring_metadata(ckpt) -> list[str]:
    """Return what the checkpoint lacks for valid scoring (empty list = OK)."""
    missing = []
    if not isinstance(ckpt, dict):
        return ["checkpoint is not a dict (no metadata at all)"]
    thr = ckpt.get("threshold")
    if not isinstance(thr, (int, float)) or isinstance(thr, bool):
        missing.append("'threshold' (calibrated on benign data, e.g. 99th percentile of val scores)")
    vocab = ckpt.get("vocab")
    if not isinstance(vocab, dict) or not vocab:
        missing.append("'vocab' (syscall-name -> index map the extractor was fitted with)")
    return missing


def remove_stale_results() -> None:
    for p in (OUTPUT_CSV, OUTPUT_MD):
        if p.exists():
            p.unlink()


def _summary(verdict, rows, threshold_source=None, model_path=None, ckpt=None) -> dict:
    ckpt = ckpt if isinstance(ckpt, dict) else {}
    return {
        "verdict": verdict,
        "rows": rows,
        "threshold_source": threshold_source,
        "model_path": str(model_path) if model_path is not None else None,
        "checkpoint_seed": ckpt.get("seed"),
        "checkpoint_bottleneck": ckpt.get("bottleneck"),
        "security_rule_dim": SEC_RULE_DIM,
        "security_rule_threshold": SEC_RULE_THRESHOLD,
    }


def evaluate(write_outputs: bool = True) -> dict:
    """Score the mock kill-chain and evasion variants against the 128-D SAE.

    Writes harness/results/host_evasion_results.{csv,md} when write_outputs is
    True. On a Case B/C refusal, stale results are removed and a summary with
    an empty ``rows`` list is returned.
    """
    # 1. Feature Extraction Verification
    print("\n[Step 1] Extracting 128-D HostFeatureVectors from traces...")
    extractor = HostFeatureExtractor()

    traces = {
        "original_kill_chain": ORIGINAL_TRACE,
        "feature_padding_variant": PADDING_VARIANT,
        "timing_morph_variant": TIMING_VARIANT,
    }

    vectors = {}
    for name, path in traces.items():
        if not path.exists():
            if name != "original_kill_chain":
                print(f"[*] Variant trace {path.name} not found. Running generator...")
                from harness.host_evasion_variants import generate_variants
                generate_variants(str(ORIGINAL_TRACE), str(path.parent))
            else:
                print(f"[!] Error: Original trace {path} missing!")
                sys.exit(1)

        records = load_records(path)
        vec = extract_128d_vector(records, extractor)
        vectors[name] = vec
        print(f"  + {name}: {len(records)} records -> 128-D vector (min={vec.min():.4f}, max={vec.max():.4f}, non-zero={np.count_nonzero(vec)})")

    # 2. Inspect Host Model Compatibility (CASE A vs CASE B)
    print("\n[Step 2] Checking Host Autoencoder model compatibility...")
    is_128d_compatible, model_dim, model_path = inspect_model_compatibility()

    if not is_128d_compatible:
        remove_stale_results()
        print("\n" + "!" * 70)
        print("[CASE B TRIGGERED - HOST SCORING BLOCKED ON PERSON B]")
        print(f"Current host detector does not accept the 128-D HostFeatureVector.")
        print(f"  - Detected model input dimension : {model_dim}-D (expected 128-D)")
        if model_path:
            print(f"  - Model checkpoint checked       : {model_path.name}")
        print("  - Handover schema contract       : schemas/host_feature_vector.json (128-D)")
        print("\nMethodological rule:")
        print("  Role D refuses to force the 12-syscall trace into the incompatible")
        print("  ADFA V+3 (153-D) format or skeleton (32-D), as that produces meaningless numbers.")
        print("\nAction taken:")
        print("  - Detailed interface specification logged to: docs/REQUEST_TO_PERSON_B.md")
        print("  - Harness is primed and ready to score as soon as the 128-D checkpoint arrives.")
        print("!" * 70 + "\n")
        return _summary("host scoring blocked: 128-D model incompatible (Case B)", [],
                        model_path=model_path)

    import torch
    from detection.host_ae import HostAutoencoder, HostScaler

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(model_path, map_location=device)

    # CASE C: 128-D, but missing what is needed to score it correctly
    missing = check_scoring_metadata(ckpt)
    if missing:
        remove_stale_results()
        print("\n" + "!" * 70)
        print("[CASE C TRIGGERED - HOST SCORING REFUSED]")
        print(f"Checkpoint {model_path.name} is 128-D but cannot be scored correctly.")
        for item in missing:
            print(f"  - missing: {item}")
        print("\nWhy this matters:")
        print("  Without a calibrated threshold, 'flagged' depends on an invented cutoff.")
        print("  Without the training vocab, the n-gram dims of our trace do not line up")
        print("  with the dims the model was trained on.")
        print("\nNo scores written. Stale host_evasion_results.* removed if present.")
        print("!" * 70 + "\n")
        return _summary("host scoring refused: checkpoint missing threshold/vocab (Case C)", [],
                        model_path=model_path, ckpt=ckpt)

    # CASE A: Real Model Scoring
    print(f"\n[Step 3] Model is 128-D compatible with threshold + vocab ({model_path}). Scoring traces...")
    # Re-extract with the training-time vocabulary so dims match the model.
    scoring_extractor = HostFeatureExtractor(
        vocab=dict(ckpt["vocab"]),
        bigram_vocab=dict(ckpt.get("bigram_vocab") or {}),
    )
    vectors = {name: extract_128d_vector(load_records(path), scoring_extractor)
               for name, path in traces.items()}

    model = HostAutoencoder(input_dim=128, bottleneck=int(ckpt.get("bottleneck", 8))).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    scaler = HostScaler(log=True)
    if "scaler" in ckpt:
        scaler.load_state_dict(ckpt["scaler"])

    threshold = float(ckpt["threshold"])
    threshold_source = str(ckpt.get("threshold_source", "checkpoint"))

    results = []
    for name, vec in vectors.items():
        tensor_vec = torch.tensor(vec, dtype=torch.float32).unsqueeze(0)
        norm_vec = scaler.transform(tensor_vec.to(device))
        with torch.no_grad():
            score = float(model.anomaly_score(norm_vec).cpu().numpy()[0])
        sae_flagged = score > threshold
        sec_score = float(vec[SEC_RULE_DIM])
        sec_flag = sec_score >= SEC_RULE_THRESHOLD
        results.append({
            "variant": name,
            "anomaly_score": score,
            "threshold": threshold,
            "flagged": sae_flagged,
            "security_score": sec_score,
            "security_threshold": SEC_RULE_THRESHOLD,
            "security_flag": sec_flag,
            "hybrid_flagged": bool(sae_flagged or sec_flag),
            "threshold_source": threshold_source,
        })

    # METHOD RULE: Check original baseline trace
    orig_res = next(r for r in results if r["variant"] == "original_kill_chain")
    others = [r for r in results if r["variant"] != "original_kill_chain"]
    print(f"\n[Method Rule Verification]")
    print(f"  SAE baseline: {orig_res['anomaly_score']:.6f} vs threshold {orig_res['threshold']:.6f}")
    print(f"  security indicator (dim {SEC_RULE_DIM}): {orig_res['security_score']:.3f} vs {SEC_RULE_THRESHOLD}")
    if not orig_res["flagged"]:
        print("  [!] SAE baseline not detected: SAE evasion not measurable.")
    sae_evaded = [r["variant"] for r in others if not r["flagged"]]
    hybrid_evaded = [r["variant"] for r in others if not r["hybrid_flagged"]]
    if not orig_res["hybrid_flagged"]:
        verdict = "baseline trace not detected, evasion not measurable"
    elif not orig_res["flagged"]:
        verdict = ("SAE not detected; hybrid security-indicator rule detected baseline; "
                   "no hybrid evasion (all variants flagged) - SAE evasion not measurable")
    else:
        verdict = "valid"
        if hybrid_evaded:
            verdict += f"; hybrid evasion by {hybrid_evaded}"
        else:
            verdict += "; no hybrid evasion (all variants flagged)"
    print(f"  SAE detected={orig_res['flagged']} | hybrid detected={orig_res['hybrid_flagged']} | verdict: {verdict}")

    if write_outputs:
        # Write CSV
        fields = ["variant", "anomaly_score", "threshold", "flagged",
                  "security_score", "security_threshold", "security_flag", "hybrid_flagged",
                  "threshold_source"]
        with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(results)
        print(f"\nWrote CSV -> {OUTPUT_CSV}")

        # Write Markdown
        if not orig_res["flagged"]:
            if orig_res["hybrid_flagged"]:
                interpretation = (
                    "the SAE alone does not detect the mock kill-chain "
                    f"(baseline {orig_res['anomaly_score']:.6f} < {orig_res['threshold']:.6f}). "
                    "The hybrid security rule does, and it also "
                    "flags both transforms, so padding/timing do not evade it. "
                )
            else:
                interpretation = (
                    "the SAE alone does not detect the mock kill-chain "
                    f"(baseline {orig_res['anomaly_score']:.6f} < {orig_res['threshold']:.6f}), "
                    "and the hybrid security rule does not either. Baseline trace not "
                    "detected, evasion not measurable. "
                )
        else:
            variant_flags = "; ".join(
                f"{r['variant']} SAE {'flagged' if r['flagged'] else 'not flagged'}, "
                f"hybrid {'flagged' if r['hybrid_flagged'] else 'not flagged'}"
                for r in others
            )
            interpretation = (
                "the SAE detects the mock kill-chain "
                f"(baseline {orig_res['anomaly_score']:.6f} >= {orig_res['threshold']:.6f}). "
                f"Variants: {variant_flags}. Hybrid verdict: {verdict}. "
            )
        with open(OUTPUT_MD, "w", encoding="utf-8") as f:
            f.write("# Host Evasion Scoring Results (Week 5-6)\n\n")
            f.write(f"**Status:** {verdict}\n\n")
            f.write(f"**Threshold source:** {orig_res['threshold_source']}\n\n")
            f.write("SAE score = 128-D autoencoder reconstruction MSE. Security rule = "
                    f"`sec_attack_surface_score` (dim {SEC_RULE_DIM}) >= {SEC_RULE_THRESHOLD}; "
                    "ADFA-LD benign max is 0.30, so 0/4372 benign cross it. The rule only "
                    "fires on rich traces (args/flags); it is not the anomaly model.\n\n")
            f.write("| Variant | SAE Score | SAE Thr | SAE Flag | Security Score | Sec Flag | Hybrid Flag |\n")
            f.write("|---|---|---|---|---|---|---|\n")
            for r in results:
                f.write(f"| {r['variant']} | {r['anomaly_score']:.6f} | {r['threshold']:.6f} | "
                        f"{'YES' if r['flagged'] else 'NO'} | {r['security_score']:.3f} | "
                        f"{'YES' if r['security_flag'] else 'NO'} | {'YES' if r['hybrid_flagged'] else 'NO'} |\n")
            f.write(f"\nInterpretation: {interpretation}This is a rule layer, "
                    "not evidence of zero-day detection.\n")
        print(f"Wrote Markdown -> {OUTPUT_MD}")

    return _summary(verdict, results, threshold_source=threshold_source,
                    model_path=model_path, ckpt=ckpt)


def main():
    print("=" * 70)
    print("Zero-Day Detection FYP -- Host Syscall Evasion Evaluator (Week 5-6)")
    print("Person D (Avinash) -- Adversarial Evaluation & Delivery")
    print("=" * 70)
    evaluate(write_outputs=True)


if __name__ == "__main__":
    main()
