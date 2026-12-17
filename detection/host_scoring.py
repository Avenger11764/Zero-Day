"""Callable 128-D host SAE scoring seam (Person B -> Person D).

Implements item 4 of ``docs/REQUEST_TO_PERSON_B.md``:

    score_host_vector(vector_128d) ->
        {"anomaly_score": float, "threshold": float, "flagged": bool}

The seam loads the canonical 128-D host SAE checkpoint
(``detection/host_autoencoder_128d.pt``) and scores feature vectors produced by
Person A's ``HostFeatureExtractor`` (with the training-time vocabulary pinned
in the checkpoint).  It refuses checkpoints that lack the calibrated threshold,
scaler, or 128-D model rather than inventing a cutoff.

Threshold convention is strict ``score > threshold``, matching
``detection/train_host_128d.py`` and ``harness/run_host_evasion.py``.

Scope: the canonical E96 SAE is an honest clean-gate negative (E104 failed; not
promoted to production).  This seam unblocks Person D's evaluation/delivery on
that reference checkpoint; it is not a production promotion.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

try:
    from detection.host_ae import HostAutoencoder, HostScaler
except ImportError:  # when detection/ itself is on sys.path
    from host_ae import HostAutoencoder, HostScaler

DEFAULT_CHECKPOINT = Path(__file__).resolve().parent / "host_autoencoder_128d.pt"


def _validate_metadata(ckpt: object, path: Path) -> tuple[float, int]:
    if not isinstance(ckpt, dict):
        raise ValueError(f"Host checkpoint {path} is not a state/metadata dict")
    if ckpt.get("n_dim") != 128:
        raise ValueError(
            f"Host checkpoint {path} has n_dim={ckpt.get('n_dim')!r}; "
            "score_host_vector requires a 128-D checkpoint"
        )
    threshold = ckpt.get("threshold")
    if (
        not isinstance(threshold, (int, float))
        or isinstance(threshold, bool)
        or not np.isfinite(threshold)
        or threshold <= 0
    ):
        raise ValueError(
            f"Host checkpoint {path} lacks a calibrated positive 'threshold'"
        )
    if "model" not in ckpt or "scaler" not in ckpt:
        raise ValueError(
            f"Host checkpoint {path} must contain both 'model' and 'scaler'"
        )
    return float(threshold), int(ckpt.get("bottleneck", 8))


@lru_cache(maxsize=4)
def _load_bundle(
    path_str: str, mtime_ns: int, device_str: str
) -> tuple[HostAutoencoder, HostScaler, float]:
    path = Path(path_str)
    # mtime_ns is part of the cache key so a regenerated checkpoint reloads.
    del mtime_ns
    device = torch.device(device_str)
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    threshold, bottleneck = _validate_metadata(ckpt, path)

    model = HostAutoencoder(input_dim=128, bottleneck=bottleneck).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    scaler = HostScaler(log=True)
    scaler.load_state_dict(ckpt["scaler"])
    return model, scaler, threshold


def score_host_vector(
    vector_128d: np.ndarray,
    checkpoint_path: str | Path | None = None,
) -> dict:
    """Score one 128-D HostFeatureVector against the canonical 128-D SAE.

    Args:
        vector_128d: Finite array-like of shape ``(128,)`` in the frozen
            ``schemas/host_feature_vector.json`` layout.  If extracted from
            syscalls, use the checkpoint's ``vocab``/``bigram_vocab`` in
            ``HostFeatureExtractor`` so n-gram dimensions align.
        checkpoint_path: Optional alternative 128-D checkpoint path.

    Returns:
        ``{"anomaly_score": float, "threshold": float, "flagged": bool}``
        where ``flagged`` is strict ``anomaly_score > threshold``.

    Raises:
        ValueError: Non-128/non-finite vector, or checkpoint missing 128-D /
            threshold / model / scaler metadata.
        FileNotFoundError: Checkpoint path does not exist.
    """
    path = Path(checkpoint_path) if checkpoint_path is not None else DEFAULT_CHECKPOINT
    if not path.exists():
        raise FileNotFoundError(f"Host checkpoint not found: {path}")

    arr = np.asarray(vector_128d, dtype=np.float32)
    if arr.ndim != 1 or arr.shape[0] != 128:
        raise ValueError(
            f"score_host_vector expects shape (128,), got {tuple(arr.shape)}"
        )
    if not np.isfinite(arr).all():
        raise ValueError("vector_128d contains NaN or Inf values")

    device_str = "cuda" if torch.cuda.is_available() else "cpu"
    model, scaler, threshold = _load_bundle(
        str(path.resolve()), path.stat().st_mtime_ns, device_str
    )

    tensor_vec = torch.tensor(arr, dtype=torch.float32).unsqueeze(0).to(device_str)
    with torch.no_grad():
        norm_vec = scaler.transform(tensor_vec)
        score = float(model.anomaly_score(norm_vec).cpu().numpy()[0])

    return {
        "anomaly_score": score,
        "threshold": threshold,
        "flagged": bool(score > threshold),
    }
