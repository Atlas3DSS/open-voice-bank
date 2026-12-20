"""Portable safetensors rank-8 LoRA adapter engine for Qwen3-TTS.

Follows ai-toolkit style low-rank factor storage (lora_A, lora_B, alpha
metadata) so a complete personal Voice Bank weighs only ~1-16 MB on disk,
never mutates base Qwen3-TTS weights, and composes cleanly via QR-Stiefel
orthogonal pullback.
"""

from __future__ import annotations

import json
import pathlib
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .manifold_math import orthogonal_lora_subspace_pullback


def collect_target_modules(
    tts_model: Any,
    mode: str = "full_voice_bank",
    talker_last_n_layers: int = 4,
) -> List[Tuple[str, Any]]:
    """Select Qwen3-TTS linear modules for LoRA attachment.

    Modes:
      - full_voice_bank: adapts o_proj and down_proj on the last N talker
        layers plus code_predictor layers (codebooks 1..15). Compact talker
        scope prevents small-dataset (10-30 clip) EOS overfitting.
      - timbre_lock_clean_speech: freezes the fluent talker backbone and
        adapts only code_predictor layers (codebooks 1..15).

    Args:
        tts_model: Loaded Qwen3-TTS underlying PyTorch model with talker.
        mode: Training mode ('full_voice_bank' or 'timbre_lock_clean_speech').
        talker_last_n_layers: Number of trailing talker layers to adapt in
            full_voice_bank mode.

    Returns:
        List of (dotted_module_key, linear_module) tuples.

    Raises:
        ValueError: If mode is not recognized.
    """
    if mode not in ("full_voice_bank", "timbre_lock_clean_speech"):
        raise ValueError(f"Unsupported mode: {mode}")

    talker = tts_model.talker
    targets: List[Tuple[str, Any]] = []

    if mode == "full_voice_bank":
        all_layers = list(talker.model.layers)
        n_total = len(all_layers)
        start_idx = max(0, n_total - int(talker_last_n_layers))
        for idx in range(start_idx, n_total):
            lyr = all_layers[idx]
            for name, mod in (
                ("self_attn.o_proj", lyr.self_attn.o_proj),
                ("mlp.down_proj", lyr.mlp.down_proj),
            ):
                targets.append((f"talker.layers.{idx}.{name}", mod))

    # Always adapt code_predictor layers (fine timbre, breathiness, formants).
    cp = getattr(talker, "code_predictor", None)
    cp_model = getattr(cp, "model", None) if cp is not None else None
    cp_layers = (
        list(getattr(cp_model, "layers", [])) if cp_model is not None else []
    )
    for idx, lyr in enumerate(cp_layers):
        for name, mod in (
            ("self_attn.o_proj", lyr.self_attn.o_proj),
            ("mlp.down_proj", lyr.mlp.down_proj),
        ):
            targets.append((f"code_predictor.layers.{idx}.{name}", mod))

    return targets


def resolve_module_by_key(tts_model: Any, key: str) -> Optional[Any]:
    """Resolve a dotted adapter key back to a Linear module in Qwen3-TTS.

    Args:
        tts_model: Loaded Qwen3-TTS underlying PyTorch model.
        key: Dotted key such as 'talker.layers.24.self_attn.o_proj'.

    Returns:
        Resolved PyTorch module, or None if the key does not match.
    """
    parts = key.split(".")
    if len(parts) < 4:
        return None
    if parts[0] == "talker" and parts[1] == "layers":
        idx = int(parts[2])
        layers = tts_model.talker.model.layers
        if idx < 0 or idx >= len(layers):
            return None
        obj: Any = layers[idx]
        for attr in parts[3:]:
            obj = getattr(obj, attr, None)
            if obj is None:
                return None
        return obj
    if parts[0] == "code_predictor" and parts[1] == "layers":
        idx = int(parts[2])
        layers = tts_model.talker.code_predictor.model.layers
        if idx < 0 or idx >= len(layers):
            return None
        obj = layers[idx]
        for attr in parts[3:]:
            obj = getattr(obj, attr, None)
            if obj is None:
                return None
        return obj
    return None


def save_lora_factors(
    path: pathlib.Path,
    factors: Dict[str, Tuple[np.ndarray, np.ndarray]],
    rank: int,
    alpha: float,
    metadata: Optional[Dict[str, Any]] = None,
) -> pathlib.Path:
    """Save LoRA (A, B) factor matrices as portable .safetensors or .npz.

    Falls back to uncompressed .npz when safetensors is not installed on a
    minimal CPU host.

    Args:
        path: Desired output file path (.safetensors or .npz).
        factors: Mapping from module key to (lora_A, lora_B) NumPy arrays.
        rank: LoRA rank r.
        alpha: LoRA scaling alpha.
        metadata: Optional extra metadata dictionary stored as strings.

    Returns:
        Actual file path written (may have .npz suffix on fallback).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "schema_version": "ovb_lora_v1",
        "rank": str(int(rank)),
        "alpha": str(float(alpha)),
    }
    if metadata:
        for k, v in metadata.items():
            meta[str(k)] = json.dumps(v) if not isinstance(v, str) else v

    tensors: Dict[str, np.ndarray] = {}
    for key, (mat_a, mat_b) in factors.items():
        tensors[f"{key}.lora_A"] = np.asarray(mat_a, dtype=np.float32)
        tensors[f"{key}.lora_B"] = np.asarray(mat_b, dtype=np.float32)

    if path.suffix.lower() == ".safetensors":
        try:
            from safetensors.numpy import save_file as st_save_file

            st_save_file(tensors, str(path), metadata=meta)
            return path
        except ImportError:
            # Pure-NumPy fallback when safetensors is absent on CPU hosts.
            alt = path.with_suffix(".npz")
            np.savez(alt, __meta__=np.array([json.dumps(meta)]), **tensors)
            return alt
    np.savez(path, __meta__=np.array([json.dumps(meta)]), **tensors)
    return path


def load_lora_factors(
    path: pathlib.Path,
) -> Tuple[Dict[str, Tuple[np.ndarray, np.ndarray]], Dict[str, Any]]:
    """Load LoRA (A, B) factors and metadata from .safetensors or .npz.

    Args:
        path: Path to a saved .safetensors or .npz adapter file.

    Returns:
        Tuple of (factors_dict, metadata_dict) where factors_dict maps module
        keys to (lora_A, lora_B) float32 NumPy arrays.

    Raises:
        OSError: If the adapter file cannot be opened.
    """
    tensors: Dict[str, np.ndarray] = {}
    meta: Dict[str, Any] = {}
    if path.suffix.lower() == ".safetensors":
        from safetensors import safe_open

        with safe_open(str(path), framework="numpy", device="cpu") as f:
            meta = dict(f.metadata() or {})
            for k in f.keys():
                tensors[k] = f.get_tensor(k)
    else:
        with np.load(path, allow_pickle=False) as z:
            if "__meta__" in z:
                meta = json.loads(str(z["__meta__"][0]))
            for k in z.files:
                if k != "__meta__":
                    tensors[k] = z[k]

    grouped: Dict[str, Dict[str, np.ndarray]] = {}
    for k, arr in tensors.items():
        if k.endswith(".lora_A"):
            base = k[: -len(".lora_A")]
            grouped.setdefault(base, {})["A"] = np.asarray(
                arr, dtype=np.float32
            )
        elif k.endswith(".lora_B"):
            base = k[: -len(".lora_B")]
            grouped.setdefault(base, {})["B"] = np.asarray(
                arr, dtype=np.float32
            )

    factors: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for base, pair in grouped.items():
        if "A" in pair and "B" in pair:
            factors[base] = (pair["A"], pair["B"])
    return factors, meta


def factors_to_dense_deltas(
    factors: Dict[str, Tuple[np.ndarray, np.ndarray]],
    rank: int,
    alpha: float,
) -> Dict[str, np.ndarray]:
    """Expand low-rank (A, B) LoRA factors into scaled dense weight deltas.

    Args:
        factors: Mapping from module key to (lora_A, lora_B) arrays.
        rank: LoRA rank r used in scaling factor alpha / r.
        alpha: LoRA scaling alpha.

    Returns:
        Mapping from module key to float32 dense delta matrix (B @ A) * scale.
    """
    scale = float(alpha) / max(float(rank), 1.0)
    return {
        k: ((mat_b @ mat_a) * scale).astype(np.float32)
        for k, (mat_a, mat_b) in factors.items()
    }


def compose_orthogonal_loras(
    primary_deltas: Dict[str, np.ndarray],
    secondary_deltas: Dict[str, np.ndarray],
    secondary_scale: float = 1.0,
) -> Tuple[Dict[str, np.ndarray], Dict[str, float]]:
    """Compose two LoRA delta dicts with zero row-space interference.

    Shared layers project secondary_deltas orthogonal to primary_deltas via
    orthogonal_lora_subspace_pullback before summation.

    Args:
        primary_deltas: Primary dense weight deltas by module key.
        secondary_deltas: Secondary dense weight deltas by module key.
        secondary_scale: Scalar weight applied to projected secondary deltas.

    Returns:
        Tuple of (composed_deltas, diagnostics) with max_subspace_leak_fro
        and n_layers.
    """
    out: Dict[str, np.ndarray] = {}
    max_leak = 0.0
    all_keys = sorted(
        set(primary_deltas.keys()) | set(secondary_deltas.keys())
    )
    for k in all_keys:
        if k in primary_deltas and k in secondary_deltas:
            b_orth, diag = orthogonal_lora_subspace_pullback(
                primary_deltas[k], secondary_deltas[k]
            )
            max_leak = max(max_leak, float(diag["subspace_leak_fro"]))
            out[k] = (
                primary_deltas[k] + float(secondary_scale) * b_orth
            ).astype(np.float32)
        elif k in primary_deltas:
            out[k] = primary_deltas[k].astype(np.float32)
        else:
            out[k] = (float(secondary_scale) * secondary_deltas[k]).astype(
                np.float32
            )
    return out, {
        "max_subspace_leak_fro": float(f"{max_leak:.3e}"),
        "n_layers": len(out),
    }


class ScopedDeltaPatch:
    """Context manager that temporarily adds LoRA deltas to base weights.

    Exact original weight tensors are cloned on entry and restored on exit so
    base model weights remain unmutated across calls.

    Attributes:
        tts_model: Target Qwen3-TTS model instance.
        deltas: Mapping of dotted module keys to dense NumPy weight deltas.
        scale: Scalar multiplier applied to each delta on entry.
    """

    def __init__(
        self,
        tts_model: Any,
        deltas: Dict[str, np.ndarray],
        scale: float = 1.0,
    ) -> None:
        """Initialize the non-destructive delta patch context manager.

        Args:
            tts_model: Target Qwen3-TTS model instance.
            deltas: Mapping from dotted module keys to dense NumPy deltas.
            scale: Scalar multiplier for the applied weight deltas.
        """
        self.tts_model = tts_model
        self.deltas = deltas
        self.scale = float(scale)
        self._saved: List[Tuple[Any, Any]] = []

    def __enter__(self) -> "ScopedDeltaPatch":
        """Apply scaled weight deltas to resolved modules and cache originals.

        Returns:
            This ScopedDeltaPatch context manager instance.
        """
        import torch

        self._saved = []
        for key, dw_np in self.deltas.items():
            mod = resolve_module_by_key(self.tts_model, key)
            if mod is None:
                continue
            orig = mod.weight.data.clone()
            self._saved.append((mod, orig))
            dw = (
                torch.tensor(
                    dw_np,
                    device=mod.weight.device,
                    dtype=mod.weight.dtype,
                )
                * self.scale
            )
            mod.weight.data.add_(dw)
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        """Restore exact original weight tensors on context exit.

        Args:
            exc_type: Exception type if raised inside the context.
            exc: Exception instance if raised inside the context.
            tb: Traceback if raised inside the context.
        """
        for mod, orig in self._saved:
            mod.weight.data.copy_(orig)
        self._saved = []
