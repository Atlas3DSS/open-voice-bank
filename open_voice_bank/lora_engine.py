"""Portable safetensors rank-8 LoRA adapter engine for Qwen3-TTS talker and code_predictor.

Follows ai-toolkit style low-rank factor storage (lora_A, lora_B, alpha metadata) so
a complete personal Voice Bank weighs only ~4-16 MB on disk, never mutates base
Qwen3-TTS weights, and composes cleanly via QR-Stiefel orthogonal pullback.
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
      - full_voice_bank: adapts o_proj + down_proj on the last N talker layers
        AND code_predictor layers (fine vocal timbre / formants across codebooks 1..15).
        Keeping talker adaptation compact prevents small-dataset (10-30 clip) EOS overfitting.
      - timbre_lock_clean_speech: freezes the fluent talker articulation backbone
        completely and adapts ONLY the code_predictor (timbre/formant residual
        codebooks 1..15), preserving vocal identity without cloning fluency errors.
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

    # Always adapt code_predictor layers (fine timbre, breathiness, vocal formants)
    cp = getattr(talker, "code_predictor", None)
    cp_model = getattr(cp, "model", None) if cp is not None else None
    cp_layers = list(getattr(cp_model, "layers", [])) if cp_model is not None else []
    for idx, lyr in enumerate(cp_layers):
        for name, mod in (
            ("self_attn.o_proj", lyr.self_attn.o_proj),
            ("mlp.down_proj", lyr.mlp.down_proj),
        ):
            targets.append((f"code_predictor.layers.{idx}.{name}", mod))

    return targets


def resolve_module_by_key(tts_model: Any, key: str) -> Optional[Any]:
    """Resolve a dotted adapter key back to a PyTorch Linear module inside Qwen3-TTS."""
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
    """Save LoRA (A, B) factor matrices as portable .safetensors (with .npz CPU fallback)."""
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
    for key, (A, B) in factors.items():
        tensors[f"{key}.lora_A"] = np.asarray(A, dtype=np.float32)
        tensors[f"{key}.lora_B"] = np.asarray(B, dtype=np.float32)

    if path.suffix.lower() == ".safetensors":
        try:
            from safetensors.numpy import save_file as st_save_file

            st_save_file(tensors, str(path), metadata=meta)
            return path
        except ImportError:
            # Pure-NumPy fallback when safetensors is not installed (e.g. minimal CPU host)
            alt = path.with_suffix(".npz")
            np.savez(alt, __meta__=np.array([json.dumps(meta)]), **tensors)
            return alt
    np.savez(path, __meta__=np.array([json.dumps(meta)]), **tensors)
    return path


def load_lora_factors(path: pathlib.Path) -> Tuple[Dict[str, Tuple[np.ndarray, np.ndarray]], Dict[str, Any]]:
    """Load LoRA (A, B) factors and metadata from .safetensors or .npz."""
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
            grouped.setdefault(base, {})["A"] = np.asarray(arr, dtype=np.float32)
        elif k.endswith(".lora_B"):
            base = k[: -len(".lora_B")]
            grouped.setdefault(base, {})["B"] = np.asarray(arr, dtype=np.float32)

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
    scale = float(alpha) / max(float(rank), 1.0)
    return {k: ((B @ A) * scale).astype(np.float32) for k, (A, B) in factors.items()}


def compose_orthogonal_loras(
    primary_deltas: Dict[str, np.ndarray],
    secondary_deltas: Dict[str, np.ndarray],
    secondary_scale: float = 1.0,
) -> Tuple[Dict[str, np.ndarray], Dict[str, float]]:
    """Compose two LoRAs with zero row-space interference via QR-Stiefel orthogonal pullback."""
    out: Dict[str, np.ndarray] = {}
    max_leak = 0.0
    all_keys = sorted(set(primary_deltas.keys()) | set(secondary_deltas.keys()))
    for k in all_keys:
        if k in primary_deltas and k in secondary_deltas:
            b_orth, diag = orthogonal_lora_subspace_pullback(primary_deltas[k], secondary_deltas[k])
            max_leak = max(max_leak, float(diag["subspace_leak_fro"]))
            out[k] = (primary_deltas[k] + float(secondary_scale) * b_orth).astype(np.float32)
        elif k in primary_deltas:
            out[k] = primary_deltas[k].astype(np.float32)
        else:
            out[k] = (float(secondary_scale) * secondary_deltas[k]).astype(np.float32)
    return out, {"max_subspace_leak_fro": float(f"{max_leak:.3e}"), "n_layers": len(out)}


class ScopedDeltaPatch:
    """Context manager that applies LoRA weight deltas temporarily and restores exact weights on exit."""

    def __init__(self, tts_model: Any, deltas: Dict[str, np.ndarray], scale: float = 1.0):
        self.tts_model = tts_model
        self.deltas = deltas
        self.scale = float(scale)
        self._saved: List[Tuple[Any, Any]] = []

    def __enter__(self) -> "ScopedDeltaPatch":
        import torch

        self._saved = []
        for key, dW_np in self.deltas.items():
            mod = resolve_module_by_key(self.tts_model, key)
            if mod is None:
                continue
            orig = mod.weight.data.clone()
            self._saved.append((mod, orig))
            dW = torch.tensor(dW_np, device=mod.weight.device, dtype=mod.weight.dtype) * self.scale
            mod.weight.data.add_(dW)
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        for mod, orig in self._saved:
            mod.weight.data.copy_(orig)
        self._saved = []
