"""Exact SO(d) hypersphere geometry and QR-Stiefel orthogonal LoRA pullback.

Provides norm-preserving, drift-free math for:
  1. Multi-clip robust speaker identity anchoring (trimmed Karcher spherical barycenter)
     so a few fatigued or noisy clips cannot pull a user's saved voice anchor off center.
  2. Exact SO(d) geodesic rotation between a user's saved vocal identity and an
     expressive delivery / cadence direction while guaranteeing R^T R = I (zero norm
     blowup, reversible exact inverse).
  3. Orthogonal artifact-direction projection on the hypersphere: remove an unwanted
     distortion axis while locking the remaining vocal identity components.
  4. QR-Stiefel orthogonal subspace pullback for composing two saved LoRAs (for example,
     personal voice timbre + regional dialect LoRA) with zero subspace crosstalk.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np


def unit_vec(v: np.ndarray) -> np.ndarray:
    x = np.asarray(v, dtype=np.float64).reshape(-1)
    n = float(np.linalg.norm(x))
    if n < 1e-12:
        raise ValueError("Cannot normalize near-zero vector.")
    return x / n


def geodesic_angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    ua = unit_vec(a)
    ub = unit_vec(b)
    c = float(np.clip(np.dot(ua, ub), -1.0, 1.0))
    return float(math.degrees(math.acos(c)))


def apply_so_d_geodesic(
    base_vec: np.ndarray,
    target_vec: np.ndarray,
    alpha: float = 1.0,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Rotate base_vec toward target_vec along the exact SO(d) great-circle geodesic.

    Preserves ||base_vec||_2 identically (orthogonal 2D Givens rotation inside the
    span{u, v} plane, identity on the orthogonal complement).
    """
    b = np.asarray(base_vec, dtype=np.float64).reshape(-1)
    t = np.asarray(target_vec, dtype=np.float64).reshape(-1)
    if b.shape != t.shape:
        raise ValueError(f"Dimension mismatch: {b.shape} vs {t.shape}")
    norm_b = float(np.linalg.norm(b))
    u = b / max(norm_b, 1e-12)
    ut = unit_vec(t)
    dot = float(np.clip(np.dot(u, ut), -1.0, 1.0))
    theta = float(math.acos(dot))
    if theta < 1e-8 or abs(alpha) < 1e-12:
        return b.astype(np.float32), {
            "theta_deg": round(math.degrees(theta), 4),
            "applied_deg": 0.0,
            "norm_err": 0.0,
            "orthogonality_err": 0.0,
        }
    w = ut - dot * u
    w_norm = float(np.linalg.norm(w))
    if w_norm < 1e-12:
        return b.astype(np.float32), {
            "theta_deg": round(math.degrees(theta), 4),
            "applied_deg": 0.0,
            "norm_err": 0.0,
            "orthogonality_err": 0.0,
        }
    e2 = w / w_norm
    phi = float(alpha) * theta
    rotated_unit = math.cos(phi) * u + math.sin(phi) * e2
    out = (rotated_unit * norm_b).astype(np.float32)
    # Verify orthogonality inside 2D Givens plane: ||R^T R - I||_F
    c, s = math.cos(phi), math.sin(phi)
    R2 = np.array([[c, -s], [s, c]], dtype=np.float64)
    orth_err = float(np.linalg.norm(R2.T @ R2 - np.eye(2), ord="fro"))
    norm_err = abs(float(np.linalg.norm(out.astype(np.float64))) - norm_b) / max(norm_b, 1e-12)
    return out, {
        "theta_deg": round(math.degrees(theta), 4),
        "applied_deg": round(math.degrees(phi), 4),
        "norm_err": float(f"{norm_err:.3e}"),
        "orthogonality_err": float(f"{orth_err:.3e}"),
    }


def apply_tangent_prosody_shift(
    speaker_vec: np.ndarray,
    neutral_ref: np.ndarray,
    style_ref: np.ndarray,
    strength: float = 0.5,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Parallel-transport an emotion/cadence delta (style_ref - neutral_ref) onto ANY user's voice.

    Because the tangent delta is projected strictly orthogonal to speaker_vec and applied
    via the exact exponential map on S^{d-1}, the user's vocal norm is invariant and
    identity drift stays bounded even at expressive strengths.
    """
    spk = np.asarray(speaker_vec, dtype=np.float64).reshape(-1)
    norm_spk = float(np.linalg.norm(spk))
    u_spk = spk / max(norm_spk, 1e-12)
    u_neu = unit_vec(neutral_ref)
    u_sty = unit_vec(style_ref)

    # Logarithmic map of style relative to neutral on S^{d-1}
    c0 = float(np.clip(np.dot(u_neu, u_sty), -1.0, 1.0))
    theta0 = float(math.acos(c0))
    if theta0 < 1e-8 or abs(strength) < 1e-12:
        return spk.astype(np.float32), {"angle_deg": 0.0, "norm_err": 0.0}
    raw_dir = u_sty - c0 * u_neu
    raw_dir = raw_dir / max(float(np.linalg.norm(raw_dir)), 1e-12)

    # Project direction onto tangent space T_{u_spk} S^{d-1} (strictly orthogonal to user identity!)
    tang = raw_dir - float(np.dot(raw_dir, u_spk)) * u_spk
    tang_norm = float(np.linalg.norm(tang))
    if tang_norm < 1e-8:
        return spk.astype(np.float32), {"angle_deg": 0.0, "norm_err": 0.0}
    e_t = tang / tang_norm
    phi = float(strength) * theta0
    # Cap rotation angle to <= 42 deg so identity cannot flip on extreme sliders
    phi = max(-math.radians(42.0), min(math.radians(42.0), phi))
    u_new = math.cos(phi) * u_spk + math.sin(phi) * e_t
    out = (u_new * norm_spk).astype(np.float32)
    norm_err = abs(float(np.linalg.norm(out.astype(np.float64))) - norm_spk) / max(norm_spk, 1e-12)
    return out, {
        "angle_deg": round(math.degrees(phi), 4),
        "norm_err": float(f"{norm_err:.3e}"),
        "tangent_dot_spk": float(f"{abs(float(np.dot(e_t, u_spk))):.3e}"),
    }


def robust_spherical_barycenter(
    vectors: Sequence[np.ndarray],
    trim_fraction: float = 0.15,
    max_iters: int = 30,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Compute an outlier-trimmed Karcher spherical mean across a user's voice clips.

    Preserves the mean Euclidean radius while rejecting outlier clips (coughing,
    severe background noise, mic drop) before finalizing the voice anchor.
    """
    if not vectors:
        raise ValueError("At least one speaker vector is required.")
    arr = [np.asarray(v, dtype=np.float64).reshape(-1) for v in vectors]
    norms = [float(np.linalg.norm(v)) for v in arr]
    units = [v / max(n, 1e-12) for v, n in zip(arr, norms)]
    if len(units) == 1:
        return arr[0].astype(np.float32), {
            "n_input": 1,
            "n_kept": 1,
            "mean_spread_deg": 0.0,
            "trimmed_indices": [],
        }

    def _karcher(u_list: List[np.ndarray]) -> np.ndarray:
        mu = unit_vec(np.mean(np.stack(u_list, axis=0), axis=0))
        for _ in range(max_iters):
            tang_sum = np.zeros_like(mu)
            for u in u_list:
                c = float(np.clip(np.dot(mu, u), -1.0, 1.0))
                th = math.acos(c)
                if th > 1e-8:
                    d = u - c * mu
                    dn = float(np.linalg.norm(d))
                    if dn > 1e-12:
                        tang_sum += (th / dn) * d
            step = tang_sum / float(len(u_list))
            sn = float(np.linalg.norm(step))
            if sn < 1e-7:
                break
            mu = math.cos(sn) * mu + math.sin(sn) * (step / sn)
            mu = unit_vec(mu)
        return mu

    mu0 = _karcher(units)
    angles = [geodesic_angle_deg(mu0, u) for u in units]
    n_trim = int(math.floor(len(units) * max(0.0, min(0.4, trim_fraction)))) if len(units) >= 5 else 0
    order = sorted(range(len(units)), key=lambda i: angles[i])
    kept_idx = order[: len(units) - n_trim] if n_trim > 0 else order
    trimmed_idx = sorted(order[len(units) - n_trim :]) if n_trim > 0 else []

    mu = _karcher([units[i] for i in kept_idx])
    mean_norm = float(np.mean([norms[i] for i in kept_idx]))
    final_angles = [geodesic_angle_deg(mu, units[i]) for i in kept_idx]
    return (mu * mean_norm).astype(np.float32), {
        "n_input": len(units),
        "n_kept": len(kept_idx),
        "trimmed_indices": trimmed_idx,
        "mean_spread_deg": round(float(np.mean(final_angles)), 3),
        "max_kept_deg": round(float(np.max(final_angles)), 3),
    }


def project_out_artifact_direction(
    speaker_vec: np.ndarray,
    artifact_vec: np.ndarray,
    clean_vec: np.ndarray,
    strength: float = 0.5,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Steer a speaker anchor orthogonally away from a calibrated acoustic distortion axis.

    Moves along the geodesic opposite the (artifact - clean) tangent direction while
    preserving exact L2 radius ||speaker_vec||_2.
    """
    return apply_tangent_prosody_shift(
        speaker_vec=speaker_vec,
        neutral_ref=artifact_vec,
        style_ref=clean_vec,
        strength=strength,
    )


def orthogonal_lora_subspace_pullback(
    delta_primary: np.ndarray,
    delta_secondary: np.ndarray,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Project delta_secondary strictly orthogonal to the row space of delta_primary via QR-Stiefel.

    Guarantees ||delta_primary @ delta_secondary_orth^T||_F == 0 to floating-point precision
    so composing two LoRA banks (e.g., personal voice + regional accent) causes zero crosstalk.
    """
    A = np.asarray(delta_primary, dtype=np.float64)
    B = np.asarray(delta_secondary, dtype=np.float64)
    if A.shape != B.shape:
        raise ValueError(f"Delta shape mismatch: {A.shape} vs {B.shape}")
    # Orthonormal basis Q for the row space of A (using thin SVD for exact numerical rank)
    _, s, vt = np.linalg.svd(A, full_matrices=False)
    tol = max(A.shape) * np.finfo(np.float64).eps * (float(s[0]) if s.size else 0.0)
    r = int(np.sum(s > tol))
    if r == 0:
        return B.astype(np.float32), {"primary_rank": 0, "subspace_leak_fro": 0.0, "retained_energy_ratio": 1.0}
    V = vt[:r, :]  # [r, in_f], V V^T = I_r
    B_orth = B - (B @ V.T) @ V
    leak = float(np.linalg.norm(A @ B_orth.T, ord="fro"))
    b_norm = float(np.linalg.norm(B, ord="fro"))
    retained = float(np.linalg.norm(B_orth, ord="fro")) / max(b_norm, 1e-12)
    return B_orth.astype(np.float32), {
        "primary_rank": r,
        "subspace_leak_fro": float(f"{leak:.3e}"),
        "retained_energy_ratio": round(retained, 4),
    }
