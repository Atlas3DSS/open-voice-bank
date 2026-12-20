"""Exact SO(d) hypersphere geometry and QR-Stiefel orthogonal LoRA pullback.

Provides norm-preserving, drift-free math for:
  1. Multi-clip robust speaker identity anchoring (trimmed Karcher spherical
     barycenter) so fatigued or noisy clips cannot pull a saved voice anchor
     off center.
  2. Exact SO(d) geodesic rotation between a saved vocal identity and an
     expressive delivery / cadence direction while guaranteeing R^T R = I
     (zero norm blowup, reversible exact inverse).
  3. Orthogonal artifact-direction projection on the hypersphere: remove an
     unwanted distortion axis while locking remaining vocal identity.
  4. QR-Stiefel orthogonal subspace pullback for composing two saved LoRAs
     (for example, personal voice timbre plus regional dialect) with zero
     row-space crosstalk.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np


def unit_vec(v: np.ndarray) -> np.ndarray:
    """Return a float64 unit-norm 1D copy of vector v.

    Args:
        v: Input array of any shape containing a non-zero vector.

    Returns:
        1D float64 array normalized to unit Euclidean norm.

    Raises:
        ValueError: If the Euclidean norm of v is below 1e-12.
    """
    x = np.asarray(v, dtype=np.float64).reshape(-1)
    n = float(np.linalg.norm(x))
    if n < 1e-12:
        raise ValueError("Cannot normalize near-zero vector.")
    return x / n


def geodesic_angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    """Compute the great-circle geodesic angle in degrees between a and b.

    Args:
        a: First non-zero vector.
        b: Second non-zero vector of matching dimension.

    Returns:
        Angle in degrees in the closed interval [0.0, 180.0].

    Raises:
        ValueError: If either vector is near zero.
    """
    ua = unit_vec(a)
    ub = unit_vec(b)
    c = float(np.clip(np.dot(ua, ub), -1.0, 1.0))
    return float(math.degrees(math.acos(c)))


def apply_so_d_geodesic(
    base_vec: np.ndarray,
    target_vec: np.ndarray,
    alpha: float = 1.0,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Rotate base_vec toward target_vec along the exact SO(d) geodesic.

    Preserves ||base_vec||_2 identically using an orthogonal 2D Givens
    rotation inside span{u, v} and the identity on its orthogonal complement.

    Args:
        base_vec: Starting speaker embedding vector.
        target_vec: Destination direction vector of the same shape.
        alpha: Fraction of the geodesic angle to rotate (1.0 aligns with
            target_vec while preserving ||base_vec||_2).

    Returns:
        Tuple of (rotated_float32_vector, diagnostics) with theta_deg,
        applied_deg, norm_err, and orthogonality_err.

    Raises:
        ValueError: If base_vec and target_vec shapes differ or target_vec is
            near zero.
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
    # Verify orthogonality inside the 2D Givens plane: ||R^T R - I||_F.
    c, s = math.cos(phi), math.sin(phi)
    rot_2d = np.array([[c, -s], [s, c]], dtype=np.float64)
    orth_err = float(
        np.linalg.norm(rot_2d.T @ rot_2d - np.eye(2), ord="fro")
    )
    out_norm = float(np.linalg.norm(out.astype(np.float64)))
    norm_err = abs(out_norm - norm_b) / max(norm_b, 1e-12)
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
    """Parallel-transport a style delta onto any speaker embedding on S^{d-1}.

    Projects the tangent delta strictly orthogonal to speaker_vec and applies
    the exponential map on the hypersphere so vocal norm is invariant and
    identity drift stays bounded (rotation clamped to +/-42 deg).

    Args:
        speaker_vec: Target user's saved speaker embedding.
        neutral_ref: Calibrated neutral reference embedding.
        style_ref: Calibrated expressive style reference embedding.
        strength: Scalar multiplier for the geodesic angle between neutral_ref
            and style_ref.

    Returns:
        Tuple of (shifted_float32_vector, diagnostics) containing angle_deg,
        norm_err, and tangent_dot_spk when a shift is applied.

    Raises:
        ValueError: If neutral_ref or style_ref is near zero.
    """
    spk = np.asarray(speaker_vec, dtype=np.float64).reshape(-1)
    norm_spk = float(np.linalg.norm(spk))
    u_spk = spk / max(norm_spk, 1e-12)
    u_neu = unit_vec(neutral_ref)
    u_sty = unit_vec(style_ref)

    # Logarithmic map of style relative to neutral on S^{d-1}.
    c0 = float(np.clip(np.dot(u_neu, u_sty), -1.0, 1.0))
    theta0 = float(math.acos(c0))
    if theta0 < 1e-8 or abs(strength) < 1e-12:
        return spk.astype(np.float32), {"angle_deg": 0.0, "norm_err": 0.0}
    raw_dir = u_sty - c0 * u_neu
    raw_dir = raw_dir / max(float(np.linalg.norm(raw_dir)), 1e-12)

    # Project direction onto tangent space T_{u_spk} S^{d-1}.
    tang = raw_dir - float(np.dot(raw_dir, u_spk)) * u_spk
    tang_norm = float(np.linalg.norm(tang))
    if tang_norm < 1e-8:
        return spk.astype(np.float32), {"angle_deg": 0.0, "norm_err": 0.0}
    e_t = tang / tang_norm
    phi = float(strength) * theta0
    # Cap rotation angle to <= 42 deg so identity cannot flip on sliders.
    phi = max(-math.radians(42.0), min(math.radians(42.0), phi))
    u_new = math.cos(phi) * u_spk + math.sin(phi) * e_t
    out = (u_new * norm_spk).astype(np.float32)
    out_norm = float(np.linalg.norm(out.astype(np.float64)))
    norm_err = abs(out_norm - norm_spk) / max(norm_spk, 1e-12)
    tang_dot = abs(float(np.dot(e_t, u_spk)))
    return out, {
        "angle_deg": round(math.degrees(phi), 4),
        "norm_err": float(f"{norm_err:.3e}"),
        "tangent_dot_spk": float(f"{tang_dot:.3e}"),
    }


def robust_spherical_barycenter(
    vectors: Sequence[np.ndarray],
    trim_fraction: float = 0.15,
    max_iters: int = 30,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Compute an outlier-trimmed Karcher spherical mean across voice clips.

    Preserves the mean Euclidean radius of kept clips while rejecting angular
    outlier clips (coughing, background noise, mic drops) before finalizing
    the voice anchor.

    Args:
        vectors: Non-empty sequence of speaker embedding arrays.
        trim_fraction: Fraction of farthest angular outliers to drop when at
            least five vectors are provided (clamped to [0.0, 0.4]).
        max_iters: Maximum Riemannian gradient descent iterations.

    Returns:
        Tuple of (anchor_float32_vector, diagnostics) with n_input, n_kept,
        trimmed_indices, mean_spread_deg, and max_kept_deg.

    Raises:
        ValueError: If vectors is empty.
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
        """Compute the intrinsic Karcher mean on the unit hypersphere.

        Args:
            u_list: Non-empty list of unit-norm float64 vectors.

        Returns:
            Unit-norm float64 Karcher barycenter vector.
        """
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
    clamped_trim = max(0.0, min(0.4, trim_fraction))
    n_trim = (
        int(math.floor(len(units) * clamped_trim)) if len(units) >= 5 else 0
    )
    order = sorted(range(len(units)), key=lambda i: angles[i])
    kept_idx = order[: len(units) - n_trim] if n_trim > 0 else order
    trimmed_idx = sorted(order[len(units) - n_trim:]) if n_trim > 0 else []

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
    """Steer a speaker anchor orthogonally away from an acoustic artifact axis.

    Moves along the geodesic opposite the (artifact - clean) tangent direction
    while preserving exact L2 radius ||speaker_vec||_2.

    Args:
        speaker_vec: Target speaker embedding vector.
        artifact_vec: Reference embedding exhibiting the unwanted artifact.
        clean_vec: Reference clean embedding for the opposite direction.
        strength: Scalar geodesic shift strength.

    Returns:
        Tuple of (corrected_float32_vector, diagnostics).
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
    """Project delta_secondary orthogonal to the row space of delta_primary.

    Uses a thin SVD basis of delta_primary so that
    ||delta_primary @ delta_secondary_orth^T||_F == 0 to floating-point
    precision, preventing crosstalk when composing two LoRA banks.

    Args:
        delta_primary: Primary dense weight delta matrix [out_f, in_f].
        delta_secondary: Secondary dense weight delta matrix [out_f, in_f].

    Returns:
        Tuple of (projected_secondary_float32, diagnostics) containing
        primary_rank, subspace_leak_fro, and retained_energy_ratio.

    Raises:
        ValueError: If delta_primary and delta_secondary shapes do not match.
    """
    mat_a = np.asarray(delta_primary, dtype=np.float64)
    mat_b = np.asarray(delta_secondary, dtype=np.float64)
    if mat_a.shape != mat_b.shape:
        raise ValueError(
            f"Delta shape mismatch: {mat_a.shape} vs {mat_b.shape}"
        )
    # Orthonormal basis for the row space of mat_a via thin SVD.
    _, s, vt = np.linalg.svd(mat_a, full_matrices=False)
    s0 = float(s[0]) if s.size else 0.0
    tol = max(mat_a.shape) * np.finfo(np.float64).eps * s0
    r = int(np.sum(s > tol))
    if r == 0:
        return mat_b.astype(np.float32), {
            "primary_rank": 0,
            "subspace_leak_fro": 0.0,
            "retained_energy_ratio": 1.0,
        }
    basis_v = vt[:r, :]  # [r, in_f], V V^T = I_r
    b_orth = mat_b - (mat_b @ basis_v.T) @ basis_v
    leak = float(np.linalg.norm(mat_a @ b_orth.T, ord="fro"))
    b_norm = float(np.linalg.norm(mat_b, ord="fro"))
    retained = float(np.linalg.norm(b_orth, ord="fro")) / max(b_norm, 1e-12)
    return b_orth.astype(np.float32), {
        "primary_rank": r,
        "subspace_leak_fro": float(f"{leak:.3e}"),
        "retained_energy_ratio": round(retained, 4),
    }
