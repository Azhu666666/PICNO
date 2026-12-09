"""
Spherical physical operators on S^2 for montage-invariant EEG decoding:
  - Canonical 24 bilateral sensorimotor anchor grid {q_m}_{m=1}^{24}
  - Proposition 1: Lowdin-Stiefel polar-isometric projection L_polar = U V^T with
                   orthogonal-complement identity anchoring P_perp = I_M - U U^T
  - Proposition 2: Zero-parameter discrete Maxwell-Poisson spherical surface CSD
                   Delta_S2 = I_M - beta D^{-1} W_geo
"""

from __future__ import annotations

import os
from typing import List, Sequence, Tuple

os.environ.setdefault("MNE_DONTWRITE_HOME", "true")
os.environ.setdefault("MNE_LOGGING_LEVEL", "ERROR")

import mne
import numpy as np
import torch

CANONICAL_SENSORIMOTOR_24: List[str] = [
    "Fz",
    "FC5", "FC3", "FC1", "FCz", "FC2", "FC4", "FC6",
    "C5",  "C3",  "C1",  "Cz",  "C2",  "C4",  "C6",
    "CP5", "CP3", "CP1", "CPz", "CP2", "CP4", "CP6",
    "Pz",  "POz",
]


def get_standard_1005_sphere_coords(ch_names: Sequence[str]) -> torch.Tensor:
    """Return unit-sphere 3D coordinates (C, 3) from the standard_1005 montage."""
    montage = mne.channels.make_standard_montage("standard_1005")
    raw_pos = montage.get_positions()["ch_pos"]
    lookup = {k.upper(): np.asarray(v, dtype=np.float64) for k, v in raw_pos.items()}
    coords = []
    for ch in ch_names:
        key = ch.upper()
        if key not in lookup:
            raise KeyError(f"Electrode '{ch}' not found in standard_1005 montage.")
        v = lookup[key]
        coords.append(v / max(float(np.linalg.norm(v)), 1e-8))
    return torch.tensor(np.stack(coords, axis=0), dtype=torch.float32)


def build_lowdin_stiefel_polar_frame(
    sensor_coords: torch.Tensor,
    anchor_coords: torch.Tensor | None = None,
    sigma: float = 0.22,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Proposition 1: Compute Lowdin-Stiefel polar-isometric projection L_polar = U V^T
    and orthogonal-complement projector P_perp = I_M - U U^T from Eq. (1).

    Args:
        sensor_coords: Unit-sphere electrode coordinates (C, 3).
        anchor_coords: Canonical anchor coordinates (M, 3). Defaults to CANONICAL_SENSORIMOTOR_24.
        sigma: Geodesic Gaussian kernel bandwidth on S^2 (default 0.22).

    Returns:
        L_polar: Partial isometry (M, C) with exact reduced condition number kappa_r = 1.0000.
        P_perp: Orthogonal complement projector (M, M) for C < M identity anchoring.
        K_gauss: Row-normalized unorthogonalized geodesic Gaussian kernel (M, C) for comparison.
    """
    if anchor_coords is None:
        anchor_coords = get_standard_1005_sphere_coords(CANONICAL_SENSORIMOTOR_24).to(
            device=sensor_coords.device, dtype=sensor_coords.dtype
        )

    s = sensor_coords / sensor_coords.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    q = anchor_coords / anchor_coords.norm(dim=-1, keepdim=True).clamp_min(1e-8)

    # Eq. (1): Geodesic Gaussian kernel K_{m,c} = exp(-arccos(<q_m, r_c>)^2 / (2 sigma^2))
    cos_qs = torch.clamp(q @ s.T, -1.0 + 1e-6, 1.0 - 1e-6)
    d_qs = torch.acos(cos_qs)
    K_raw = torch.exp(-(d_qs ** 2) / (2.0 * sigma * sigma))
    K_gauss = K_raw / K_raw.sum(dim=-1, keepdim=True).clamp_min(1e-8)

    # Compact SVD in float64 for numerical exactness
    U, sv, Vh = torch.linalg.svd(K_raw.double(), full_matrices=False)
    rank_mask = sv > (sv[0] * 1e-6)
    U_r = U[:, rank_mask]
    Vh_r = Vh[rank_mask, :]

    L_polar = (U_r @ Vh_r).to(dtype=sensor_coords.dtype)
    M = anchor_coords.shape[0]
    P_perp = (torch.eye(M, dtype=torch.float64, device=sensor_coords.device) - U_r @ U_r.T).to(
        dtype=sensor_coords.dtype
    )
    P_perp = 0.5 * (P_perp + P_perp.T)
    return L_polar, P_perp, K_gauss


def build_spherical_csd_operator(
    anchor_coords: torch.Tensor | None = None,
    sigma_csd: float = 0.35,
    beta: float = 0.85,
) -> torch.Tensor:
    """
    Proposition 2: Zero-parameter discrete Maxwell-Poisson spherical surface Laplacian
    Delta_S2 = I_M - beta * D^{-1} W_geo on fixed canonical anchors.
    """
    if anchor_coords is None:
        anchor_coords = get_standard_1005_sphere_coords(CANONICAL_SENSORIMOTOR_24)
    q = anchor_coords / anchor_coords.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    M = q.shape[0]
    cos_qq = torch.clamp(q @ q.T, -1.0 + 1e-6, 1.0 - 1e-6)
    d_qq = torch.acos(cos_qq)
    W = torch.exp(-(d_qq ** 2) / (2.0 * sigma_csd * sigma_csd))
    W.fill_diagonal_(0.0)
    W = W / W.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    eye = torch.eye(M, dtype=q.dtype, device=q.device)
    return eye - float(beta) * W
