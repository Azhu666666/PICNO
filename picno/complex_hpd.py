"""
Proposition 3: Complex Hermitian Positive-Definite (HPD) Spectral Fiber Bundle
operations and phase-gauge-invariant Daleckii-Krein analytical differentiation.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class DaleckiiKreinLogHPD(torch.autograd.Function):
    """
    Exact phase-gauge-invariant matrix logarithm on the complex HPD manifold H++(d).

    Backward pass uses the Daleckii-Krein divided-difference formula (Eq. 4):
        dL/dH = U (Gamma * (U^H G U)) U^H,
        Gamma_{ij} = (log(lam_i) - log(lam_j)) / (lam_i - lam_j)
                   -> 2 / (lam_i + lam_j) smoothly as lam_i -> lam_j.

    Strictly invariant to arbitrary complex eigenvector phases U -> U diag(e^{j phi_k}).
    """

    @staticmethod
    def forward(ctx, H: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
        H_herm = 0.5 * (H + H.conj().transpose(-1, -2))
        evals, evecs = torch.linalg.eigh(H_herm)
        evals_clamped = evals.real.clamp_min(eps)
        log_evals = torch.log(evals_clamped)
        S = torch.matmul(evecs * log_evals.unsqueeze(-2).to(evecs.dtype), evecs.conj().transpose(-1, -2))
        S = 0.5 * (S + S.conj().transpose(-1, -2))
        ctx.save_for_backward(evals_clamped, evecs)
        return S

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        evals, evecs = ctx.saved_tensors
        G = 0.5 * (grad_out + grad_out.conj().transpose(-1, -2))
        G_rot = torch.matmul(torch.matmul(evecs.conj().transpose(-1, -2), G), evecs)

        lam_i = evals.unsqueeze(-1)
        lam_j = evals.unsqueeze(-2)
        diff = lam_i - lam_j
        log_diff = torch.log(lam_i) - torch.log(lam_j)
        safe_diff = torch.where(diff.abs() > 1e-6, diff, torch.ones_like(diff))
        gamma = torch.where(
            diff.abs() > 1e-6,
            log_diff / safe_diff,
            2.0 / (lam_i + lam_j).clamp_min(1e-12),
        )
        grad_H = torch.matmul(torch.matmul(evecs, G_rot * gamma.to(G_rot.dtype)), evecs.conj().transpose(-1, -2))
        grad_H = 0.5 * (grad_H + grad_H.conj().transpose(-1, -2))
        return grad_H, None


def hermitian_log_eig(H: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """Apply exact Daleckii-Krein complex matrix logarithm to HPD tensor H (..., d, d)."""
    return DaleckiiKreinLogHPD.apply(H, eps)


def complex_stiefel_project(W_re: torch.Tensor, W_im: torch.Tensor) -> torch.Tensor:
    """Project arbitrary complex matrix W = W_re + j W_im onto complex Stiefel manifold St_C(M, d)."""
    W = torch.complex(W_re, W_im)
    U, _, Vh = torch.linalg.svd(W, full_matrices=False)
    return torch.matmul(U, Vh)


def hpd_tangent_vectorize(S: torch.Tensor) -> torch.Tensor:
    """
    Orthogonally vectorize Hermitian tangent matrix S = Re(S) + j Im(S) in sym(d) (+) j so(d),
    preserving exact Frobenius norm: ||vec(S)||_2^2 = ||S||_F^2.
    """
    d = S.shape[-1]
    idx_u = torch.triu_indices(d, d, offset=0, device=S.device)
    idx_s = torch.triu_indices(d, d, offset=1, device=S.device)

    re_part = S.real[..., idx_u[0], idx_u[1]]
    scale_re = torch.where(idx_u[0] == idx_u[1], 1.0, 2.0 ** 0.5).to(re_part.dtype)
    re_vec = re_part * scale_re

    im_vec = S.imag[..., idx_s[0], idx_s[1]] * (2.0 ** 0.5)
    return torch.cat([re_vec, im_vec], dim=-1)


def analytic_hilbert_signal(x: torch.Tensor) -> torch.Tensor:
    """Compute complex analytic signal z(t) = x(t) + j H[x](t) along the last dimension via FFT."""
    T = x.shape[-1]
    Xf = torch.fft.fft(x.float(), dim=-1)
    h = torch.zeros(T, device=x.device, dtype=torch.float32)
    if T % 2 == 0:
        h[0] = 1.0
        h[T // 2] = 1.0
        h[1 : T // 2] = 2.0
    else:
        h[0] = 1.0
        h[1 : (T + 1) // 2] = 2.0
    return torch.fft.ifft(Xf * h, dim=-1)


class ComplexStiefelBeamformer(nn.Module):
    """Compact Complex Stiefel Phase-Steering Beamforming layer H' = W_b H W_b^H (Branch B2 core)."""

    def __init__(self, n_fibers: int = 8, n_anchors: int = 24, d_out: int = 8):
        super().__init__()
        W_re = torch.empty(n_fibers, d_out, n_anchors)
        W_im = torch.empty(n_fibers, d_out, n_anchors)
        for b in range(n_fibers):
            nn.init.orthogonal_(W_re[b])
            nn.init.normal_(W_im[b], std=0.15)
        self.W_re = nn.Parameter(W_re)
        self.W_im = nn.Parameter(W_im)

    def forward(self, H: torch.Tensor) -> torch.Tensor:
        """H: complex HPD tensor of shape (B, F, W, M, M) -> tangent vectors (B, F, W, d_out^2)."""
        W_c = complex_stiefel_project(self.W_re, self.W_im)  # (F, d_out, M)
        W_exp = W_c.unsqueeze(0).unsqueeze(2)                # (1, F, 1, d_out, M)
        Hp = torch.matmul(torch.matmul(W_exp, H), W_exp.conj().transpose(-1, -2))
        S = hermitian_log_eig(Hp, eps=1e-4)
        return hpd_tangent_vectorize(S)
