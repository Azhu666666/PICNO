"""
Complete montage-invariant PICNO readout branches (3-128 channels) sharing the
exact Proposition 1 (L_polar + P_perp) and Proposition 2 (Spherical Surface CSD) front-end:
  - Branch B1 (PICNOB1AnalyticHPD):      0 neural params, analytic Hilbert-HPD bundle + dual-Gram L2 LR
  - Branch B2 (PICNOB2ComplexStiefelNet): ~45K params, complex Stiefel beamforming + Daleckii-Krein log
  - Branch B3 (PICNOB3DualFieldEnvNet):   ~84K params, 250 Hz dual-field [V, J_r] log-envelope & MRCP TCN
  - Branch B4 (PICNOB4ClosedLieSSMNet):   ~55K params, BiMap -> ReEig -> DualViewSPDBN -> Closed sym(d) SSM
"""

from __future__ import annotations

import math
from typing import Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.signal import butter, filtfilt, sosfilt
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from .complex_hpd import (
    analytic_hilbert_signal,
    complex_stiefel_project,
    hermitian_log_eig,
    hpd_tangent_vectorize,
)
from .spherical_operators import (
    CANONICAL_SENSORIMOTOR_24,
    build_lowdin_stiefel_polar_frame,
    build_spherical_csd_operator,
    get_standard_1005_sphere_coords,
)


# ==============================================================================
# Shared Differentiable Primitives (DualViewBN, SafeSymEig, BiMap, SelectiveSSM)
# ==============================================================================

class DualViewBN1d(nn.Module):
    """View-separated BatchNorm1d (shared affine weights, isolated Raw vs. Whitened statistics)."""

    def __init__(self, num_features: int, n_views: int = 2, momentum: float = 0.1, eps: float = 1e-5):
        super().__init__()
        self.num_features = num_features
        self.momentum = momentum
        self.eps = eps
        self.current_view = 0
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))
        self.register_buffer("running_mean", torch.zeros(n_views, num_features))
        self.register_buffer("running_var", torch.ones(n_views, num_features))

    def forward(self, x: torch.Tensor, adapt_stats: bool = False, tau: float = 16.0) -> torch.Tensor:
        v = self.current_view
        if not adapt_stats:
            return F.batch_norm(
                x, self.running_mean[v], self.running_var[v], self.weight, self.bias,
                training=self.training, momentum=self.momentum, eps=self.eps,
            )
        m = x.mean(dim=(0, 2))
        var = x.var(dim=(0, 2), unbiased=False)
        prior_w = float(tau) / float(x.shape[0] + tau)
        m = (1.0 - prior_w) * m + prior_w * self.running_mean[v]
        var = (1.0 - prior_w) * var + prior_w * self.running_var[v]
        out = (x - m.view(1, -1, 1)) * torch.rsqrt(var.view(1, -1, 1) + self.eps)
        return out * self.weight.view(1, -1, 1) + self.bias.view(1, -1, 1)


class DualViewBN2d(nn.Module):
    """View-separated BatchNorm2d (shared affine weights, isolated Raw vs. Whitened statistics)."""

    def __init__(self, num_features: int, n_views: int = 2, momentum: float = 0.1, eps: float = 1e-5):
        super().__init__()
        self.num_features = num_features
        self.momentum = momentum
        self.eps = eps
        self.current_view = 0
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))
        self.register_buffer("running_mean", torch.zeros(n_views, num_features))
        self.register_buffer("running_var", torch.ones(n_views, num_features))

    def forward(self, x: torch.Tensor, adapt_stats: bool = False, tau: float = 16.0) -> torch.Tensor:
        v = self.current_view
        if not adapt_stats:
            return F.batch_norm(
                x, self.running_mean[v], self.running_var[v], self.weight, self.bias,
                training=self.training, momentum=self.momentum, eps=self.eps,
            )
        m = x.mean(dim=(0, 2, 3))
        var = x.var(dim=(0, 2, 3), unbiased=False)
        prior_w = float(tau) / float(x.shape[0] + tau)
        m = (1.0 - prior_w) * m + prior_w * self.running_mean[v]
        var = (1.0 - prior_w) * var + prior_w * self.running_var[v]
        out = (x - m.view(1, -1, 1, 1)) * torch.rsqrt(var.view(1, -1, 1, 1) + self.eps)
        return out * self.weight.view(1, -1, 1, 1) + self.bias.view(1, -1, 1, 1)


class BlockSummaryViewGate(nn.Module):
    """Lightweight block-summary gate blending Raw and Whitened Riemannian tangent blocks."""

    def __init__(self, block_dims: Sequence[int], hidden_dim: int = 24):
        super().__init__()
        self.block_dims = list(block_dims)
        n_blocks = len(self.block_dims)
        self.net = nn.Sequential(
            nn.Linear(n_blocks * 4, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, n_blocks),
            nn.Sigmoid(),
        )

    def forward(self, f_raw: torch.Tensor, f_ea: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        stats = []
        offset = 0
        for d in self.block_dims:
            br = f_raw[:, offset : offset + d]
            be = f_ea[:, offset : offset + d]
            stats.append(
                torch.stack(
                    [
                        br.norm(dim=-1) / math.sqrt(d),
                        be.norm(dim=-1) / math.sqrt(d),
                        (br - be).norm(dim=-1) / math.sqrt(d),
                        (br * be).mean(dim=-1),
                    ],
                    dim=-1,
                )
            )
            offset += d
        gates = self.net(torch.cat(stats, dim=-1))  # (B, n_blocks)
        chunks = []
        offset = 0
        for idx, d in enumerate(self.block_dims):
            g = gates[:, idx : idx + 1]
            chunks.append(g * f_raw[:, offset : offset + d] + (1.0 - g) * f_ea[:, offset : offset + d])
            offset += d
        return torch.cat(chunks, dim=-1), gates


class TrialAdaptiveViewGate(nn.Module):
    """Per-trial sigmoid gate combining Raw potential and Whitened view representations."""

    def __init__(self, feat_dim: int, hidden_dim: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feat_dim * 2, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, feat_dim),
            nn.Sigmoid(),
        )

    def forward(self, f_raw: torch.Tensor, f_ea: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        g = self.net(torch.cat([f_raw, f_ea], dim=-1))
        return g * f_raw + (1.0 - g) * f_ea, g


class _SafeSymEig(torch.autograd.Function):
    """Lorentzian-damped real symmetric eigendecomposition for NaN-free SPD backpropagation."""

    @staticmethod
    def forward(ctx, A: torch.Tensor, damp: float = 1e-5):
        A_sym = 0.5 * (A.float() + A.float().transpose(-1, -2))
        evals, evecs = torch.linalg.eigh(A_sym)
        ctx.save_for_backward(evals, evecs)
        ctx.damp = damp
        ctx.orig_dtype = A.dtype
        return evals.to(A.dtype), evecs.to(A.dtype)

    @staticmethod
    def backward(ctx, grad_evals: torch.Tensor, grad_evecs: torch.Tensor):
        evals, evecs = ctx.saved_tensors
        grad_A = torch.zeros_like(evecs)
        if grad_evals is not None:
            grad_A = grad_A + (evecs * grad_evals.float().unsqueeze(-2)) @ evecs.transpose(-1, -2)
        if grad_evecs is not None:
            diff = evals.unsqueeze(-2) - evals.unsqueeze(-1)
            K = diff / (diff * diff + ctx.damp * ctx.damp)
            K = K * (1.0 - torch.eye(evals.shape[-1], device=evals.device, dtype=evals.dtype))
            grad_A = grad_A + evecs @ (K * (evecs.transpose(-1, -2) @ grad_evecs.float())) @ evecs.transpose(-1, -2)
        grad_A = 0.5 * (grad_A + grad_A.transpose(-1, -2))
        return grad_A.to(ctx.orig_dtype), None


def spd_log(C: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    evals, evecs = _SafeSymEig.apply(C, 1e-5)
    S = (evecs * torch.log(evals.clamp_min(eps)).unsqueeze(-2)) @ evecs.transpose(-1, -2)
    return 0.5 * (S + S.transpose(-1, -2))


def sym_to_vec(S: torch.Tensor) -> torch.Tensor:
    d = S.shape[-1]
    idx = torch.triu_indices(d, d, device=S.device)
    vec = S[..., idx[0], idx[1]]
    scale = torch.where(idx[0] == idx[1], 1.0, math.sqrt(2.0)).to(vec.dtype)
    return vec * scale


class PolarDualFieldFrontend(nn.Module):
    """Parameter-free Proposition 1 + Proposition 2 physical operator mapping (B, C, T) -> [V, J_r] (B, 2, 24, T)."""

    def __init__(self, n_anchors: int = 24, sigma: float = 0.22, sigma_csd: float = 0.35, beta: float = 0.85):
        super().__init__()
        self.n_anchors = n_anchors
        self.sigma = sigma
        self.register_buffer("anchor_coords", get_standard_1005_sphere_coords(CANONICAL_SENSORIMOTOR_24[:n_anchors]))
        self.register_buffer("Delta_csd", build_spherical_csd_operator(self.anchor_coords, sigma_csd=sigma_csd, beta=beta))

    def forward(self, x: torch.Tensor, sensor_coords: torch.Tensor) -> torch.Tensor:
        L_polar, _, _ = build_lowdin_stiefel_polar_frame(
            sensor_coords.to(x.device, x.dtype), self.anchor_coords.to(x.device, x.dtype), sigma=self.sigma
        )
        v_field = torch.einsum("mc,bct->bmt", L_polar, x)
        j_field = torch.einsum("km,bmt->bkt", self.Delta_csd.to(x.device, x.dtype), v_field)
        return torch.stack([v_field, j_field], dim=1)  # (B, 2, M, T)


# ==============================================================================
# Branch B1: Analytic Hilbert-HPD Bundle Classifier (0 Neural Parameters)
# ==============================================================================

class PICNOB1AnalyticHPD:
    """
    Zero-neural-parameter analytical readout on S^2 x H++(24)^8 (Branch B1).
    Extracts multi-band analytic Hilbert-HPD log-tangent features Re(log H) in sym(24)
    and Im(log H) in so(24) across overlapping 2 s windows, followed by 5-fold source-OOF
    exact dual-Gram L2-regularized logistic regression.
    """

    DEFAULT_FIBERS = (
        (1.0, 4.0), (4.0, 8.0), (8.0, 12.0), (12.0, 16.0),
        (16.0, 20.0), (20.0, 26.0), (26.0, 32.0), (32.0, 39.0),
    )

    def __init__(self, sfreq: float = 250.0, sigma: float = 0.22, causal: bool = False, eps: float = 0.04):
        self.sfreq = sfreq
        self.sigma = sigma
        self.causal = causal
        self.eps = eps

    def _filter(self, X: np.ndarray, lo: float, hi: float) -> np.ndarray:
        nyq = 0.5 * self.sfreq
        wn = [max(lo / nyq, 1e-4), min(hi / nyq, 0.99)]
        if self.causal:
            sos = butter(4, wn, btype="bandpass", output="sos")
            return np.ascontiguousarray(sosfilt(sos, X.astype(np.float64), axis=-1))
        b, a = butter(4, wn, btype="bandpass")
        return np.ascontiguousarray(filtfilt(b, a, X.astype(np.float64), axis=-1))

    @torch.no_grad()
    def _band_hpd_features(
        self,
        z_tr: torch.Tensor,
        z_te: torch.Tensor,
        P_perp: torch.Tensor,
        eff_rank: float,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        M = z_tr.shape[1]
        eye_m = torch.eye(M, dtype=torch.complex128)
        P_c = P_perp.to(torch.complex128)
        a_tr = analytic_hilbert_signal(z_tr)
        a_te = analytic_hilbert_signal(z_te)
        T = z_tr.shape[-1]
        w_len = min(500, T)
        w_starts = [0, max(0, (T - w_len) // 3), max(0, 2 * (T - w_len) // 3), max(0, T - w_len)]

        ftr_l, fzs_l, frpa_l = [], [], []
        for st in w_starts:
            sT = a_tr[:, :, st : st + w_len].to(torch.complex128)
            sE = a_te[:, :, st : st + w_len].to(torch.complex128)
            sT = sT - sT.mean(dim=-1, keepdim=True)
            sE = sE - sE.mean(dim=-1, keepdim=True)
            cT = torch.matmul(sT, sT.conj().transpose(-1, -2)) / float(max(w_len - 1, 1))
            cE = torch.matmul(sE, sE.conj().transpose(-1, -2)) / float(max(w_len - 1, 1))
            trT = torch.diagonal(cT, dim1=-2, dim2=-1).real.sum(-1).clamp_min(1e-8) / eff_rank
            trE = torch.diagonal(cE, dim1=-2, dim2=-1).real.sum(-1).clamp_min(1e-8) / eff_rank
            cT = (1.0 - self.eps) * (cT / trT.view(-1, 1, 1)) + self.eps * eye_m + P_c
            cE = (1.0 - self.eps) * (cE / trE.view(-1, 1, 1)) + self.eps * eye_m + P_c

            def _hpd_log(H):
                ev, U = torch.linalg.eigh(0.5 * (H + H.conj().transpose(-1, -2)))
                return torch.matmul(U * torch.log(ev.real.clamp_min(1e-6)).unsqueeze(-2).to(U.dtype), U.conj().transpose(-1, -2))

            def _hpd_inv_sqrt(H):
                ev, U = torch.linalg.eigh(0.5 * (H + H.conj().transpose(-1, -2)))
                return torch.matmul(U * ev.real.clamp_min(1e-6).rsqrt().unsqueeze(-2).to(U.dtype), U.conj().transpose(-1, -2))

            def _hpd_exp(S):
                ev, U = torch.linalg.eigh(0.5 * (S + S.conj().transpose(-1, -2)))
                return torch.matmul(U * torch.exp(ev.real.clamp(-10, 10)).unsqueeze(-2).to(U.dtype), U.conj().transpose(-1, -2))

            # Real-symmetric reference Re(M)^{-1/2} strictly preserves the real SPD subspace
            # so zero-lag volume-conduction mixtures produce identically zero Im(log H_hat).
            def _real_sym_inv_sqrt(M_c: torch.Tensor) -> torch.Tensor:
                M_re = 0.5 * (M_c.real + M_c.real.transpose(-1, -2))
                ev, U = torch.linalg.eigh(M_re)
                W = torch.matmul(U * ev.clamp_min(1e-6).rsqrt().unsqueeze(-2), U.transpose(-1, -2))
                return W.to(torch.complex128)

            mT = _hpd_exp(_hpd_log(cT).mean(dim=0, keepdim=True))
            invT = _real_sym_inv_sqrt(mT)
            tT = _hpd_log(invT @ cT @ invT)
            tE_zs = _hpd_log(invT @ cE @ invT)

            mE = _hpd_exp(_hpd_log(cE).mean(dim=0, keepdim=True))
            invE = _real_sym_inv_sqrt(mE)
            tE_rpa = _hpd_log(invE @ cE @ invE)

            ftr_l.append(hpd_tangent_vectorize(tT).numpy())
            fzs_l.append(hpd_tangent_vectorize(tE_zs).numpy())
            frpa_l.append(hpd_tangent_vectorize(tE_rpa).numpy())

        ftr = np.concatenate(ftr_l, axis=1)
        fzs = np.concatenate(fzs_l, axis=1)
        frpa = np.concatenate(frpa_l, axis=1)
        mu = ftr.mean(axis=0, keepdims=True)
        sd = np.where(ftr.std(axis=0, keepdims=True) < 1e-6, 1.0, ftr.std(axis=0, keepdims=True))
        return ((ftr - mu) / sd).astype(np.float32), ((fzs - mu) / sd).astype(np.float32), ((frpa - mu) / sd).astype(np.float32)

    def fit_predict_proba(
        self,
        X_tr: np.ndarray,
        y_tr: np.ndarray,
        X_te: np.ndarray,
        sensor_coords: torch.Tensor,
        use_rpa: bool = True,
    ) -> np.ndarray:
        """Fit exact dual-Gram L2 classifier on source trials and return target probabilities (zero target labels)."""
        L_p, P_perp, _ = build_lowdin_stiefel_polar_frame(sensor_coords, sigma=self.sigma)
        eff_rank = float(min(X_tr.shape[1], L_p.shape[0]))
        f_tr_all, f_zs_all, f_rpa_all = [], [], []
        for lo, hi in self.DEFAULT_FIBERS:
            zT = torch.einsum("mc,nct->nmt", L_p, torch.from_numpy(self._filter(X_tr, lo, hi)).float())
            zE = torch.einsum("mc,nct->nmt", L_p, torch.from_numpy(self._filter(X_te, lo, hi)).float())
            a, b, c = self._band_hpd_features(zT, zE, P_perp, eff_rank)
            f_tr_all.append(a)
            f_zs_all.append(b)
            f_rpa_all.append(c)

        A = np.concatenate(f_tr_all, axis=1).astype(np.float64)
        B = np.concatenate(f_rpa_all if use_rpa else f_zs_all, axis=1).astype(np.float64)
        G = A @ A.T
        w, U = np.linalg.eigh(0.5 * (G + G.T))
        keep = w > 1e-8
        w, U = w[keep], U[:, keep]
        sq = np.sqrt(w)
        Ztr = U * sq[None, :]
        Zte = (B @ A.T) @ (U / sq[None, :])

        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        best_c, best_sc = 10.0, -1
        for c_cand in (1.0, 5.0, 15.0, 40.0):
            ok = 0
            for ti, vi in skf.split(Ztr, y_tr):
                clf = LogisticRegression(C=c_cand, solver="lbfgs", max_iter=300).fit(Ztr[ti], y_tr[ti])
                ok += int((clf.predict(Ztr[vi]) == y_tr[vi]).sum())
            if ok > best_sc:
                best_sc, best_c = ok, c_cand
        clf = LogisticRegression(C=best_c, solver="lbfgs", max_iter=400).fit(Ztr, y_tr)
        return clf.predict_proba(Zte).astype(np.float32)


# ==============================================================================
# Branch B2: Complex Stiefel Phase-Steering Network (~44.9K Params)
# ==============================================================================

class DualViewHPDBN(nn.Module):
    """View-separated Hermitian tangent-space BatchNorm on H++(d) (Raw vs. Whitened)."""

    def __init__(self, n_fibers: int = 8, n_wins: int = 4, d: int = 8, momentum: float = 0.1):
        super().__init__()
        self.momentum = momentum
        self.current_view = 0
        self.register_buffer("running_mean_re", torch.zeros(2, n_fibers, n_wins, d, d))
        self.register_buffer("running_mean_im", torch.zeros(2, n_fibers, n_wins, d, d))
        self.register_buffer("running_var", torch.ones(2, n_fibers, n_wins, 1, 1))
        self.log_scale = nn.Parameter(torch.zeros(1, n_fibers, n_wins, 1, 1))
        self.bias_re = nn.Parameter(torch.zeros(1, n_fibers, n_wins, d, d))
        self.bias_im = nn.Parameter(torch.zeros(1, n_fibers, n_wins, d, d))

    def forward(self, S: torch.Tensor) -> torch.Tensor:
        v = self.current_view
        if self.training:
            m_re = S.real.mean(dim=0)
            m_im = S.imag.mean(dim=0)
            var = ((S.real - m_re.unsqueeze(0)).pow(2) + (S.imag - m_im.unsqueeze(0)).pow(2)).mean(
                dim=(0, -2, -1), keepdim=True
            ).squeeze(0).clamp_min(1e-4)
            with torch.no_grad():
                mom = self.momentum
                self.running_mean_re[v].mul_(1.0 - mom).add_(mom * m_re)
                self.running_mean_im[v].mul_(1.0 - mom).add_(mom * m_im)
                self.running_var[v].mul_(1.0 - mom).add_(mom * var)
            use_re, use_im, use_var = m_re, m_im, var
        else:
            use_re = self.running_mean_re[v]
            use_im = self.running_mean_im[v]
            use_var = self.running_var[v].clamp_min(1e-4)

        inv_sd = torch.rsqrt(use_var).unsqueeze(0)
        sc = torch.exp(self.log_scale.clamp(-1.5, 1.5))
        b_re = 0.5 * (self.bias_re + self.bias_re.transpose(-1, -2))
        b_im = 0.5 * (self.bias_im - self.bias_im.transpose(-1, -2))
        return torch.complex(
            (S.real - use_re.unsqueeze(0)) * inv_sd * sc + b_re,
            (S.imag - use_im.unsqueeze(0)) * inv_sd * sc + b_im,
        )


class PICNOB2ComplexStiefelNet(nn.Module):
    """Differentiable Complex Stiefel HPD Phase-Steering Network (~44.9K params) using Eq. (6) Daleckii--Krein derivatives."""

    def __init__(self, n_fibers: int = 8, n_wins: int = 4, n_anchors: int = 24, d_out: int = 8, n_classes: int = 4, dropout: float = 0.60):
        super().__init__()
        self.n_fibers = n_fibers
        self.n_anchors = n_anchors
        self.d_out = d_out
        self.fib_dim = (n_wins + 2) * (d_out * d_out)
        self.total_dim = n_fibers * self.fib_dim

        W_re = torch.empty(n_fibers, d_out, n_anchors)
        W_im = torch.empty(n_fibers, d_out, n_anchors)
        for b in range(n_fibers):
            nn.init.orthogonal_(W_re[b])
            nn.init.normal_(W_im[b], std=0.15)
        self.W_re = nn.Parameter(W_re)
        self.W_im = nn.Parameter(W_im)
        self.hpd_bn = DualViewHPDBN(n_fibers=n_fibers, n_wins=n_wins, d=d_out)
        self.fib_log_gain = nn.Parameter(torch.zeros(1, n_fibers, 1))
        self.view_logit = nn.Parameter(torch.full((1, n_fibers, 1), 0.7))
        self.tan_norm = nn.LayerNorm(self.fib_dim)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(self.total_dim, n_classes)
        self.head_raw = nn.Linear(self.total_dim, n_classes)
        self.head_rest = nn.Linear(self.total_dim, n_classes)

    def _encode_hpd(self, H: torch.Tensor, W_c: torch.Tensor, view_id: int) -> torch.Tensor:
        B, F_b = H.shape[0], H.shape[1]
        W_exp = W_c.view(1, F_b, 1, self.d_out, self.n_anchors)
        Hp = torch.matmul(torch.matmul(W_exp, H), W_exp.conj().transpose(-1, -2))
        S = hermitian_log_eig(Hp, eps=1e-4)
        self.hpd_bn.current_view = view_id
        S = self.hpd_bn(S)
        v1 = S[:, :, 1] - S[:, :, 0]
        v2 = S[:, :, 2] - S[:, :, 1]
        S_all = torch.cat([S, v1.unsqueeze(2), v2.unsqueeze(2)], dim=2)
        return self.tan_norm(hpd_tangent_vectorize(S_all).reshape(B, F_b, -1))

    def forward(self, H_raw: torch.Tensor, H_rest: torch.Tensor, return_aux: bool = False):
        W_c = complex_stiefel_project(self.W_re, self.W_im)
        v_raw = self._encode_hpd(H_raw, W_c, view_id=0)
        v_rest = self._encode_hpd(H_rest, W_c, view_id=1)
        g_v = torch.sigmoid(self.view_logit)
        gain = F.softmax(self.fib_log_gain, dim=1) * float(self.n_fibers)
        f_mix = (((1.0 - g_v) * v_raw + g_v * v_rest) * gain).reshape(H_raw.shape[0], -1)
        lg = self.head(self.drop(f_mix))
        if return_aux:
            return lg, {
                "logits_raw": self.head_raw(self.drop((v_raw * gain).reshape(H_raw.shape[0], -1))),
                "logits_rest": self.head_rest(self.drop((v_rest * gain).reshape(H_raw.shape[0], -1))),
            }
        return lg


# ==============================================================================
# Branch B3: Dual-Field Spectral-Envelope & MRCP Network (~83.7K Params)
# ==============================================================================

class PICNOB3DualFieldEnvNet(nn.Module):
    """
    Montage-invariant (3-128 ch) Dual-Field [V, J_r] Spectral-Envelope & MRCP Network (Branch B3).
    Operates at 250 Hz on canonical dual electromagnetic fields from Propositions 1 & 2.
    """

    def __init__(self, n_classes: int = 4, n_anchors: int = 24, f_env: int = 24, f_mrcp: int = 16, dropout: float = 0.50):
        super().__init__()
        self.n_anchors = n_anchors
        self.frontend = PolarDualFieldFrontend(n_anchors=n_anchors)

        # Pathway A: Square-law log-envelope (phase-invariant ERD/ERS)
        self.env_tconv = nn.Conv2d(2, f_env, kernel_size=(1, 51), padding=(0, 25), bias=False)
        self.env_tbn = DualViewBN2d(f_env)
        self.env_sconv = nn.Conv2d(f_env, f_env * 2, kernel_size=(n_anchors, 1), groups=f_env, bias=False)
        self.env_sbn = DualViewBN1d(f_env * 2)
        self.env_pool = nn.AvgPool1d(kernel_size=65, stride=32, padding=32)
        self.env_lbn = DualViewBN1d(f_env * 2)
        self.env_drop = nn.Dropout(dropout)

        # Pathway B: Dilated residual TCN (phase-locked slow MRCP)
        self.mrcp_tconv = nn.Conv2d(2, f_mrcp, kernel_size=(1, 63), padding=(0, 31), bias=False)
        self.mrcp_tbn = DualViewBN2d(f_mrcp)
        self.mrcp_sconv = nn.Conv2d(f_mrcp, f_mrcp * 2, kernel_size=(n_anchors, 1), groups=f_mrcp, bias=False)
        self.mrcp_sbn = DualViewBN1d(f_mrcp * 2)
        self.mrcp_pool1 = nn.AvgPool1d(kernel_size=8, stride=8)
        self.mrcp_drop1 = nn.Dropout(dropout)
        self.mrcp_d1 = nn.Conv1d(f_mrcp * 2, f_mrcp * 2, kernel_size=9, padding=8, dilation=2, bias=False)
        self.mrcp_dbn1 = DualViewBN1d(f_mrcp * 2)
        self.mrcp_d2 = nn.Conv1d(f_mrcp * 2, f_mrcp * 2, kernel_size=9, padding=16, dilation=4, bias=False)
        self.mrcp_dbn2 = DualViewBN1d(f_mrcp * 2)
        self.mrcp_pool2 = nn.AvgPool1d(kernel_size=4, stride=4)
        self.mrcp_drop2 = nn.Dropout(dropout)

        # Temporal mixing & trial-adaptive view gate
        self.mix_conv = nn.Conv1d(f_env * 2 + f_mrcp * 2, 36, kernel_size=3, padding=1, bias=False)
        self.mix_bn = DualViewBN1d(36)
        self.mix_drop = nn.Dropout(dropout)
        self.out_pool = nn.AdaptiveAvgPool1d(12)
        self.feat_dim = 36 * 12
        self.view_gate = TrialAdaptiveViewGate(self.feat_dim, hidden_dim=32)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(self.feat_dim, n_classes)
        self.head_raw = nn.Linear(self.feat_dim, n_classes)
        self.head_ea = nn.Linear(self.feat_dim, n_classes)
        self._bns = [m for m in self.modules() if isinstance(m, (DualViewBN1d, DualViewBN2d))]

    def _set_view(self, view_id: int) -> None:
        for m in self._bns:
            m.current_view = view_id

    def _encode_view(self, x: torch.Tensor, sensor_coords: torch.Tensor, adapt_stats: bool = False) -> torch.Tensor:
        field = self.frontend(x, sensor_coords)  # (B, 2, 24, T)
        he = self.env_tbn(self.env_tconv(field), adapt_stats=adapt_stats)
        he = self.env_sbn(self.env_sconv(he).squeeze(2), adapt_stats=adapt_stats)
        he = torch.log(self.env_pool(he * he).clamp_min(1e-5))
        he = self.env_drop(self.env_lbn(he, adapt_stats=adapt_stats))

        hm = self.mrcp_tbn(self.mrcp_tconv(field), adapt_stats=adapt_stats)
        hm = F.elu(self.mrcp_sbn(self.mrcp_sconv(hm).squeeze(2), adapt_stats=adapt_stats))
        hm = self.mrcp_drop1(self.mrcp_pool1(hm))
        hd = F.elu(self.mrcp_dbn1(self.mrcp_d1(hm), adapt_stats=adapt_stats))
        hd = F.elu(self.mrcp_dbn2(self.mrcp_d2(hd), adapt_stats=adapt_stats))
        hm = self.mrcp_drop2(self.mrcp_pool2(hm + hd))

        L_min = min(he.shape[-1], hm.shape[-1])
        if he.shape[-1] != L_min:
            he = F.interpolate(he, size=L_min, mode="linear", align_corners=False)
        if hm.shape[-1] != L_min:
            hm = F.interpolate(hm, size=L_min, mode="linear", align_corners=False)

        h_mix = self.mix_drop(F.elu(self.mix_bn(self.mix_conv(torch.cat([he, hm], dim=1)), adapt_stats=adapt_stats)))
        return self.out_pool(h_mix).reshape(h_mix.shape[0], -1)

    def forward(self, x_raw: torch.Tensor, x_ea: torch.Tensor, sensor_coords: torch.Tensor, adapt_stats: bool = False) -> torch.Tensor:
        self._set_view(0)
        f_r = self._encode_view(x_raw, sensor_coords, adapt_stats=adapt_stats)
        self._set_view(1)
        f_e = self._encode_view(x_ea, sensor_coords, adapt_stats=adapt_stats)
        self._set_view(0)
        f_fused, _ = self.view_gate(f_r, f_e)
        return self.head(self.drop(f_fused))


# ==============================================================================
# Branch B4: Closed Lie-Algebra Matrix State-Space Network (~55K Params)
# ==============================================================================

class _ClosedMatrixLieSSMCore(nn.Module):
    """
    Structure-preserving matrix-valued Selective State-Space Model strictly closed inside sym(d).
    Evolves K parallel symmetric matrix states H_t in sym(d) directly:
        Omega_t = 0.5 * (Delta_t 1^T + 1 Delta_t^T) * A_sym   (symmetric positive decay)
        A_bar_t = exp(-Omega_t) in (0, 1)^{d x d}             (symmetric ZOH transition)
        H_t     = A_bar_t * H_{t-1} + (1 - A_bar_t) * S_t     (closed in sym(d) for all t)
    """

    def __init__(self, dim: int, n_modes: int = 4, dt_min: float = 0.05, dt_max: float = 1.0):
        super().__init__()
        self.dim = dim
        self.n_modes = n_modes
        hidden = max(dim, 16)
        self.dt_net = nn.Sequential(
            nn.LayerNorm(dim + 3),
            nn.Linear(dim + 3, hidden),
            nn.SiLU(),
            nn.Linear(hidden, n_modes * dim),
        )
        dt_init = torch.exp(
            torch.linspace(math.log(dt_min), math.log(dt_max), n_modes).unsqueeze(1).repeat(1, dim)
        ).reshape(-1)
        inv_dt = dt_init + torch.log(-torch.expm1(-dt_init))
        with torch.no_grad():
            nn.init.normal_(self.dt_net[-1].weight, std=0.02)
            self.dt_net[-1].bias.copy_(inv_dt)
        mode_scales = torch.linspace(0.5, 2.5, n_modes).view(n_modes, 1, 1)
        self.A_raw = nn.Parameter(torch.log(mode_scales).repeat(1, dim, dim))
        self.mode_weights = nn.Parameter(torch.ones(n_modes) / float(n_modes))

    def _invariants(self, S: torch.Tensor) -> torch.Tensor:
        d = S.shape[-1]
        scale = float(d) ** 0.5
        diag_p = S.diagonal(dim1=-2, dim2=-1)
        e_t = torch.linalg.matrix_norm(S, ord="fro", dim=(-2, -1)) / scale
        diff = torch.zeros_like(S)
        diff[:, 1:] = S[:, 1:] - S[:, :-1]
        v_t = torch.linalg.matrix_norm(diff, ord="fro", dim=(-2, -1)) / scale
        l_t = diag_p.mean(dim=-1)
        return torch.cat([diag_p, e_t.unsqueeze(-1), v_t.unsqueeze(-1), l_t.unsqueeze(-1)], dim=-1)

    def forward(self, S: torch.Tensor) -> torch.Tensor:
        # S: (B, L, d, d) symmetric matrices in sym(d)
        B, L, d, _ = S.shape
        K = self.n_modes
        dt = F.softplus(self.dt_net(self._invariants(S))).clamp(1e-4, 3.0).view(B, L, K, d)
        dt_sym = 0.5 * (dt.unsqueeze(-1) + dt.unsqueeze(-2))
        A_sym = torch.exp((0.5 * (self.A_raw + self.A_raw.transpose(-1, -2))).clamp(-4.0, 3.0))
        a_bar = torch.exp(-dt_sym * A_sym.view(1, 1, K, d, d))
        b_bar = (1.0 - a_bar) * S.unsqueeze(2)
        h = torch.zeros(B, K, d, d, device=S.device, dtype=S.dtype)
        ys = []
        for t in range(L):
            h = a_bar[:, t] * h + b_bar[:, t]
            ys.append(h)
        H_modes = torch.stack(ys, dim=1)
        w = F.softmax(self.mode_weights, dim=0).view(1, 1, K, 1, 1)
        H_out = (H_modes * w).sum(dim=2)
        return 0.5 * (H_out + H_out.transpose(-1, -2))


class _BidirectionalMatrixLieSSM(nn.Module):
    """Bidirectional closed Lie-algebra Matrix SSM in sym(d) with symmetric congruence refinement."""

    def __init__(self, dim: int, n_modes: int = 4):
        super().__init__()
        self.fwd = _ClosedMatrixLieSSMCore(dim=dim, n_modes=n_modes)
        self.bwd = _ClosedMatrixLieSSMCore(dim=dim, n_modes=n_modes)
        self.U_mix = nn.Parameter(torch.eye(dim))
        self.res_alpha = nn.Parameter(torch.tensor(0.25))

    def forward(self, S: torch.Tensor) -> torch.Tensor:
        H_f = self.fwd(S)
        H_b = torch.flip(self.bwd(torch.flip(S, dims=[1])), dims=[1])
        H = 0.5 * (H_f + H_b)
        U = F.normalize(self.U_mix, p=2, dim=0)
        H_cong = torch.matmul(torch.matmul(U.T, H), U)
        H_out = H + self.res_alpha * H_cong
        return 0.5 * (H_out + H_out.transpose(-1, -2))


class PICNOB4ClosedLieSSMNet(nn.Module):
    """
    Montage-invariant Closed Lie-Algebra Matrix State-Space Network (~55K params, Branch B4):
    Polar projection -> multi-scale temporal filtering -> sliding-window SPD (global + coarse + fine)
    -> BiMap(36->18) -> ReEig -> LogSPD -> Bidirectional Closed MatrixLieSSM strictly in sym(18),
    paired with a 4-band physiological SPD stream (mu, low-beta, high-beta, gamma).
    """

    def __init__(
        self,
        n_classes: int = 4,
        n_anchors: int = 24,
        n_modes: int = 36,
        bimap_dim: int = 18,
        fb_bimap_dim: int = 11,
        dropout: float = 0.45,
    ):
        super().__init__()
        self.n_anchors = n_anchors
        self.n_modes = n_modes
        self.bimap_dim = bimap_dim
        self.fb_bimap_dim = fb_bimap_dim
        self.vec_dim = bimap_dim * (bimap_dim + 1) // 2       # 171
        self.fb_vec_dim = 4 * (fb_bimap_dim * (fb_bimap_dim + 1) // 2)  # 4 * 66 = 264
        self.out_dim = 3 * self.vec_dim + self.fb_vec_dim     # 513 + 264 = 777

        self.register_buffer("anchor_coords", get_standard_1005_sphere_coords(CANONICAL_SENSORIMOTOR_24[:n_anchors]))
        self.tconv = nn.Conv2d(1, 12, kernel_size=(1, 25), padding=(0, 12), bias=False)
        self.mode_mix = nn.Conv1d(12 * n_anchors, n_modes, kernel_size=1, bias=False)
        self.mode_bn = DualViewBN1d(n_modes)

        W = torch.empty(n_modes, bimap_dim)
        nn.init.orthogonal_(W)
        self.bimap_w = nn.Parameter(W)
        self.lie_ssm_coarse = _BidirectionalMatrixLieSSM(dim=bimap_dim, n_modes=4)
        self.lie_ssm_fine = _BidirectionalMatrixLieSSM(dim=bimap_dim, n_modes=4)

        # 4-band physiological SPD stream (mu, beta_L, beta_H, gamma)
        self.fb_tconv = nn.Conv2d(1, 4, kernel_size=(1, 31), padding=(0, 15), bias=False)
        W_fb = torch.empty(4, n_anchors, fb_bimap_dim)
        for b in range(4):
            nn.init.orthogonal_(W_fb[b])
        self.fb_bimap_w = nn.Parameter(W_fb)

        geo_blocks = [self.vec_dim] * 3 + [self.fb_vec_dim // 4] * 4
        self.view_gate = BlockSummaryViewGate(geo_blocks, hidden_dim=24)
        self.norm = nn.LayerNorm(self.out_dim)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(self.out_dim, n_classes)
        self.head_raw = nn.Linear(self.out_dim, n_classes)
        self.head_ea = nn.Linear(self.out_dim, n_classes)

    @staticmethod
    def _window_covs(h: torch.Tensor, win: int, stride: int) -> torch.Tensor:
        T = h.shape[-1]
        win = min(win, T)
        stride = max(1, min(stride, max(1, T - win))) if T > win else win
        wins = h.unfold(-1, win, stride).transpose(-3, -2)  # (B, L, D, win)
        wins = wins - wins.mean(dim=-1, keepdim=True)
        cov = torch.matmul(wins, wins.transpose(-1, -2)) / float(max(win - 1, 1))
        tr = cov.diagonal(dim1=-2, dim2=-1).sum(-1, keepdim=True).unsqueeze(-1)
        eye = torch.eye(cov.shape[-1], device=h.device, dtype=h.dtype)
        return 0.95 * (cov / (tr / float(cov.shape[-1])).clamp_min(1e-4)) + 0.05 * eye + 1e-4 * eye

    def _encode_view(self, x: torch.Tensor, sensor_coords: torch.Tensor, view_id: int, adapt_stats: bool = False) -> torch.Tensor:
        L_p, _, _ = build_lowdin_stiefel_polar_frame(
            sensor_coords.to(x.device, x.dtype), self.anchor_coords.to(x.device, x.dtype), sigma=0.22
        )
        v = torch.einsum("mc,bct->bmt", L_p, x)  # (B, 24, T)

        # Broadband 36-mode stream -> Global, Coarse, and Fine SPD trajectories in sym(18)
        h = self.tconv(v.unsqueeze(1)).reshape(x.shape[0], -1, x.shape[-1])
        self.mode_bn.current_view = view_id
        h = F.elu(self.mode_bn(self.mode_mix(h), adapt_stats=adapt_stats))
        W = F.normalize(self.bimap_w, p=2, dim=0)

        def _proj_log(cov: torch.Tensor) -> torch.Tensor:
            c_b = torch.matmul(torch.matmul(W.T, cov), W)
            return spd_log(0.5 * (c_b + c_b.transpose(-1, -2)), eps=1e-4)

        S_g = _proj_log(self._window_covs(h, win=h.shape[-1], stride=h.shape[-1]))[:, 0]
        S_c = self.lie_ssm_coarse(_proj_log(self._window_covs(h, win=350, stride=100))).mean(dim=1)
        S_f = self.lie_ssm_fine(_proj_log(self._window_covs(h, win=200, stride=100))).mean(dim=1)

        # 4-band physiological SPD stream -> sym(11)
        h_fb = self.fb_tconv(v.unsqueeze(1))  # (B, 4, 24, T)
        fb_vecs = []
        for b in range(4):
            cov_b = self._window_covs(h_fb[:, b], win=h.shape[-1], stride=h.shape[-1])[:, 0]
            Wb = F.normalize(self.fb_bimap_w[b], p=2, dim=0)
            c_fb = torch.matmul(torch.matmul(Wb.T, cov_b), Wb)
            fb_vecs.append(sym_to_vec(spd_log(0.5 * (c_fb + c_fb.transpose(-1, -2)), eps=1e-4)))

        return torch.cat([sym_to_vec(S_g), sym_to_vec(S_c), sym_to_vec(S_f)] + fb_vecs, dim=-1)

    def forward(self, x_raw: torch.Tensor, x_ea: torch.Tensor, sensor_coords: torch.Tensor, adapt_stats: bool = False, return_aux: bool = False):
        f_r = self._encode_view(x_raw, sensor_coords, view_id=0, adapt_stats=adapt_stats)
        f_e = self._encode_view(x_ea, sensor_coords, view_id=1, adapt_stats=adapt_stats)
        f_mix, _ = self.view_gate(f_r, f_e)
        fn = self.norm(f_mix)
        lg = self.head(self.drop(fn))
        if return_aux:
            return lg, {
                "logits_raw": self.head_raw(self.drop(self.norm(f_r))),
                "logits_ea": self.head_ea(self.drop(self.norm(f_e))),
            }
        return lg
