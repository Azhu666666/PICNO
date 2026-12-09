# PICNO: Polar-Isometric Cortical Neural Operators on $\mathbb{S}^2 \times \mathcal{H}_{++}(M)^B$

[![Manuscript](https://img.shields.io/badge/Manuscript-IEEE%20TPAMI%20(Under%20Review)-00629B.svg)](#citation)
[![Montage](https://img.shields.io/badge/EEG%20Montage-3--128%20Channels%20(Fixed%20Weights)-2E7D32.svg)](#quick-verification-zero-dataset-required)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C.svg)](requirements.txt)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Official open-source implementation accompanying the manuscript:

> **Polar-Isometric Cortical Neural Operators on $\mathbb{S}^2 \times \mathcal{H}_{++}(M)^B$ for Montage-Invariant Motor Imagery Decoding**  
> **Jiapeng Zhu**, School of Software, Henan University, Kaifeng 475004, China (`2510250178@henu.edu.cn` | ORCID: [0009-0009-3308-2261](https://orcid.org/0009-0009-3308-2261))

<p align="center">
  <img src="docs/fig_picno_overview.png" alt="PICNO End-to-End Architecture Overview" width="100%">
</p>

---

## Core Mathematical Contributions

PICNO is a compact, inverse-physics geometric operator framework for arbitrary-montage (3 to 128 channels) motor imagery EEG decoding with fixed parameters and zero architectural retraining. It connects three formal propositions in sequence:

1. **Proposition 1 (Lowdin-Stiefel Polar-Isometric Spherical Frame, $L_{\mathrm{polar}} = U V^\top$):** Eliminates spherical interpolation ill-conditioning ($\kappa(K_{\mathrm{gauss}}) = 191.34 \to \kappa_r(L_{\mathrm{polar}}) \equiv 1.0000$), preserving within-montage Affine-Invariant Riemannian Metric (AIRM) distances identically for full-column-rank montages $C \le M$ down to 3-channel sparsity via orthogonal-complement identity anchoring $P_\perp = I_M - U U^\top$, while remaining non-expansive for dense caps ($C > M$).
2. **Proposition 2 (Parameter-Free Spherical Surface CSD, $\Delta_{\mathbb{S}^2}^{(0.85)} = I_{24} - 0.85 D^{-1} W_{\mathrm{geo}}$):** Operates on fixed canonical sensorimotor anchors independently of acquisition hardware, attenuating the uniform volume-conduction common mode by $6.67\times$ relative to focal dipoles while preserving a bounded composite condition number $\kappa_r(\Delta_{\mathbb{S}^2}^{(0.85)} L_{\mathrm{polar}}) = 6.05 \le 12.33$ and elevating nine-subject grand-average C3/C4 focal contrast by $+35.3\%$.
3. **Proposition 3 (Real-Reference Complex HPD Spectral Fiber Bundle & Daleckii--Krein Differentiation):** Lifts dual electromagnetic fields $[V, J_r]$ onto $\mathcal{H}_{++}(24)^8$ and whitens via the real-symmetric reference $\Re(M)^{-1/2}$ (guaranteeing $0.00$ vs. $1.53$ imaginary leakage under instantaneous real mixtures), orthogonally separating spatial amplitude ($\mathfrak{sym}(24)$) from zero-lag-immune traveling phase waves ($\mathfrak{so}(24)$), paired with phase-gauge-invariant Daleckii--Krein derivatives ($1.74 \times 10^{-9}$ finite-difference agreement).

---

## Quick Verification (Zero Dataset Required, Pure CPU)

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Verify Propositions 1 to 3 & Cross-Hardware Montage Invariance

Verifies exact condition-number elimination ($\kappa: 191.34 \to 1.0000$), within-montage AIRM preservation ($22, 13, 3$ ch), overdetermined non-expansive contraction ($62$ ch), Proposition 2 CSD spectral & composite bounds ($\kappa_r = 6.05 \le 12.33$), Proposition 3 real-reference leakage elimination and Daleckii--Krein analytical gradient accuracy ($< 10^{-8}$), fixed-weight forward execution of B1/B2/B3/B4 across $62 \to 22 \to 13 \to 3$ channels, and Eq. (7) Log-PoE fusion:

```bash
python verify_theorems_and_montage.py
```

### 3. Reproduce Full End-to-End Single-Trial ($B=1$) Pure-CPU Latency (Table 6)

```bash
python scripts/benchmark_latency.py
# Optional GPU comparison:
python scripts/benchmark_latency.py --include-cuda
```

### 4. Leakage-Free BCI Competition IV 2a Evaluation (Zero-Neural-Parameter PICNO-B1)

Run the synthetic smoke test without downloading data, or point directly to the official public BCI Competition IV 2a `.gdf` and `.mat` label directories (supports both `offline` and strict hardware-causal unidirectional `sosfilt` modes):

```bash
# Synthetic smoke check (zero dataset required):
python scripts/eval_bci2a_analytic_b1.py --demo

# Official public BCI Competition IV 2a evaluation:
python scripts/eval_bci2a_analytic_b1.py --gdf_dir /path/to/BCICIV_2a_gdf --label_dir /path/to/true_labels --mode offline
python scripts/eval_bci2a_analytic_b1.py --gdf_dir /path/to/BCICIV_2a_gdf --label_dir /path/to/true_labels --mode causal
```

---

## Key Empirical Summary (100% Public Datasets, Unified PICNO-3, Zero Shift-TTA)

All controlled evaluations separate explicit unsupervised tiers (`SrcOnly`, `Align`, `Align+TTA`) with zero target labels and zero test-set checkpoint peeking:

| Benchmark / Protocol | Hardware | Profile | Params (1s / 3s) | Accuracy (%) |
| :--- | :---: | :---: | :---: | :---: |
| BCI Competition IV 2a (Pure 288 Trials, Offline) | 22-ch | **PICNO-3 Unified** | 139.0K / 417.0K | **86.07 Src / 87.38 Align / 89.24 TTA** (1s: 88.39) |
| BCI-2a Zero-Neural-Parameter Analytical Readout | 22-ch | **PICNO-B1** | 0* | **75.81 Src / 78.36 RPA** (Causal: 81.21) |
| BCI-2a Hardware-Causal Online (`sosfilt`, past-only `[:st]`) | 22-ch | **PICNO-3 Unified** | 139.0K / 417.0K | **85.07 Causal ZS / 88.46 Online** (1s: 87.32) |
| BCI-2a Fair EOG-Free (`4.0-38.0 Hz`, 3 Seeds) | 22-ch | **PICNO-3 Unified** | 139.0K / 417.0K | **81.75 Src / 83.99 TTA** (1s: 83.44) |
| BNCI2015-001 Cross-Session $A \to B$ (3 Seeds) | 13-ch g.tec | **PICNO-3 Unified** | 139.0K / 417.0K | **84.06 EA / 84.69 TTA** (1s: 84.10) |
| BNCI2015-001 12-Subject LOSO (2,400 Trials) | 13-ch g.tec | **PICNO-3 Unified** | 139.0K (1s) | **77.42** |
| OpenBMI-39 5-Fold Cross-Subject (7,800 Trials) | 62-ch BrainAmp | **PICNO-3 Unified** | 139.0K / 417.0K | **82.88 EA / 83.41 TTA** |
| BCI-2a 4-Class LOSO (Matched 288-Trial, 3 Seeds) | 22-ch | **PICNO-3 Neural** | 139.0K / 417.0K | **58.41 Src / 63.35 EA / 68.52 TTA** (1s: 67.63) |
| Cross-Hardware $62 \to 22$ ch (Zero Fine-Tuning) | $62 \to 22$ ch | **PICNO-3 Unified** | 139.0K / 417.0K | **80.21 EA / 82.21 TTA** |
| Cross-Hardware $62 \to 3$ ch (95% Sensors Dropped) | $62 \to 3$ ch | **PICNO-3 Unified** | 139.0K / 417.0K | **68.44 EA / 68.94 TTA** |
| Cross-Hardware $22 \to 62$ ch ($N=39$, 7,800 Trials) | $22 \to 62$ ch | **PICNO-3 Unified** | 139.0K / 417.0K | **68.79 EA / 69.51 TTA** |
| Cross-Hardware $22 \leftrightarrow 13$ ch (Graz $\leftrightarrow$ g.tec) | $22 \leftrightarrow 13$ ch | **PICNO-3 Unified** | 139.0K / 417.0K | **68.17 / 73.46 TTA** (5-Dir Macro: **68.48 / 72.46**) |
| Full End-to-End Single-Trial ($B=1$) Pure-CPU Latency | 16-Thread CPU | **PICNO-3 Unified** | 139.0K / 417.0K | **45.35 ms (1s) / 117.62 ms (3s batched)** ($< 200\,\mathrm{ms}$) |

*\*Zero neural-network weights: parameter-free analytic geometric operators with convex dual-$L_2$ logistic regression. Note: the standalone lightweight reference modules in `picno/branches.py` implement the pure parameter-free $L_{\mathrm{polar}}$ variant (`118.5K` params/seed, matching Table S-VII `pure_lpolar`), while the full benchmark configuration (`139.0K` params/seed) adds optional residual spatial refinement and multi-scale SPDBN affine parameters.*

---

## Public Benchmarks

All experiments exclusively use public datasets with zero proprietary recordings:

- **BCI Competition IV 2a (22-ch, 9 subjects):** https://www.bbci.de/competition/iv/
- **OpenBMI (62-ch, 39 complete dual-session subjects):** http://gigadb.org/dataset/100542
- **BNCI2015-001 (13-ch g.tec, 12 subjects):** Available via MOABB (`BNCI2015_001`)

---

## Repository Layout

```text
PICNO/
├── docs/
│   └── fig_picno_overview.png       # End-to-end architecture overview (Fig. 1)
├── picno/
│   ├── __init__.py
│   ├── spherical_operators.py       # Canonical 24 anchors, Prop. 1 L_polar + P_perp, Prop. 2 CSD
│   ├── complex_hpd.py               # Prop. 3 Real-Ref HPD fibers, Daleckii--Krein autograd, B2 Stiefel
│   ├── branches.py                  # Complete montage-invariant B1, B2, B3, and B4 readout modules
│   └── fusion.py                    # Uniform-prior entropy-weighted Log-PoE (Eq. 7)
├── scripts/
│   ├── benchmark_latency.py         # Full E2E single-trial (B=1) pure-CPU / CUDA latency benchmark (Table 6)
│   └── eval_bci2a_analytic_b1.py    # Leakage-free BCI IV 2a offline & causal sosfilt B1 evaluation
├── verify_theorems_and_montage.py   # Zero-dataset pure-CPU verification suite for Propositions 1-3
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

---

## Citation

If you find PICNO useful in your research, please cite:

```bibtex
@article{zhu2026picno,
  title   = {Polar-Isometric Cortical Neural Operators on $\mathbb{S}^2 \times \mathcal{H}_{++}(M)^B$ for Montage-Invariant Motor Imagery Decoding},
  author  = {Zhu, Jiapeng},
  journal = {arXiv preprint / Submitted to IEEE Transactions on Pattern Analysis and Machine Intelligence},
  year    = {2026}
}
```

## License

Released under the [MIT License](LICENSE). Copyright (c) 2026 Jiapeng Zhu.
