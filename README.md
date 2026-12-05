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

PICNO is a compact, physics-informed geometric framework for arbitrary-montage (3 to 128 channels) motor imagery EEG decoding with fixed parameters and zero architectural retraining. It connects three formal constructions in a single physical chain:

1. **Theorem 1 (Lowdin-Stiefel Polar-Isometric Spherical Frame, $L_{\mathrm{polar}} = U V^\top$):** Eliminates spherical interpolation ill-conditioning ($\kappa(K_{\mathrm{gauss}}) = 191.34 \to \kappa_r(L_{\mathrm{polar}}) \equiv 1.0000$), preserving Affine-Invariant Riemannian Metric (AIRM) distances identically for $C \le M$ down to 3-channel sparsity via orthogonal-complement identity anchoring $P_\perp = I_M - U U^\top$, and guaranteeing non-expansive contraction for dense caps ($C > M$).
2. **Theorem 2 (Parameter-Free Spherical Surface CSD, $\Delta_{\mathbb{S}^2} = I_{24} - 0.85 D^{-1} W_{\mathrm{geo}}$):** Operates on fixed canonical sensorimotor anchors independently of acquisition hardware, attenuating global volume conduction by at least $6.67\times$ and elevating nine-subject grand-average C3/C4 focal contrast by $+35.3\%$.
3. **Theorem 3 (Complex HPD Spectral Fiber Bundle & Daleckii-Krein Differentiation):** Lifts dual electromagnetic fields $[V, J_r]$ onto $\mathcal{H}_{++}(24)^8$, orthogonally separating spatial amplitude ($\mathfrak{sym}(24)$) from volume-conduction-immune non-zero-lag phase waves ($\mathfrak{so}(24)$), differentiated end-to-end via phase-gauge-invariant Daleckii-Krein derivatives ($< 10^{-8}$ relative finite-difference error).

---

## Quick Verification (Zero Dataset Required, Pure CPU)

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Verify Theorems 1 to 3 & Cross-Hardware Montage Invariance

Verifies exact condition-number elimination ($\kappa: 191.34 \to 1.0000$), Case A exact AIRM preservation ($22, 13, 3$ ch), Case B non-expansive contraction ($62$ ch), Theorem 2 CSD spectral bounds ($\ge 6.67\times$), Theorem 3 Daleckii-Krein analytical gradient accuracy ($< 10^{-8}$), fixed-weight forward execution of B2/B3/B4 across $62 \to 22 \to 13 \to 3$ channels, and Eq. (5) Log-PoE fusion:

```bash
python verify_theorems_and_montage.py
```

### 3. Reproduce Single-Trial ($B=1$) Pure-CPU Latency (Table 6)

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

## Key Empirical Summary (100% Public Datasets, Single-Shot Blind Evaluation)

| Benchmark / Protocol | Hardware | Profile | Neural Params | Accuracy (%) |
| :--- | :---: | :---: | ---: | ---: |
| BCI Competition IV 2a (Pure 288 Trials, Offline) | 22-ch | **PICNO-4 / PICNO-3** | 181.6K / 139.0K | **89.85 / 88.89** |
| BCI-2a Zero-Neural-Parameter Analytical Readout | 22-ch | **PICNO-B1** | 0* | **76.27 ZS / 81.02 TTA** |
| BCI-2a Hardware-Causal Online (`sosfilt`, 3 Seeds) | 22-ch | **PICNO-3 Unified** | 139.0K | **85.73 ZS / 87.46 Online** |
| BCI-2a Strict EOG-Free (`4.0-38.0 Hz`, 3 Seeds) | 22-ch | **PICNO-3 Unified** | 139.0K | **83.29 ZS / 85.07 TTA** |
| BNCI2015-001 Cross-Session $A \to B$ (3 Seeds) | 13-ch g.tec | **PICNO-3 Unified** | 139.0K | **84.06 ZS / 84.69 TTA** |
| BNCI2015-001 12-Subject LOSO (2,400 Trials) | 13-ch g.tec | **PICNO-3 Unified** | 139.0K | **77.42** |
| OpenBMI-39 5-Fold Cross-Subject (7,800 Trials) | 62-ch BrainAmp | **PICNO-3 Unified** | 139.0K | **82.88 EA / 83.41 TTA** |
| BCI-2a 4-Class LOSO (Pure 8-Subject Source, 3 Seeds) | 22-ch | **PICNO-3 Unified** | 139.0K | **66.20 EA / 70.37 TTA** |
| Cross-Hardware $62 \to 22$ ch (Zero Fine-Tuning) | $62 \to 22$ ch | **PICNO-3 Unified** | 139.0K | **80.29 EA / 81.64 TTA** |
| Cross-Hardware $62 \to 3$ ch (95% Sensors Dropped) | $62 \to 3$ ch | **PICNO-3 Unified** | 139.0K | **69.25 EA / 69.87 TTA** |
| Cross-Hardware $22 \to 62$ ch ($N=39$, 7,800 Trials) | $22 \to 62$ ch | **PICNO-3 Unified** | 139.0K | **71.54 EA / 71.79 TTA** |
| Cross-Hardware $22 \leftrightarrow 13$ ch (Graz $\leftrightarrow$ g.tec) | $22 \leftrightarrow 13$ ch | **PICNO-3 Unified** | 139.0K | **68.17 / 73.46 TTA** |
| Single-Trial ($B=1$) Pure-CPU Latency | Laptop CPU | **PICNO-3 Unified** | 139.0K | **52.69 ms** ($3.8\times < 200\,\mathrm{ms}$) |

*\*Zero neural-network weights: parameter-free analytic geometric operators with convex dual-$L_2$ logistic regression.*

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
│   ├── spherical_operators.py       # Canonical 24 anchors, Theorem 1 L_polar + P_perp, Theorem 2 CSD
│   ├── complex_hpd.py               # Theorem 3 HPD spectral fibers, Daleckii-Krein autograd, B2 Stiefel
│   ├── branches.py                  # Complete montage-invariant B1, B2, B3, and B4 readout modules
│   └── fusion.py                    # Uniform-prior entropy-weighted Log-PoE (Eq. 5)
├── scripts/
│   ├── benchmark_latency.py         # Single-trial (B=1) pure-CPU / CUDA latency benchmark (Table 6)
│   └── eval_bci2a_analytic_b1.py    # Leakage-free BCI IV 2a offline & causal sosfilt B1 evaluation
├── verify_theorems_and_montage.py   # Zero-dataset pure-CPU verification suite for Theorems 1-3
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
