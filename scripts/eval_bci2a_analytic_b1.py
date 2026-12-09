"""
Leakage-free evaluation of zero-neural-parameter PICNO-B1 on public BCI Competition IV 2a.

Demonstrates:
  1. Strict separation of Training (Session T) and Evaluation (Session E) with zero target labels.
  2. Offline zero-phase (filtfilt) and strict hardware-causal unidirectional (sosfilt) modes.
  3. Zero-neural-parameter Hilbert-HPD bundle on S^2 x H++(24)^8 (Propositions 1 & 3, real-ref Re(M)).
  4. Built-in synthetic --demo mode so reviewers without local GDF files can run the exact code path.

Usage:
    # Run synthetic smoke demo (zero dataset required):
    python scripts/eval_bci2a_analytic_b1.py --demo

    # Run on official public BCI Competition IV 2a (.gdf + true_labels .mat):
    python scripts/eval_bci2a_analytic_b1.py --gdf_dir /path/to/BCICIV_2a_gdf --label_dir /path/to/true_labels
    python scripts/eval_bci2a_analytic_b1.py --gdf_dir /path/to/BCICIV_2a_gdf --label_dir /path/to/true_labels --mode causal
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Tuple

os.environ.setdefault("MNE_DONTWRITE_HOME", "true")
os.environ.setdefault("MNE_LOGGING_LEVEL", "ERROR")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import mne
import numpy as np
import scipy.io as sio
from scipy.signal import butter, filtfilt, sosfilt
from sklearn.metrics import cohen_kappa_score

from picno import PICNOB1AnalyticHPD, get_standard_1005_sphere_coords

BCI2A_22 = [
    "Fz", "FC3", "FC1", "FCz", "FC2", "FC4",
    "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
    "CP3", "CP1", "CPz", "CP2", "CP4",
    "P1", "Pz", "P2", "POz",
]


def _interpolate_nans(eeg: np.ndarray) -> np.ndarray:
    if not np.isnan(eeg).any():
        return eeg
    out = eeg.copy()
    for ch in range(out.shape[0]):
        row = out[ch]
        bad = np.isnan(row)
        if bad.all():
            out[ch] = 0.0
        elif bad.any():
            idx = np.arange(len(row))
            out[ch, bad] = np.interp(idx[bad], idx[~bad], row[~bad])
    return out


def load_bci2a_session(
    gdf_path: Path,
    mat_path: Path,
    causal: bool = False,
    l_freq: float = 0.5,
    h_freq: float = 40.0,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Load one official BCI IV 2a session (.gdf + .mat) without cross-trial leakage."""
    raw = mne.io.read_raw_gdf(str(gdf_path), preload=True, verbose="ERROR")
    sfreq = float(raw.info["sfreq"])
    eeg = _interpolate_nans(raw.get_data(picks=list(range(22))) * 1e6)

    nyq = 0.5 * sfreq
    if causal:
        sos = butter(4, [l_freq / nyq, h_freq / nyq], btype="bandpass", output="sos")
        eeg = sosfilt(sos, eeg, axis=-1)
    else:
        b, a = butter(4, [l_freq / nyq, h_freq / nyq], btype="bandpass")
        eeg = filtfilt(b, a, eeg, axis=-1)

    events, event_id = mne.events_from_annotations(raw, verbose="ERROR")
    cue_codes = [event_id[k] for k in ("769", "770", "771", "772", "783") if k in event_id]
    cue_events = events[np.isin(events[:, 2], cue_codes)]

    labels = sio.loadmat(str(mat_path))["classlabel"].reshape(-1).astype(np.int64) - 1
    if len(cue_events) != len(labels):
        raise ValueError(f"Event/label mismatch in {gdf_path.name}: {len(cue_events)} vs {len(labels)}")

    n_samples = int(round(4.0 * sfreq))
    trials = np.zeros((len(cue_events), 22, n_samples), dtype=np.float32)
    total_len = eeg.shape[1]
    for i, s0 in enumerate(cue_events[:, 0]):
        s0 = int(s0)
        s1 = s0 + n_samples
        if s0 >= 0 and s1 <= total_len:
            trials[i] = eeg[:, s0:s1]
        else:
            v0, v1 = max(0, s0), min(total_len, s1)
            trials[i, :, (v0 - s0) : (v1 - s0)] = eeg[:, v0:v1]

    trials -= trials.mean(axis=-1, keepdims=True)
    return trials, labels, sfreq


def run_demo(causal: bool) -> None:
    rng = np.random.default_rng(42)
    coords = get_standard_1005_sphere_coords(BCI2A_22)
    t = np.linspace(0.0, 4.0, 1000, endpoint=False)
    n_tr, n_te = 64, 32

    def _make_split(n: int):
        y = rng.integers(0, 4, size=n)
        X = rng.normal(0.0, 1.0, size=(n, 22, 1000)).astype(np.float32)
        for i in range(n):
            c_idx = [7, 11, 9, 0][int(y[i])]  # C3, C4, Cz, Fz
            X[i, c_idx] += (1.2 * np.sin(2.0 * np.pi * (10.0 + 2.0 * y[i]) * t)).astype(np.float32)
        return X, y

    X_tr, y_tr = _make_split(n_tr)
    X_te, y_te = _make_split(n_te)
    model = PICNOB1AnalyticHPD(sfreq=250.0, causal=causal)
    p_zs = model.fit_predict_proba(X_tr, y_tr, X_te, coords, use_rpa=False)
    p_rpa = model.fit_predict_proba(X_tr, y_tr, X_te, coords, use_rpa=True)
    acc_zs = float((p_zs.argmax(axis=1) == y_te).mean() * 100.0)
    acc_rpa = float((p_rpa.argmax(axis=1) == y_te).mean() * 100.0)
    print(f"[DEMO | mode={'causal' if causal else 'offline'}] 0-param PICNO-B1: Strict ZS = {acc_zs:.2f}% | Unsup. RPA = {acc_rpa:.2f}%")
    assert p_zs.shape == (n_te, 4) and np.allclose(p_zs.sum(axis=1), 1.0, atol=1e-4)
    print("[DEMO PASSED] Zero-leakage PICNO-B1 pipeline executed cleanly.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Leakage-free BCI IV 2a evaluation for zero-parameter PICNO-B1.")
    parser.add_argument("--gdf_dir", type=str, default=None, help="Directory containing A01T.gdf..A09E.gdf.")
    parser.add_argument("--label_dir", type=str, default=None, help="Directory containing A01T.mat..A09E.mat.")
    parser.add_argument("--subjects", type=int, nargs="+", default=list(range(1, 10)), help="Subject IDs (1..9).")
    parser.add_argument("--mode", choices=("offline", "causal"), default="offline", help="Filtering protocol.")
    parser.add_argument("--demo", action="store_true", help="Run synthetic 22-ch smoke test without external data.")
    args = parser.parse_args()

    causal = args.mode == "causal"
    if args.demo or args.gdf_dir is None:
        if not args.demo:
            print("No --gdf_dir supplied; running synthetic --demo smoke test.")
        run_demo(causal=causal)
        return

    gdf_dir = Path(args.gdf_dir)
    label_dir = Path(args.label_dir or args.gdf_dir)
    coords = get_standard_1005_sphere_coords(BCI2A_22)
    model = PICNOB1AnalyticHPD(sfreq=250.0, causal=causal)

    zs_scores, rpa_scores, kappas = [], [], []
    print(f"=== PICNO-B1 (0 Neural Params) on BCI IV 2a | mode={args.mode} ===")
    for sub in args.subjects:
        X_tr, y_tr, _ = load_bci2a_session(gdf_dir / f"A{sub:02d}T.gdf", label_dir / f"A{sub:02d}T.mat", causal=causal)
        X_te, y_te, _ = load_bci2a_session(gdf_dir / f"A{sub:02d}E.gdf", label_dir / f"A{sub:02d}E.mat", causal=causal)
        p_zs = model.fit_predict_proba(X_tr, y_tr, X_te, coords, use_rpa=False)
        p_rpa = model.fit_predict_proba(X_tr, y_tr, X_te, coords, use_rpa=True)
        acc_zs = float((p_zs.argmax(axis=1) == y_te).mean() * 100.0)
        acc_rpa = float((p_rpa.argmax(axis=1) == y_te).mean() * 100.0)
        kap = float(cohen_kappa_score(y_te, p_rpa.argmax(axis=1)))
        zs_scores.append(acc_zs)
        rpa_scores.append(acc_rpa)
        kappas.append(kap)
        print(f"  S{sub}: Strict ZS = {acc_zs:6.2f}% | Unsup. RPA = {acc_rpa:6.2f}% | kappa = {kap:.4f}")

    print("-" * 64)
    print(
        f"Mean ({len(args.subjects)} sub.): Strict ZS = {np.mean(zs_scores):.2f}% +/- {np.std(zs_scores):.2f}% | "
        f"Unsup. RPA = {np.mean(rpa_scores):.2f}% +/- {np.std(rpa_scores):.2f}% | kappa = {np.mean(kappas):.4f}"
    )


if __name__ == "__main__":
    main()
