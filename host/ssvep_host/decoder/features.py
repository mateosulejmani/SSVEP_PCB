"""Per-candidate features of one EEG window.

For a window X (4 channels x n samples, mains notched) and each candidate frequency f:

    rho_all      CCA correlation with sin/cos at f, 2f, 3f together (what plain CCA uses)
    rho_h1       CCA correlation with sin/cos at f only
    rho_h2       ... at 2f only
    rho_h3       ... at 3f only
    snr_h1       log power SNR at f: power at f over the mean 0.5-1.5 Hz either side,
                 averaged (in log) over the four channels
    snr_h2       ... at 2f
    snr_h3       ... at 3f
    fbcca        filter-bank CCA score: CCA in 5 sub-bands (6-90, 14-90, ... Hz) with 4
                 harmonics, squared and summed with decreasing weights (Chen et al. 2015)
    lead_rho     rho_all minus the best rho_all among the other candidates
    lead_snr     (snr_h1 + snr_h2) minus the best of the same among the other candidates
    lead_fbcca   fbcca minus the best fbcca among the other candidates

The per-harmonic split lets the model learn your response's shape (yours is strongest at
2f). The lead features say how clearly a candidate beats the alternatives in the same
trial. A harmonic that falls within 1 Hz of mains has no usable signal; its features are 0.
"""

from __future__ import annotations

import numpy as np

from ..analysis.cca import MAINS_HZ, fbcca_scores, filter_bank, references

FEATURES = ["rho_all", "rho_h1", "rho_h2", "rho_h3", "snr_h1", "snr_h2", "snr_h3",
            "fbcca", "lead_rho", "lead_snr", "lead_fbcca"]
_BANKS: dict = {}
HARMONICS = 3


def _qr(a: np.ndarray) -> np.ndarray:
    return np.linalg.qr(a - a.mean(0))[0]


def _rho(qx: np.ndarray, Y: np.ndarray) -> float:
    if Y.shape[1] == 0:
        return 0.0
    return float(np.linalg.svd(qx.T @ _qr(Y), compute_uv=False)[0])


def _log_snr(xc: np.ndarray, t: np.ndarray, f: float) -> float:
    """xc: (channels, n) windowed and mean-removed. Mean over channels of log10 SNR."""
    def power(g: float) -> np.ndarray:
        return np.abs(xc @ np.exp(-2j * np.pi * g * t)) ** 2
    side = np.mean([power(f + d) for d in np.r_[-1.5:-0.49:0.25, 0.5:1.51:0.25]], axis=0)
    return float(np.mean(np.log10(power(f) / side)))


def candidate_features(x: np.ndarray, freqs: list[float], fs: float) -> np.ndarray:
    """x (channels, n), mains already notched -> (len(freqs), len(FEATURES))."""
    n = x.shape[1]
    t = np.arange(n) / fs
    qx = _qr(x.T)
    xc = (x - x.mean(1, keepdims=True)) * np.hanning(n)
    rows = []
    for f in freqs:
        row = [_rho(qx, references(f, fs, n, HARMONICS))]
        for h in range(1, HARMONICS + 1):
            near_mains = abs(h * f - MAINS_HZ) < 1.0
            row.append(0.0 if near_mains else _rho(qx, references(h * f, fs, n, 1)))
        for h in range(1, HARMONICS + 1):
            near_mains = abs(h * f - MAINS_HZ) < 1.0 or h * f + 1.5 >= fs / 2
            row.append(0.0 if near_mains else _log_snr(xc, t, h * f))
        rows.append(row)
    if fs not in _BANKS:
        _BANKS[fs] = filter_bank(fs)
    fb = fbcca_scores(x, freqs, fs, bank=_BANKS[fs])
    F = np.c_[np.array(rows), fb]

    def lead(v: np.ndarray) -> np.ndarray:
        return np.array([v[i] - np.delete(v, i).max() for i in range(len(v))])

    return np.c_[F, lead(F[:, 0]), lead(F[:, 4] + F[:, 5]), lead(fb)]
