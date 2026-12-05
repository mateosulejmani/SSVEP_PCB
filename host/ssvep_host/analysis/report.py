"""Session report: is the SSVEP there, and how well can it be decoded?

    python -m ssvep_host.analysis.report sessions/survey-...            # one session
    python -m ssvep_host.analysis.report sessions/train-*               # pooled runs

For each stimulus frequency: SNR at f and 2f during its own trials (power at the
frequency over the mean of the bins 0.5-1.5 Hz away; noise is about 1) next to the same
measure during the other frequencies' trials, which is the control. Then FBCCA and CCA
accuracy against window length, and a confusion matrix. Sessions are pooled only when
they used the same frequencies.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .. import protocol as P
from . import load_trials
from .cca import classify
from .epochs import epochs

DELAY_S = 0.14
NAMES = {0: "Oz", 1: "O1", 2: "O2", 3: "POz"}   # the montage in docs/session.md


def snr(x: np.ndarray, fs: float, f0: float) -> np.ndarray:
    """x (channels, samples) -> per-channel power at f0 over the mean 0.5-1.5 Hz away."""
    n = x.shape[1]
    w = np.hanning(n)
    t = np.arange(n) / fs
    xc = (x - x.mean(1, keepdims=True)) * w

    def power(f: float) -> np.ndarray:
        return np.abs(xc @ np.exp(-2j * np.pi * f * t)) ** 2

    side = np.mean([power(f0 + d) for d in np.r_[-1.5:-0.49:0.25, 0.5:1.51:0.25]], axis=0)
    return power(f0) / side


def gather(folders: list[Path]) -> dict:
    """Epochs from every folder that matches the first one's frequencies."""
    out = dict(X=[], y=[], folders=[], skipped=[], notes=[], timing=set())
    freqs = fs = stim_s = None
    for folder in folders:
        try:
            s = load_trials(folder)
        except Exception as e:
            out["skipped"].append(f"{folder.name}: {e}")
            continue
        if not s["freqs"] or not s["trials"]:
            out["skipped"].append(f"{folder.name}: no stimulus trials")
            continue
        if freqs is None:
            freqs, fs, stim_s = s["freqs"], s["rec"].fs, s["stim"].get("stim_s", 4.0)
        elif s["freqs"] != freqs:
            out["skipped"].append(f"{folder.name}: different frequencies {s['freqs']}")
            continue
        X, y = epochs(s["rec"], s["trials"], max(0.5, stim_s - DELAY_S), DELAY_S)
        if len(X):
            out["X"].append(X)
            out["y"].append(y)
            out["folders"].append(folder.name)
            out["timing"].add(s["timing"])
            out["notes"] += [f"{folder.name}: {n}" for n in s["notes"]]
    out.update(freqs=freqs, fs=fs, stim_s=stim_s)
    out["X"] = np.concatenate(out["X"]) if out["X"] else np.zeros((0, 4, 0))
    out["y"] = np.concatenate(out["y"]) if out["y"] else np.zeros(0, int)
    return out


def report(folders: list[Path]) -> str:
    g = gather([Path(f) for f in folders])
    lines = []
    if g["freqs"] is None or not len(g["y"]):
        return "\n".join(["no usable trials"] + g["skipped"])
    X, y, freqs, fs = g["X"], g["y"], g["freqs"], g["fs"]
    chans = [NAMES.get(c, f"ch{c}") for c in P.EEG_CHANNELS]
    lines.append(f"{len(g['folders'])} session(s), {len(y)} trials, {len(freqs)} frequencies "
                 f"{', '.join(f'{f:g}' for f in freqs)} Hz, timing: {', '.join(sorted(g['timing']))}")
    lines += [f"  skipped {s}" for s in g["skipped"]]

    # --- SNR per frequency -----------------------------------------------------------
    lines += ["", "SNR (noise = 1). 'own' = during that frequency's trials, 'other' = during the "
              "other trials (control)",
              f"{'':>13} | {'at f, own trials':^23} | {'at f':^13} | {'at 2f':^13}",
              f"{'freq':>6} {'trials':>6} | " + " ".join(f"{c:>5}" for c in chans)
              + f" | {'own':>6}{'other':>7} | {'own':>6}{'other':>7}"]
    for k, f in enumerate(freqs):
        own, other = X[y == k], X[y != k]
        s_own = np.array([snr(x, fs, f) for x in own]) if len(own) else np.full((1, 4), np.nan)
        s_oth = np.array([snr(x, fs, f) for x in other]) if len(other) else np.full((1, 4), np.nan)
        s2_own = np.array([snr(x, fs, 2 * f) for x in own]) if len(own) else np.full((1, 4), np.nan)
        s2_oth = np.array([snr(x, fs, 2 * f) for x in other]) if len(other) else np.full((1, 4), np.nan)
        per = s_own.mean(0)
        lines.append(f"{f:>6.2f} {len(own):>6} | " + " ".join(f"{v:>5.1f}" for v in per)
                     + f" | {per.mean():>6.1f}{s_oth.mean():>7.1f} | {s2_own.mean():>6.1f}{s2_oth.mean():>7.1f}")

    # --- decoding ----------------------------------------------------------------------
    full = X.shape[2] / fs
    lengths = [L for L in (1.0, 2.0, 3.0) if L < full - 0.05] + [full]
    lines += ["", f"Decoding which frequency was shown (chance {100 / len(freqs):.0f}%)",
              f"{'window':>8} " + " ".join(f"{L:>6.1f}s" for L in lengths)]
    preds = {}
    for method in ("fbcca", "cca"):
        accs = []
        for L in lengths:
            n = int(round(L * fs))
            p = classify(X[:, :, :n], freqs, fs, method)
            accs.append(np.mean(p == y) * 100)
            preds[method] = p
        lines.append(f"{method:>8} " + " ".join(f"{a:>6.0f}% " for a in accs))

    # --- confusion -----------------------------------------------------------------------
    p = preds["fbcca"]
    lines += ["", f"FBCCA confusion at {full:.1f} s (rows: shown, columns: decoded)",
              f"{'':>8}" + "".join(f"{f:>7g}" for f in freqs)]
    for k, f in enumerate(freqs):
        row = [int(np.sum((y == k) & (p == j))) for j in range(len(freqs))]
        lines.append(f"{f:>7g} " + "".join(f"{v:>7d}" for v in row))

    if g["notes"]:
        lines += [""] + [f"note: {n}" for n in dict.fromkeys(g["notes"])]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folders", nargs="+", type=Path)
    a = ap.parse_args()
    folders = sorted({f for pat in a.folders for f in ([pat] if pat.exists() else Path().glob(str(pat)))})
    print(report(folders))


if __name__ == "__main__":
    main()
