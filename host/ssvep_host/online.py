"""Online (live) SSVEP decoding: a sliding-window CCA decoder with a debounced output,
and a replay that runs it over recorded sessions as if they were live.

    python -m ssvep_host.online sessions/train-*            # simulated online accuracy
    python -m ssvep_host.online sessions/train-* --window 1.5 --margin 0.08 --stable 2

The decoder is fed the newest samples every `step` (0.25 s). Each update it takes the
last `window_s` of EEG (less right after a reset, but at least `min_window_s`), removes
drift and mains, and computes the CCA correlation with sine/cosine references at every
target frequency and its harmonics. The best target is a *candidate* when it beats the
runner-up by `margin`; otherwise the candidate is "none" (-1). The output, `selected`,
only changes after the same candidate has come up `stable` updates in a row, so one
noisy update cannot flip it.

Replay, per trial: the decoder is reset at stimulus onset (it only sees data from the
trial), and the trial scores the first target it selects and how long that took; a
trial with no selection by the end of the flicker counts as "no decision". In the
training runs the cue came a second before the flicker, so your eyes were already on
the target; live, add the time it takes to move your eyes (~0.3-0.5 s).
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.signal import butter, detrend, sosfiltfilt

from .analysis.cca import filter_bank, references, remove_mains


@dataclass
class Decision:
    scores: np.ndarray    # score per target (FBCCA: weighted mean of squared correlations)
    best: int             # target with the highest score
    margin: float         # best minus runner-up
    candidate: int        # best if margin is large enough, else -1
    selected: int         # debounced output, -1 = none
    changed: bool         # selected differs from the previous update
    window_s: float       # seconds of data behind this decision
    end_index: int        # sample index just after the newest sample used


@dataclass
class LiveDecoder:
    freqs: list[float]
    fs: float
    window_s: float = 2.0
    min_window_s: float = 1.0
    margin: float = 0.02
    stable: int = 3
    method: str = "fbcca"                  # "fbcca" or "cca"
    harmonics: int | None = None           # default: 4 for FBCCA, 3 for CCA
    band: tuple[float, float] | None = (4.0, 45.0)   # CCA only; FBCCA uses its filter bank
    mains: float | None = 60.0
    pad_s: float = 1.0                     # extra history filtered and discarded (edge effects)
    start_index: int | None = field(default=None, init=False)
    selected: int = field(default=-1, init=False)
    _run: list[int] = field(default_factory=list, init=False)
    _qy: dict = field(default_factory=dict, init=False)

    def __post_init__(self) -> None:
        if self.method not in ("fbcca", "cca"):
            raise ValueError(f"unknown method {self.method!r}")
        if self.harmonics is None:
            self.harmonics = 4 if self.method == "fbcca" else 3
        if self.method == "fbcca":
            self._bank = filter_bank(self.fs)
            self._w = np.array([(m + 1) ** -1.25 + 0.25 for m in range(len(self._bank))])
        else:
            self._bank = [butter(4, self.band, btype="band", fs=self.fs, output="sos")] if self.band else []
            self._w = np.ones(1)

    def reset(self, start_index: int | None = None) -> None:
        """Forget the output and ignore samples before `start_index` (e.g. a cue onset)."""
        self.start_index = start_index
        self.selected = -1
        self._run = []

    def _refs(self, n: int) -> list[np.ndarray]:
        if n not in self._qy:
            self._qy[n] = [np.linalg.qr(r - r.mean(0))[0]
                           for r in (references(f, self.fs, n, self.harmonics) for f in self.freqs)]
        return self._qy[n]

    def correlations(self, x: np.ndarray) -> np.ndarray:
        """x (samples, channels), already filtered -> CCA correlation per target."""
        qx = np.linalg.qr(x - x.mean(0))[0]
        return np.array([np.linalg.svd(qx.T @ qy, compute_uv=False)[0] for qy in self._refs(len(x))])

    def scores(self, x: np.ndarray, keep: int) -> np.ndarray:
        """x (samples, channels), raw context; the last `keep` samples are scored.

        Drift and mains are removed, then each filter (FBCCA: the five sub-bands; CCA: one
        band-pass) runs over the whole context, so its edge effects fall in the discarded
        part. CCA scores are correlations. FBCCA scores are the weighted mean of the
        squared correlations in the sub-bands (Chen et al. 2015 weights, divided by their
        sum so the score stays between 0 and 1)."""
        y = detrend(x, axis=0)
        if self.mains:
            y = remove_mains(y.T, self.fs, self.mains).T
        if not self._bank or len(y) <= 30:
            return self.correlations(y[-keep:])
        if self.method == "cca":
            return self.correlations(sosfiltfilt(self._bank[0], y, axis=0)[-keep:])
        rho2 = np.array([self.correlations(sosfiltfilt(sos, y, axis=0)[-keep:]) ** 2 for sos in self._bank])
        return (self._w[:, None] * rho2).sum(0) / self._w.sum()

    def update(self, x: np.ndarray, end_index: int) -> Decision | None:
        """x (samples, channels): the newest contiguous EEG, last sample at end_index - 1.
        Returns None until there is enough data since the last reset."""
        avail = len(x) if self.start_index is None else min(len(x), end_index - self.start_index)
        n = min(avail, int(round(self.window_s * self.fs)))
        if n < int(round(self.min_window_s * self.fs)):
            return None
        ctx = min(len(x), n + int(self.pad_s * self.fs))
        s = self.scores(np.asarray(x[-ctx:], float), n)
        order = np.argsort(s)[::-1]
        best, margin = int(order[0]), float(s[order[0]] - s[order[1]]) if len(s) > 1 else 1.0
        cand = best if margin >= self.margin else -1
        self._run = (self._run + [cand])[-self.stable:]
        prev = self.selected
        if len(self._run) == self.stable and all(c == cand for c in self._run):
            self.selected = cand
        return Decision(s, best, margin, cand, self.selected, self.selected != prev,
                        n / self.fs, end_index)


# ----------------------------------------------------------------- replay over recordings

@dataclass
class TrialResult:
    target: int
    picked: int           # first selection, -1 = none before the flicker ended
    latency_s: float      # from stimulus onset to that selection (nan if none)


def replay_session(folder: Path, step_s: float = 0.25, **kw) -> tuple[list[TrialResult], dict]:
    """Run the live decoder over one recorded session, reset at each stimulus onset."""
    from .analysis import load_trials
    from . import protocol as P

    s = load_trials(folder)
    rec, freqs = s["rec"], s["freqs"]
    stim_s = s["stim"].get("stim_s", 4.0)
    cols = [rec.channels.index(c) for c in P.EEG_CHANNELS]
    data = rec.data[:, cols]
    dec = LiveDecoder(freqs, rec.fs, **kw)
    step = int(round(step_s * rec.fs))
    out = []
    for t in s["trials"]:
        on = int(round(t.onset))
        dec.reset(on)
        picked, lat = -1, math.nan
        end = on + step
        while end <= on + int(stim_s * rec.fs):
            x = data[max(0, end - int((dec.window_s + dec.pad_s) * rec.fs)):end]
            if np.isnan(x).any():
                x = x[np.flatnonzero(np.isnan(x).any(1))[-1] + 1:]
            d = dec.update(x, end) if len(x) else None
            if d is not None and d.selected >= 0:
                picked, lat = d.selected, (end - on) / rec.fs
                break
            end += step
        out.append(TrialResult(t.target, picked, lat))
    return out, dict(freqs=freqs, fs=rec.fs, stim_s=stim_s, name=Path(folder).name)


def itr_bits_per_min(n: int, p: float, t_s: float) -> float:
    """Wolpaw information transfer rate for n targets, accuracy p, t_s per selection."""
    if t_s <= 0 or n < 2:
        return float("nan")
    p = min(max(p, 1e-9), 1.0)
    bits = math.log2(n) + p * math.log2(p) + ((1 - p) * math.log2((1 - p) / (n - 1)) if p < 1 else 0.0)
    return max(bits, 0.0) * 60.0 / t_s


def summarize(results: list[TrialResult], n_targets: int, gap_s: float = 1.0) -> dict:
    picked = np.array([r.picked for r in results])
    target = np.array([r.target for r in results])
    lat = np.array([r.latency_s for r in results])
    decided = picked >= 0
    correct = picked == target
    t_sel = float(np.nanmean(lat[decided])) if decided.any() else float("nan")
    acc = float(correct.mean()) if len(results) else float("nan")
    return dict(trials=len(results), accuracy=acc, decided=float(decided.mean()),
                wrong=float((decided & ~correct).mean()),
                precision=float(correct[decided].mean()) if decided.any() else float("nan"),
                latency_s=t_sel, latency_median_s=float(np.nanmedian(lat[decided])) if decided.any() else float("nan"),
                itr=itr_bits_per_min(n_targets, acc, t_sel + gap_s))


def format_summary(name: str, m: dict) -> str:
    return (f"{name:<28} {m['trials']:>4} trials  correct {100 * m['accuracy']:5.1f}%  "
            f"wrong {100 * m['wrong']:4.1f}%  undecided {100 * (1 - m['decided']):4.1f}%  "
            f"time {m['latency_s']:4.2f} s (median {m['latency_median_s']:.2f})  "
            f"ITR {m['itr']:5.1f} bits/min")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folders", nargs="+", type=Path)
    ap.add_argument("--window", type=float, default=2.0, help="longest window, s (default 2)")
    ap.add_argument("--min-window", type=float, default=1.0, help="shortest window, s (default 1)")
    ap.add_argument("--method", default="fbcca", choices=["fbcca", "cca"], help="default fbcca")
    ap.add_argument("--margin", type=float, help="best minus runner-up score (default 0.02 FBCCA, 0.05 CCA)")
    ap.add_argument("--stable", type=int, default=3, help="updates in a row before selecting (default 3)")
    ap.add_argument("--step", type=float, default=0.25, help="seconds between updates")
    a = ap.parse_args()
    folders = sorted({f for pat in a.folders for f in ([pat] if pat.exists() else Path().glob(str(pat)))})
    margin = a.margin if a.margin is not None else (0.02 if a.method == "fbcca" else 0.05)
    kw = dict(window_s=a.window, min_window_s=a.min_window, margin=margin, stable=a.stable,
              method=a.method)
    pooled, n_targets = [], 4
    for folder in folders:
        try:
            res, info = replay_session(folder, a.step, **kw)
        except Exception as e:
            print(f"{folder.name}: skipped ({e})")
            continue
        if not res:
            print(f"{folder.name}: no trials")
            continue
        n_targets = len(info["freqs"])
        print(format_summary(info["name"], summarize(res, n_targets)))
        pooled += res
    if len(folders) > 1 and pooled:
        print(format_summary("all", summarize(pooled, n_targets)))
    print("time = stimulus onset to selection; ITR counts that plus a 1 s gap per selection.")


if __name__ == "__main__":
    main()
