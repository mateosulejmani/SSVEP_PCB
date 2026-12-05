"""Offline analysis of recorded sessions."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .. import recorder
from .cca import classify
from .epochs import contiguous, epochs, has_photodiode, host_trials, match_trials


def load_trials(folder: Path) -> dict:
    """Recording, stimulus settings and matched trials of one session. Trial onsets come
    from the photodiode when one was on the sync patch, otherwise from the host clock."""
    arrays, log = recorder.load(folder)
    rec = contiguous(arrays)
    events = log["events"]
    refresh = next((e for e in events if e["kind"] == "refresh" and "targets" in e), {})
    freqs = [t["freq"] for t in refresh.get("targets", [])]
    stim = log["meta"].get("stim", {})
    if has_photodiode(rec):
        levels = log["meta"].get("pd_levels")
        trials, notes = match_trials(rec, events, levels=tuple(levels) if levels else None)
        timing = "photodiode"
    else:
        trials = host_trials(rec, events)
        notes = ["no photodiode signal: trial onsets from the host clock (about 10-20 ms)"]
        timing = "host clock"
    return dict(rec=rec, log=log, events=events, freqs=freqs, stim=stim, trials=trials,
                notes=notes, timing=timing, refresh=refresh.get("hz"))


def analyse(folder: Path, method: str = "fbcca", length_s: float | None = None,
            delay_s: float = 0.14) -> dict:
    s = load_trials(folder)
    rec, freqs = s["rec"], s["freqs"]
    stim_s = s["stim"].get("stim_s", 4.0)
    length_s = length_s or max(0.5, stim_s - delay_s)
    X, y = epochs(rec, s["trials"], length_s, delay_s)
    pred = classify(X, freqs, rec.fs, method) if len(X) else np.array([], int)
    return dict(fs=rec.fs, freqs=freqs, trials=s["trials"], notes=s["notes"], y=y, pred=pred,
                accuracy=float(np.mean(pred == y)) if len(y) else float("nan"),
                refresh=s["refresh"], timing=s["timing"])
