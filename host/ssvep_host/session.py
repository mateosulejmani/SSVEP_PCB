"""Timed SSVEP sessions over BLE: the stimulus runs fullscreen while the scope records.

    python -m ssvep_host.session survey     # one centred target, cycling through frequencies
    python -m ssvep_host.session train      # four targets at once; look at the one outlined
    python -m ssvep_host.analysis.report host/sessions/train-*    # pool every training run

survey answers "can each frequency be spotted?": a single target in the middle of the
screen flickers at one frequency per trial, in random order. Look at the red dot.

train records data for the decoder: all targets flicker together, as in a real BCI, and
before each trial one is outlined in red for a second. Look at its centre for the
whole trial and keep looking until it stops. Run it several times (about 4 minutes each,
with breaks); every run is saved separately and the report pools them.

Each trial: cue (the target outlined, grey) -> stimulus (flicker) -> rest (grey). Sit
still with your hands in your lap; blink between trials if you can. Esc ends early (what
was recorded is kept and analysed). The scope window stays behind the stimulus, records
everything, and closes itself when the session ends; the report is then printed and
saved as report.txt in the session folder.

Defaults suit a 60 Hz display. survey uses square waves at frequencies that are an even
number of frames (6, 7.5, 10, 15 Hz). train uses sine waves, which work at any
frequency, at 7, 9, 12.5 and 15 Hz: no shared harmonics through the 3rd and clear of
the strongest alpha. Change them with --freqs once the survey shows what works for you.
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import signal
import time
from pathlib import Path

from PyQt6.QtWidgets import QApplication

from . import protocol as P
from .analysis.report import report
from .recorder import StreamRecorder
from .scope import SESSIONS, ScopeWindow, open_link
from .stim.config import StimConfig, grid_targets
from .stim.window import run_stimulus, uneven_frequencies

MODES = {
    #          freqs                     waveform  layout    trials stim  cue  rest
    "survey": ([6.0, 7.5, 10.0, 15.0],   "square", "single", 5,     5.0,  1.0, 2.0),
    "train":  ([7.0, 9.0, 12.5, 15.0],   "sine",   "corners", 8,    4.0,  1.0, 1.5),
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=MODES)
    ap.add_argument("--freqs", help="comma-separated Hz, e.g. 6,7.5,10,15")
    ap.add_argument("--waveform", choices=["square", "sine"])
    ap.add_argument("--trials", type=int, help="trials per frequency")
    ap.add_argument("--stim", type=float, help="seconds of flicker per trial")
    ap.add_argument("--rest", type=float, help="seconds of rest between trials")
    ap.add_argument("--screen", type=int, default=0, help="monitor for the stimulus")
    ap.add_argument("--windowed", action="store_true", help="small window instead of fullscreen (testing)")
    ap.add_argument("--note", default="", help="text saved with the session")
    link = ap.add_mutually_exclusive_group()
    link.add_argument("--port", help="use USB serial instead of BLE (not with electrodes on)")
    link.add_argument("--sim", action="store_true", help="simulated board")
    a = ap.parse_args()

    freqs, waveform, layout, trials, stim_s, cue_s, rest_s = MODES[a.mode]
    freqs = [float(f) for f in a.freqs.split(",")] if a.freqs else freqs
    waveform = a.waveform or waveform
    cfg = StimConfig(targets=grid_targets(freqs), waveform=waveform, layout=layout,
                     trials_per_target=a.trials or trials, stim_s=a.stim or stim_s,
                     cue_s=cue_s, rest_s=a.rest if a.rest is not None else rest_s,
                     lead_in_s=3.0, screen=a.screen, windowed=a.windowed)
    n = len(freqs) * cfg.trials_per_target
    minutes = (cfg.lead_in_s + n * (cfg.cue_s + cfg.stim_s + cfg.rest_s)) / 60
    print(f"{a.mode}: {', '.join(f'{f:g}' for f in freqs)} Hz {waveform}, {n} trials, "
          f"about {minutes:.1f} min")
    if waveform == "square" and uneven_frequencies(freqs, 60.0):
        print(f"  note: at 60 Hz, square {uneven_frequencies(freqs, 60.0)} Hz flicker unevenly; "
              "consider --waveform sine")

    dev, name = open_link(a.port, not (a.port or a.sim), a.sim)
    dev.send(P.command(P.CMD_START))
    dev.send(P.command(P.CMD_STATUS))
    rec = StreamRecorder(SESSIONS, dict(source="session", kind=a.mode, link=name, note=a.note,
                                        stim=cfg.to_dict(), pd_levels=None), prefix=a.mode)
    print(f"recording to {rec.folder}")

    app = QApplication([])
    signal.signal(signal.SIGINT, lambda *_: app.quit())
    ctx = mp.get_context("spawn")
    events, abort = ctx.Queue(), ctx.Event()
    proc = ctx.Process(target=run_stimulus, args=("session", cfg.to_dict(), events, abort), daemon=True)

    w = ScopeWindow(dev, name, freqs[0], None, 30.0, rec, (proc, events, abort))
    w.stim_waveform, w.stim_total, w.close_when_done = waveform, n, True
    w.show()
    time.sleep(0.3)
    proc.start()   # after the scope, so the stimulus window opens on top
    app.exec()

    abort.set()
    proc.join(3.0)
    if proc.is_alive():
        proc.terminate()
    w.poll_flicker()
    try:
        dev.send(P.command(P.CMD_STOP))
        time.sleep(0.2)
        dev.disconnect()
    except Exception as e:
        print(f"could not stop the board cleanly: {e}")
    print("saving…")
    folder = rec.finish(w.status)
    if not folder:
        print("nothing recorded")
        return
    print(f"saved {folder} ({rec.n_samples / rec.fs / 60:.1f} min), stimulus {w.stim_ended or 'closed early'}\n")
    try:
        text = report([folder])
    except Exception as e:
        text = f"analysis failed: {e}"
    print(text)
    (Path(folder) / "report.txt").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
