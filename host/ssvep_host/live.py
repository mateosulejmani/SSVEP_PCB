"""Live SSVEP decoding: four targets flicker, and the one you look at is outlined green.

    python -m ssvep_host.live                     # free: look at any target
    python -m ssvep_host.live --test              # cued test: scores accuracy and speed
    python -m ssvep_host.live --sim --windowed    # no hardware: the mouse pointer is your gaze
    python -m ssvep_host.online sessions/train-*  # what to expect, from recorded training runs

Free mode: every target flickers continuously. Every 0.25 s the decoder takes the last
2 s of EEG and scores each target frequency with FBCCA: CCA in five sub-bands, with the
sub-band results combined (ssvep_host.online.LiveDecoder; --method cca for plain CCA).
The choice is outlined in green, and its frequency is shown in the middle of the screen,
once the same target has won 3 updates in a row by a score margin of at least 0.02
(0.05 with CCA). When no target is clearly ahead (eyes closed, looking away) the
outline goes away.

Test mode (--test): a red outline cues a target. Look at it until the green outline
appears; the decoder only uses data from after the cue. Then the cue moves to another
target after a 1 s gap. Each trial scores the first target selected and the time from cue to
selection, which includes moving your eyes. A trial with no selection after --timeout
seconds counts as undecided. At the end, accuracy, time per selection and ITR are printed
and saved as test.txt in the session folder.

Keys in the stimulus window: + / - raise or lower the margin by 0.005 (0.01 with CCA):
fewer wrong choices vs faster ones. Esc ends. The scope window behind it shows the raw
traces, the spectrum and the live score of each target. Everything is recorded (EEG, cues,
every decoder update) to sessions/live-<time>/, so live sessions can be replayed and
analysed later.

Defaults: set B (6.5, 8.5, 12, 14 Hz) sine, corners layout, the same as the training
runs. Use frequencies you have trained on: --freqs 7,9,12.5,15.
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import queue
import random
import signal
import time
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import QApplication, QLabel, QVBoxLayout, QWidget

from . import protocol as P
from .device import SimDevice
from .online import LiveDecoder, TrialResult, format_summary, summarize
from .recorder import StreamRecorder
from .scope import SESSIONS, ScopeWindow, connect, open_link
from .stim.config import StimConfig, grid_targets
from .stim.window import run_stimulus

STEP_S = 0.25        # decoder update interval
SETTLE_S = 2.0       # after the flicker starts, before the first test cue


class LiveWindow(ScopeWindow):
    def __init__(self, dev, name, rec, stim, commands, decoder_kw: dict,
                 freqs: list[float], test: dict | None) -> None:
        super().__init__(dev, name, None, None, 10.0, rec, stim)
        self.setWindowTitle("SSVEP live decoder" + (f" — recording {rec.folder.name}" if rec else ""))
        self.commands, self.freqs, self.test = commands, freqs, test
        self.dec_kw = decoder_kw
        self.dec: LiveDecoder | None = None   # made once the board reports its sample rate
        self.stim_ended = "running (live decoding)"
        self.free_t = 0.0                 # perf_counter when the flicker started
        self.last_end = 0                 # sample index of the last decoder update
        self.last: object = None          # last Decision
        self.results: list[TrialResult] = []
        self.summary_text = ""
        if test:
            order = [k for k in range(len(freqs)) for _ in range(test["trials"])]
            random.shuffle(order)
            self.order = order
            self.trial = -1               # index into order
            self.phase = "wait"           # wait -> cue_sent -> trial -> gap -> ... -> done
            self.phase_t = 0.0
            self.cue_t = 0.0

        # Decoder panel: one bar per target (its score) and a readout.
        method = decoder_kw.get("method", "fbcca")
        panel = QWidget()
        lay = QVBoxLayout(panel)
        self.bars_plot = pg.PlotWidget()
        self.bars_plot.setYRange(0, 0.5 if method == "fbcca" else 1)
        self.bars_plot.setTitle("FBCCA score per target (live)" if method == "fbcca"
                                else "CCA correlation per target (live)")
        self.bars_plot.getAxis("bottom").setTicks([[(i, f"{f:g} Hz") for i, f in enumerate(freqs)]])
        self.bars = pg.BarGraphItem(x=np.arange(len(freqs)), height=np.zeros(len(freqs)),
                                    width=0.6, brushes=["#94a3b8"] * len(freqs))
        self.bars_plot.addItem(self.bars)
        lay.addWidget(self.bars_plot, 3)
        self.readout = QLabel("waiting for the flicker…")
        self.readout.setFont(QFont("Consolas", 11))
        self.readout.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        lay.addWidget(self.readout, 2)
        self.bottom.addWidget(panel)
        self.bottom.setSizes([600, 420, 380])

    # ----------------------------------------------------------------- events

    def poll_flicker(self) -> None:
        _, events, _ = self.flicker
        while True:
            try:
                ev = events.get_nowait()
            except queue.Empty:
                break
            if self.recorder:
                self.recorder.add_event(ev)
            kind = ev["kind"]
            if kind == "free_start":
                self.free_t = ev["t_swap"]
                if self.decoder():
                    self.dec.reset(self.index_at(ev["t_swap"]))
            elif kind == "cue" and self.test and ev["target"] >= 0 and self.phase == "cue_sent":
                self.cue_t = ev["t_swap"]
                if self.decoder():
                    self.dec.reset(self.index_at(ev["t_swap"]))
                self.phase, self.phase_t = "trial", ev["t_swap"]
            elif kind == "key":
                self.on_key(ev["key"])
            elif kind in ("done", "aborted"):
                self.stim_ended = kind
                self.close()

    def on_key(self, key: str) -> None:
        """A key pressed in the stimulus window: + / - change the margin."""
        if len(key) != 1 or key not in "+=-_":
            return
        m = self.dec_kw["margin"]
        step = 0.005 if self.dec_kw.get("method", "fbcca") == "fbcca" else 0.01
        m = round(m + step, 3) if key in "+=" else round(max(0.0, m - step), 3)
        self.dec_kw["margin"] = m
        if self.dec:
            self.dec.margin = m
        print(f"margin {m:.3f}")

    def decoder(self) -> LiveDecoder | None:
        if self.ring is None:
            return None
        if self.dec is None or self.dec.fs != self.ring.fs:
            self.dec = LiveDecoder(self.freqs, self.ring.fs, **self.dec_kw)
        return self.dec

    def index_at(self, t: float) -> int:
        """Sample index on screen at host time t (from the newest sample's arrival)."""
        if self.ring is None or self.ring.expected is None:
            return 0
        return int(self.ring.expected - (time.perf_counter() - t) * self.ring.fs)

    def send_cmd(self, **cmd) -> None:
        self.commands.put(cmd)

    # ----------------------------------------------------------------- decoding

    def tick(self) -> None:
        super().tick()
        if self.ring is None or self.ring.expected is None or not self.free_t:
            return
        if self.decoder() is None:
            return
        self.clock()
        end = self.ring.expected
        if end - self.last_end < STEP_S * self.ring.fs:
            return
        self.last_end = end
        cols = [self.channels.index(c) for c in P.EEG_CHANNELS if c in self.channels]
        x = self.ring.tail(self.dec.window_s + self.dec.pad_s)[:, cols] / P.INA_GAIN * 1e6
        d = self.dec.update(x, end) if len(x) else None
        if d is None:
            return
        self.last = d
        if self.recorder:
            self.recorder.add_event(dict(kind="decode", t=time.perf_counter(), end_index=int(end),
                                         scores=[round(float(v), 4) for v in d.scores],
                                         margin=round(d.margin, 4), selected=d.selected,
                                         window_s=round(d.window_s, 3)))
        self.on_decision(d)
        self.draw_decoder()

    def on_decision(self, d) -> None:
        """Act on one decoder update (free mode: outline the choice; test: score the trial)."""
        if self.test:
            if self.phase == "trial" and d.selected >= 0:
                self.end_trial(d.selected)
        elif d.changed:
            self.send_cmd(select=d.selected)

    def clock(self) -> None:
        """Called every scope tick once the flicker runs."""
        self.run_test_clock()

    def extra_lines(self) -> list[str]:
        """More lines for the readout panel."""
        return []

    def save_files(self, folder: Path) -> None:
        if self.summary_text:
            (folder / "test.txt").write_text(self.summary_text + "\n", encoding="utf-8")

    def run_test_clock(self) -> None:
        if not self.test or self.phase == "done":
            return
        now = time.perf_counter()
        if self.phase == "wait" and now - self.free_t >= SETTLE_S:
            self.next_cue()
        elif self.phase == "trial" and now - self.cue_t >= self.test["timeout"]:
            self.end_trial(-1)
        elif self.phase == "gap" and now - self.phase_t >= self.test["gap"]:
            self.next_cue()

    def next_cue(self) -> None:
        self.trial += 1
        if self.trial >= len(self.order):
            self.finish_test()
            return
        self.send_cmd(select=-1)
        self.send_cmd(cue=self.order[self.trial], trial=self.trial)
        self.phase, self.phase_t = "cue_sent", time.perf_counter()

    def end_trial(self, picked: int) -> None:
        k = self.order[self.trial]
        lat = time.perf_counter() - self.cue_t if picked >= 0 else float("nan")
        self.results.append(TrialResult(k, picked, lat))
        self.send_cmd(cue=-1)
        self.send_cmd(select=picked)
        if self.recorder:
            self.recorder.add_event(dict(kind="test_trial", trial=self.trial, target=k,
                                         picked=picked, latency_s=lat))
        mark = "ok" if picked == k else ("--" if picked < 0 else "WRONG")
        got = f"{self.freqs[picked]:g} Hz" if picked >= 0 else "none"
        print(f"trial {self.trial + 1}/{len(self.order)}: cued {self.freqs[k]:g} Hz, "
              f"decoded {got} {'' if picked < 0 else f'in {lat:.2f} s'} {mark}")
        self.phase, self.phase_t = "gap", time.perf_counter()

    def finish_test(self) -> None:
        self.phase = "done"
        self.send_cmd(cue=-1)
        self.send_cmd(select=-1)
        m = summarize(self.results, len(self.freqs), self.test["gap"])
        self.summary_text = format_summary("live test", m)
        print("\n" + self.summary_text)
        if self.recorder:
            self.recorder.add_event(dict(kind="test_done", **m))
        self.stim_ended = "test done"
        self.flicker[2].set()         # stop the stimulus; its "aborted" event closes this window

    def draw_decoder(self) -> None:
        d = self.last
        brushes = ["#94a3b8"] * len(self.freqs)
        brushes[d.best] = "#f59e0b" if d.candidate < 0 else "#3b82f6"
        if d.selected >= 0:
            brushes[d.selected] = "#22c55e"
        self.bars.setOpts(height=d.scores, brushes=brushes)
        top = float(np.max(d.scores))
        if top > self.bars_plot.getViewBox().viewRange()[1][1]:
            self.bars_plot.setYRange(0, min(1.0, top * 1.2))
        sel = f"{self.freqs[d.selected]:g} Hz" if d.selected >= 0 else "none"
        lines = [f"decoded:  {sel}  ({self.dec.method.upper()})",
                 f"best {self.freqs[d.best]:g} Hz  score {d.scores[d.best]:.3f}, "
                 f"margin {d.margin:.3f} (need {self.dec.margin:.3f})",
                 f"window {d.window_s:.2f} s, {self.dec.stable} updates in a row to switch"]
        if self.test:
            n = len(self.results)
            ok = sum(r.picked == r.target for r in self.results)
            lines += ["", f"test: trial {min(self.trial + 1, len(self.order))}/{len(self.order)}, "
                          f"{ok}/{n} correct so far" if n else "test: starting"]
            if self.summary_text:
                lines.append(self.summary_text)
        lines += self.extra_lines()
        lines += ["", "green = selected, blue = leading, amber = leading but not by the margin",
                  "keys in the stimulus window: + / - margin, Esc quit"]
        self.readout.setText("\n".join(lines))


def add_common_args(ap: argparse.ArgumentParser, stable: int = 3) -> None:
    """Arguments shared by live and speller."""
    ap.add_argument("--freqs", default="6.5,8.5,12,14", help="comma-separated Hz (default 6.5,8.5,12,14)")
    ap.add_argument("--waveform", default="sine", choices=["square", "sine"])
    ap.add_argument("--window", type=float, default=2.0, help="decoder window, s (default 2)")
    ap.add_argument("--min-window", type=float, default=1.0, help="shortest window after a reset, s")
    ap.add_argument("--method", default="fbcca", choices=["fbcca", "cca"], help="decoder (default fbcca)")
    ap.add_argument("--margin", type=float,
                    help="score lead needed over the runner-up (default 0.02 FBCCA, 0.05 CCA)")
    ap.add_argument("--stable", type=int, default=stable, help=f"updates in a row to switch (default {stable})")
    ap.add_argument("--screen", type=int, default=0, help="monitor for the stimulus")
    ap.add_argument("--windowed", action="store_true", help="small window instead of fullscreen")
    ap.add_argument("--no-record", action="store_true", help="save nothing")
    ap.add_argument("--note", default="", help="text saved with the session")
    link = ap.add_mutually_exclusive_group()
    link.add_argument("--port", help="use USB serial instead of BLE (not with electrodes on)")
    link.add_argument("--sim", action="store_true", help="simulated board; the mouse is your gaze")


def run_app(a: argparse.Namespace, kind: str, make_window, meta: dict, gaze_from_mouse: bool,
            prefix: str = "live", banner: str = "") -> None:
    """Connect, start the stimulus process and the window made by
    make_window(dev, name, rec, stim, commands, dec_kw, freqs); save when it closes."""
    freqs = [float(f) for f in a.freqs.split(",")]
    if a.margin is None:
        a.margin = 0.02 if a.method == "fbcca" else 0.05
    cfg = StimConfig(targets=grid_targets(freqs), waveform=a.waveform, layout="corners",
                     lead_in_s=2.0, screen=a.screen, windowed=a.windowed)
    ctx = mp.get_context("spawn")
    luminance = ctx.Value("d", 0.5) if a.sim else None
    if a.sim:
        dev, name = SimDevice(luminance), "simulator"
        connect(dev)
    else:
        dev, name = open_link(a.port, not a.port, False)
    dev.send(P.command(P.CMD_START))
    dev.send(P.command(P.CMD_STATUS))

    rec = None if a.no_record else StreamRecorder(SESSIONS, dict(
        source=prefix, kind=kind, link=name, note=a.note, stim=cfg.to_dict(), pd_levels=None,
        decoder=dict(method=a.method, window_s=a.window, min_window_s=a.min_window,
                     margin=a.margin, stable=a.stable, step_s=STEP_S), **meta), prefix=prefix)
    if rec:
        print(f"recording to {rec.folder}")
    print(f"{prefix} {kind}: {', '.join(f'{f:g}' for f in freqs)} Hz {a.waveform}"
          + (" (simulator: point the mouse at a target)" if a.sim and gaze_from_mouse else "")
          + (f"\n{banner}" if banner else ""))

    app = QApplication([])
    signal.signal(signal.SIGINT, lambda *_: app.quit())
    events, abort, commands = ctx.Queue(), ctx.Event(), ctx.Queue()
    proc = ctx.Process(target=run_stimulus, daemon=True,
                       args=("live", cfg.to_dict(), events, abort, luminance, commands,
                             bool(a.sim and gaze_from_mouse)))
    dec_kw = dict(method=a.method, window_s=a.window, min_window_s=a.min_window,
                  margin=a.margin, stable=a.stable)
    w = make_window(dev, name, rec, (proc, events, abort), commands, dec_kw, freqs)
    w.show()
    time.sleep(0.3)
    proc.start()
    app.exec()

    abort.set()
    proc.join(3.0)
    if proc.is_alive():
        proc.terminate()
    while rec:  # the window is closed: keep the stimulus's last events
        try:
            rec.add_event(events.get_nowait())
        except queue.Empty:
            break
    try:
        dev.send(P.command(P.CMD_STOP))
        time.sleep(0.2)
        dev.disconnect()
    except Exception as e:
        print(f"could not stop the board cleanly: {e}")
    if rec:
        print("saving…")
        folder = rec.finish(w.status)
        if folder:
            w.save_files(Path(folder))
        print(f"saved {folder}" if folder else "nothing recorded")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test", action="store_true", help="cued test: score accuracy and speed")
    ap.add_argument("--trials", type=int, default=5, help="test: cues per target (default 5)")
    ap.add_argument("--timeout", type=float, default=6.0, help="test: seconds before a trial is undecided")
    ap.add_argument("--gap", type=float, default=1.0, help="test: seconds between trials")
    add_common_args(ap)
    a = ap.parse_args()
    test = dict(trials=a.trials, timeout=a.timeout, gap=a.gap) if a.test else None
    run_app(a, "test" if a.test else "free",
            lambda *args: LiveWindow(*args, test), dict(test=test), gaze_from_mouse=not a.test)


if __name__ == "__main__":
    main()
