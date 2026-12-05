"""Bench scope: live 30 s view of channels 0-4 and the EEG power spectrum, unfiltered.

    python -m ssvep_host.scope                              # USB, first XIAO found
    python -m ssvep_host.scope --freq 10 --vin-mvpp 1.0     # function-generator gain test
    python -m ssvep_host.scope --mux shorted                # noise floor (inputs shorted in the ADC)
    python -m ssvep_host.scope --ble                        # battery only, over BLE
    python -m ssvep_host.scope --sim                        # no hardware
    python -m ssvep_host.scope --note "10 Hz 1 mVpp, J5"     # label the recording
    python -m ssvep_host.scope --ble --flicker 15           # SSVEP: flashing target window
    python -m ssvep_host.scope --finish sessions/scope-...  # pack a recording that was cut short

Everything streamed is recorded to sessions/scope-<time>/ (about 35 MB per hour), written
to disk as it arrives. Closing the window or Ctrl+C packs it into data.npz + events.json,
the same layout as stimulus sessions (load with ssvep_host.recorder.load). --no-record
turns this off.

Traces: EEG channels in microvolts at the electrode (ADC volts / INA gain), the
photodiode in volts. Nothing is filtered, so mains hum, DC offsets and clipping show.
The table under the spectrum gives, per channel: DC at the ADC input, rms, the
strongest frequency, the amplitude there and, with --vin-mvpp, the measured gain.
CLIP means the ADC is near full scale; FLAT means a normal-mode EEG channel has almost
no noise, which is what a front end stuck at a rail looks like.

--flicker opens a flashing target (ssvep_host.stim.flicker) whose frequency you change
with the keyboard in that window. The scope follows it: the amplitude column reads at the
flicker frequency, SNR columns compare the power there and at its 2nd harmonic with the
bins 0.5-1.5 Hz either side (a clear SSVEP is several times 1), and only data since the
last change is used. Every change is saved in events.json.

Space freezes the display (data keeps arriving). Header labels follow the analog
netlist: ch0 = J5, ch1 = J1, ch2 = J2, ch3 = J3, reference J4, DRL J6.
"""

from __future__ import annotations

import argparse
import queue
import signal
import time
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import QApplication, QLabel, QMainWindow, QSplitter

from . import protocol as P
from .device import BleDevice, Device, SerialDevice, SimDevice
from .recorder import StreamRecorder, finish_folder

SESSIONS = Path(__file__).resolve().parent.parent / "sessions"
CHANNELS = (0, 1, 2, 3, 4)
LABELS = {0: "ch0 · J5", 1: "ch1 · J1", 2: "ch2 · J2", 3: "ch3 · J3", 4: "ch4 · photodiode"}
COLORS = ("#3b82f6", "#f59e0b", "#10b981", "#ef4444", "#a855f7")
MUX = {"normal": 0, "shorted": 1, "ptest": 2, "ntest": 3}
SPECTRUM_S = 10.0   # seconds of data behind the spectrum and the amplitude readout
STATS_S = 5.0       # seconds behind DC and rms
CLIP_V = 1.15       # ADC full scale is 1.2 V at PGA x1
FLAT_ADC_V = 20e-6  # normal-mode EEG noise at the ADC should be ~100s of uV rms


class Ring:
    """Last `seconds` of ADC volts, one column per channel. Lost samples become NaN."""

    def __init__(self, n_ch: int, fs: float, seconds: float) -> None:
        self.fs = fs
        self.n = int(seconds * fs)
        self.buf = np.full((self.n, n_ch), np.nan)
        self.expected: int | None = None

    def add(self, first: int, values: np.ndarray) -> None:
        if self.expected is not None:
            if first > self.expected:
                self._push(np.full((min(first - self.expected, self.n), values.shape[1]), np.nan))
            elif first < self.expected:  # stream restarted
                self.buf[:] = np.nan
        self._push(values)
        self.expected = first + len(values)

    def _push(self, v: np.ndarray) -> None:
        k = len(v)
        if k >= self.n:
            self.buf[:] = v[-self.n:]
        else:
            self.buf[:-k] = self.buf[k:]
            self.buf[-k:] = v

    def tail(self, seconds: float) -> np.ndarray:
        """Most recent run of samples with no gap, at most `seconds` long."""
        x = self.buf[-int(seconds * self.fs):]
        bad = np.flatnonzero(~np.isfinite(x).all(axis=1))
        return x[bad[-1] + 1:] if len(bad) else x


def find_xiao() -> str:
    from serial.tools import list_ports
    ports = [p.device for p in list_ports.comports() if p.vid == 0x2886]
    if not ports:
        raise SystemExit("no XIAO found on USB (pass --port COMx)")
    return ports[0]


def tone(x: np.ndarray, fs: float, freq: float) -> float:
    """Peak amplitude of the `freq` component of x (Hann-windowed DFT at that frequency)."""
    w = np.hanning(len(x))
    t = np.arange(len(x)) / fs
    return float(2 * np.abs(np.sum(w * (x - x.mean()) * np.exp(-2j * np.pi * freq * t))) / w.sum())


def strongest(x: np.ndarray, fs: float) -> tuple[float, float]:
    """(frequency, peak amplitude) of the largest tone above 0.5 Hz, refined to 0.01 Hz."""
    spec = np.abs(np.fft.rfft((x - x.mean()) * np.hanning(len(x))))
    f = np.fft.rfftfreq(len(x), 1 / fs)
    spec[f < 0.5] = 0
    f0 = f[int(np.argmax(spec))]
    grid = np.arange(max(0.5, f0 - 0.3), f0 + 0.3, 0.01)
    amps = [tone(x, fs, g) for g in grid]
    k = int(np.argmax(amps))
    return float(grid[k]), float(amps[k])


class ScopeWindow(QMainWindow):
    def __init__(self, dev: Device, link: str, freq: float | None, vin_mvpp: float | None,
                 window_s: float, recorder: StreamRecorder | None = None, flicker=None) -> None:
        super().__init__()
        self.setWindowTitle("SSVEP bench scope" + (f" — recording {recorder.folder.name}" if recorder else ""))
        self.resize(1400, 950)
        self.dev, self.link, self.recorder = dev, link, recorder
        self.freq, self.vin_mvpp, self.window_s = freq, vin_mvpp, window_s
        self.status: P.Status | None = None
        self.ring: Ring | None = None
        self.channels: list[int] = []
        self.frozen = False
        self.ticks = 0
        self.flicker = flicker            # (process, events queue, abort event) or None
        self.flick: dict | None = None    # latest flicker setting
        self.flick_t = 0.0                # perf_counter when it reached the screen
        # Set by ssvep_host.session when the events come from a timed stimulus session.
        self.stim_waveform = ""
        self.stim_total = 0
        self.stim_ended = ""
        self.close_when_done = False

        pg.setConfigOptions(antialias=False, background="w", foreground="k")
        split = QSplitter(Qt.Orientation.Vertical)

        self.traces = pg.GraphicsLayoutWidget()
        self.curves: dict[int, pg.PlotDataItem] = {}
        first = None
        for row, ch in enumerate(CHANNELS):
            p = self.traces.addPlot(row=row, col=0)
            p.setLabel("left", LABELS[ch], units="V")
            p.showGrid(x=True, y=True, alpha=0.3)
            p.setDownsampling(auto=True, mode="peak")
            p.setClipToView(True)
            p.setXRange(-window_s, 0, padding=0)
            if first is None:
                first = p
            else:
                p.setXLink(first)
            if row == len(CHANNELS) - 1:
                p.setLabel("bottom", "time", units="s")
            self.curves[ch] = p.plot(pen=pg.mkPen(COLORS[ch], width=1), connect="finite")
        split.addWidget(self.traces)

        bottom = QSplitter(Qt.Orientation.Horizontal)
        self.bottom = bottom              # live.py adds its decoder panel here
        self.spec = pg.PlotWidget()
        self.spec.setLogMode(x=False, y=True)
        self.spec.showGrid(x=True, y=True, alpha=0.3)
        self.spec.setLabel("left", "PSD at the electrode", units="V²/Hz")
        self.spec.setLabel("bottom", "frequency", units="Hz")
        self.spec.setTitle(f"EEG power spectrum (last {SPECTRUM_S:.0f} s, Welch)")
        self.spec.addLegend(offset=(-10, 10))
        self.spec.addItem(pg.InfiniteLine(60, pen=pg.mkPen("#888", style=Qt.PenStyle.DashLine),
                                          label="60 Hz", labelOpts={"position": 0.95}))
        self.f_lines = [pg.InfiniteLine(0, pen=pg.mkPen("#e11d48", style=Qt.PenStyle.DotLine),
                                        label="", labelOpts={"position": pos})
                        for pos in (0.85, 0.75)]
        for line in self.f_lines:
            self.spec.addItem(line)
        self.mark_freq(freq)
        self.spec_curves = {ch: self.spec.plot(pen=pg.mkPen(COLORS[ch], width=1.2), name=LABELS[ch])
                            for ch in P.EEG_CHANNELS}
        bottom.addWidget(self.spec)

        self.table = QLabel("waiting for data…")
        self.table.setFont(QFont("Consolas", 10))
        self.table.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self.table.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.table.setMargin(8)
        bottom.addWidget(self.table)
        bottom.setStretchFactor(0, 3)
        bottom.setStretchFactor(1, 2)
        bottom.setSizes([840, 560])
        split.addWidget(bottom)
        split.setSizes([620, 330])
        self.setCentralWidget(split)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(100)

    # ---------------------------------------------------------------- data

    def tick(self) -> None:
        if self.dev.error:
            self.statusBar().showMessage(self.dev.error)
            self.dev.error = ""
        while True:
            try:
                t, msg = self.dev.packets.get_nowait()
            except queue.Empty:
                break
            if isinstance(msg, P.Status):
                self.status = msg
                self.show_status()
            elif self.status is not None:  # need the gains and rate first
                self.add(msg)
                if self.recorder:
                    self.recorder.add_packet(t, msg, self.status)
        self.poll_flicker()
        self.ticks += 1
        if self.recorder and self.ticks % 10 == 0:
            self.recorder.flush()
        if self.ring is None or self.frozen:
            return
        self.draw_traces()
        if self.ticks % 5 == 0:
            self.draw_spectrum_and_table()

    def add(self, pkt: P.DataPacket) -> None:
        fs = self.status.fs
        if self.ring is None or pkt.channels != self.channels or self.ring.fs != fs:
            self.channels = pkt.channels
            self.ring = Ring(len(self.channels), fs, self.window_s)
        vpc = np.array([P.volts_per_code(self.status.gain[ch]) for ch in self.channels])
        self.ring.add(pkt.first_index, pkt.samples * vpc)

    def mark_freq(self, freq: float | None) -> None:
        """Dotted spectrum lines at the frequency under test and (with --flicker) its 2nd harmonic."""
        for k, line in enumerate(self.f_lines, start=1):
            show = bool(freq) and (k == 1 or self.flicker is not None)
            line.setVisible(show)
            if show:
                line.setValue(k * freq)
                line.label.setFormat(f"{k * freq:.2f} Hz" if k == 1 else "2f")

    def poll_flicker(self) -> None:
        if self.flicker is None:
            return
        _, events, _ = self.flicker
        while True:
            try:
                ev = events.get_nowait()
            except queue.Empty:
                break
            if self.recorder:
                self.recorder.add_event(ev)
            if ev["kind"] == "flicker":
                self.flick, self.flick_t = ev, ev["t_swap"]
                self.freq = ev["freq"]
                self.mark_freq(self.freq)
            elif ev["kind"] == "flicker_closed":
                self.flick = None
            # Events from a stimulus session (python -m ssvep_host.session).
            elif ev["kind"] == "stim_start":
                self.flick = dict(freq=ev["freq"], waveform=self.stim_waveform, on=True,
                                  trial=ev["trial"])
                self.flick_t = ev["t_swap"]
                self.freq = ev["freq"]
                self.mark_freq(self.freq)
            elif ev["kind"] == "rest_start" and self.flick is not None:
                self.flick = dict(self.flick, on=False)
                self.flick_t = ev["t_swap"]
            elif ev["kind"] in ("done", "aborted"):
                self.stim_ended = ev["kind"]
                if self.close_when_done:
                    QTimer.singleShot(1500, self.close)

    def display_scale(self, ch: int) -> float:
        """ADC volts to plotted volts: EEG referred to the electrode, photodiode as is."""
        return 1 / P.INA_GAIN if ch in P.EEG_CHANNELS else 1.0

    # ---------------------------------------------------------------- drawing

    def draw_traces(self) -> None:
        r = self.ring
        t = (np.arange(r.n) - r.n) / r.fs
        for i, ch in enumerate(self.channels):
            if ch in self.curves:
                self.curves[ch].setData(t, r.buf[:, i] * self.display_scale(ch))

    def draw_spectrum_and_table(self) -> None:
        from scipy.signal import welch

        r, st = self.ring, self.status
        fs = r.fs
        seg = r.tail(SPECTRUM_S)
        recent = r.tail(STATS_S)
        snr_cols = self.flicker is not None and self.freq is not None
        if snr_cols and self.flick is not None:
            # Only data since the flicker last changed.
            since = int((time.perf_counter() - self.flick_t) * fs)
            if since < len(seg):
                seg = seg[-since:] if since > 0 else seg[:0]
        rows = [f"{'channel':<17}{'DC @ADC':>10}{'rms':>12}{'peak f':>9}{'amplitude':>13}"
                + (f"{'gain':>8}" if self.vin_mvpp else "")
                + (f"{'SNR f':>8}{'SNR 2f':>8}" if snr_cols else "")]

        for i, ch in enumerate(self.channels):
            if ch not in CHANNELS:
                continue
            eeg = ch in P.EEG_CHANNELS
            scale = self.display_scale(ch)
            if len(recent) < fs:
                rows.append(f"{LABELS[ch]:<17}  (collecting)")
                continue
            adc = recent[:, i]
            dc_mv = adc.mean() * 1e3
            rms = adc.std() * scale
            line = f"{LABELS[ch]:<17}{dc_mv:>+8.1f}mV{fmt(rms, eeg):>12}"

            if len(seg) >= 2 * fs:
                x = seg[:, i]
                if self.freq:
                    f0, amp = self.freq, tone(x, fs, self.freq)
                else:
                    f0, amp = strongest(x, fs)
                line += f"{f0:>7.2f}Hz{fmt(amp * scale, eeg, 'pk'):>13}"
                if self.vin_mvpp and eeg:
                    line += f"{amp / (self.vin_mvpp / 2e3):>8.1f}"
                if eeg and ch in self.spec_curves:
                    f, pxx = welch(x - x.mean(), fs, nperseg=min(len(x), int(4 * fs)))
                    self.spec_curves[ch].setData(f[1:], pxx[1:] * scale**2 + 1e-30)
                    if snr_cols:
                        line += "".join(f"{snr(f, pxx, k * self.freq):>8.1f}" for k in (1, 2))
            elif snr_cols and eeg:
                line += f"   (settling, {max(0.0, 2 - len(seg) / fs):.0f} s)"

            flags = []
            if np.nanmax(np.abs(r.tail(2.0)[:, i])) > CLIP_V:
                flags.append("CLIP")
            if eeg and st.mux[ch] == 0 and adc.std() < FLAT_ADC_V:
                flags.append("FLAT")
            rows.append(line + ("  " + " ".join(flags) if flags else ""))

        notes = ["", "EEG rms / amplitude: at the electrode (ADC ÷ %.0f)." % P.INA_GAIN,
                 "DC @ADC: INA output minus vref; should sit near 0."]
        if self.vin_mvpp:
            notes.append(f"gain = ADC peak / input peak ({self.vin_mvpp:g} mVpp in); expect ~{P.INA_GAIN:.0f}.")
        if self.flicker is not None:
            fl = self.flick
            if self.stim_ended:
                notes.append(f"stimulus {self.stim_ended}")
            elif fl is None:
                notes.append("stimulus: starting..." if self.flicker[0].is_alive() else "stimulus: window closed")
            else:
                trial = f"trial {fl['trial'] + 1}/{self.stim_total}  " if "trial" in fl else ""
                state = f"{fl['freq']:.2f} Hz {fl['waveform']}" if fl["on"] else "OFF (rest)"
                notes.append(f"{trial}{state}{'  UNEVEN' if fl['on'] and fl.get('uneven') else ''}, "
                             f"{time.perf_counter() - self.flick_t:.0f} s since change")
            notes.append("SNR = power at f (2f) / mean of bins 0.5-1.5 Hz away; SSVEP: several x 1.")
        if self.frozen:
            notes.append("FROZEN (space to resume)")
        self.table.setText("\n".join(rows + notes))

    def show_status(self) -> None:
        s = self.status
        mux = ",".join(P.MUX_NAMES[s.mux[ch]] for ch in CHANNELS)
        parts = [self.link, f"ADC 0x{s.adc_id:04X}", f"{s.fs:.2f} SPS",
                 f"battery {s.battery_mv / 1000:.2f} V",
                 "streaming" if s.has(P.STATUS_FLAG_STREAMING) else "NOT streaming",
                 f"dropped {s.dropped}", f"CRC errors {s.crc_errors}", f"inputs {mux}"]
        if s.error:
            parts.append("ERROR: " + P.ERRORS.get(s.error, str(s.error)))
        if s.has(P.STATUS_FLAG_VBUS):
            parts.append("USB POWER: not safe on a person")
        rec = self.recorder
        if rec and rec.n_samples:
            secs = int(rec.n_samples / rec.fs)
            parts.append(f"REC {secs // 3600}:{secs // 60 % 60:02d}:{secs % 60:02d}  {rec.megabytes:.1f} MB")
        self.statusBar().showMessage("   |   ".join(parts))

    def keyPressEvent(self, e) -> None:
        if e.key() == Qt.Key.Key_Space:
            self.frozen = not self.frozen
            if self.frozen:
                self.draw_spectrum_and_table()
        else:
            super().keyPressEvent(e)


def snr(f: np.ndarray, pxx: np.ndarray, f0: float) -> float:
    """Power in the bin at f0 over the mean of the bins 0.5-1.5 Hz either side."""
    if f0 >= f[-1] - 1.5:
        return float("nan")
    d = np.abs(f - f0)
    side = pxx[(d >= 0.5) & (d <= 1.5)]
    return float(pxx[int(np.argmin(d))] / side.mean()) if len(side) and side.mean() > 0 else float("nan")


def fmt(v: float, eeg: bool, suffix: str = "") -> str:
    """Microvolts for EEG, millivolts for the photodiode."""
    return f"{v * 1e6:.2f} µV{suffix}" if eeg else f"{v * 1e3:.2f} mV{suffix}"


def connect(dev: Device, tries: int = 6) -> None:
    """Open the link, retrying briefly: a USB port can be listed a moment before Windows
    lets it open, and a loose plug drops it."""
    import time
    for k in range(tries):
        try:
            dev.connect()
            return
        except Exception as e:
            if not isinstance(dev, SerialDevice) or k == tries - 1:
                raise SystemExit(f"could not open {getattr(dev, 'port', 'the board')}: {e}\n"
                                 "If the XIAO's green light flickers when the cable moves, "
                                 "the USB plug is not making steady contact.")
            time.sleep(0.5)


def open_link(port: str | None, ble: bool, sim: bool) -> tuple[Device, str]:
    """Connected device and a name for it: simulator, first BLE board, or USB serial."""
    if sim:
        dev, name = SimDevice(), "simulator"
    elif ble:
        found = BleDevice.scan()
        if not found:
            raise SystemExit("no SSVEP board advertising (is it switched on, with the blue LED "
                             "blinking? Is Bluetooth on in Windows?)")
        dev, name = BleDevice(found[0][1]), f"BLE {found[0][1]}"
    else:
        port = port or find_xiao()
        dev, name = SerialDevice(port), f"USB {port}"
    connect(dev)
    return dev, name


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    link = ap.add_mutually_exclusive_group()
    link.add_argument("--port", help="serial port; default: the first XIAO found")
    link.add_argument("--ble", action="store_true", help="connect over BLE (first board found)")
    link.add_argument("--sim", action="store_true", help="simulated board")
    ap.add_argument("--mux", choices=MUX, help="input mode for channels 0-4; restored to normal on exit")
    ap.add_argument("--freq", type=float, help="generator frequency in Hz (default: strongest tone)")
    ap.add_argument("--vin-mvpp", type=float, help="input amplitude at the electrodes, mVpp; shows gain")
    ap.add_argument("--window", type=float, default=30.0, help="seconds shown (default 30)")
    ap.add_argument("--no-record", action="store_true", help="view only, save nothing")
    ap.add_argument("--note", default="", help="text saved with the recording")
    ap.add_argument("--flicker", nargs="?", type=float, const=15.0, metavar="HZ",
                    help="open a flashing target window (default 15 Hz); keys in that window change it")
    ap.add_argument("--waveform", default="square", choices=["square", "sine"], help="flicker waveform")
    ap.add_argument("--screen", type=int, default=0, help="monitor for the flicker window")
    ap.add_argument("--fullscreen", action="store_true", help="flicker window fullscreen (F toggles)")
    ap.add_argument("--finish", type=Path, metavar="FOLDER",
                    help="pack a recording that was cut short, then exit")
    a = ap.parse_args()

    if a.finish:
        out = finish_folder(a.finish)
        print(f"packed {out}" if out else f"{a.finish}: no data to pack")
        return

    dev, name = open_link(a.port, a.ble, a.sim)

    def send(op: int, *args: int) -> None:
        dev.send(P.command(op, *args))

    if a.mux:
        for ch in CHANNELS:
            send(P.CMD_SET_MUX, ch, MUX[a.mux])
    send(P.CMD_START)
    send(P.CMD_STATUS)

    rec = None if a.no_record else StreamRecorder(SESSIONS, dict(
        source="scope", link=name, mux=a.mux or "normal", freq=a.freq, vin_mvpp=a.vin_mvpp,
        note=a.note, flicker=a.flicker, waveform=a.waveform if a.flicker else None))
    if rec:
        print(f"recording to {rec.folder}")

    app = QApplication([])
    # Ctrl+C closes the window cleanly (the 100 ms timer lets Python see the signal).
    signal.signal(signal.SIGINT, lambda *_: app.quit())
    flicker = None
    if a.flicker:
        from .stim import flicker as fl
        flicker = fl.start(a.flicker, a.waveform, a.screen, a.fullscreen)
    w = ScopeWindow(dev, name, a.flicker or a.freq, a.vin_mvpp, a.window, rec, flicker)
    w.show()
    app.exec()
    if flicker:
        proc, _, abort = flicker
        abort.set()
        proc.join(2.0)
        if proc.is_alive():
            proc.terminate()
        w.poll_flicker()  # keep the last events

    try:
        send(P.CMD_STOP)
        if a.mux and a.mux != "normal":
            for ch in CHANNELS:
                send(P.CMD_SET_MUX, ch, MUX["normal"])
        time.sleep(0.2)
        dev.disconnect()
    except Exception as e:  # link already gone (cable pulled); the recording is still on disk
        print(f"could not stop the board cleanly: {e}")
    if rec:
        print("saving…")
        out = rec.finish(w.status)
        if out:
            print(f"saved {out} ({rec.n_samples / rec.fs / 60:.1f} min)")
        else:
            print("nothing recorded")


if __name__ == "__main__":
    main()
