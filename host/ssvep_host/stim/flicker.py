"""Free-running flicker for live SSVEP checks: one large target at a frequency you change
with the keyboard while watching the scope.

    python -m ssvep_host.stim.flicker 15            # on its own, no board
    python -m ssvep_host.scope --ble --flicker 15   # with the scope, which follows it

Keys (click the flicker window first):
    Up / Down      next / previous frequency (square: the even-frame ones; sine: 0.5 Hz)
    Shift+Up/Down  0.1 Hz
    digits, Enter  type a frequency, e.g. 1 2 . 5 Enter
    S              square / sine
    Space          flicker on / off (off = steady grey, for a baseline)
    F              fullscreen on / off
    Esc            close

Timing is the same as the stimulus window: luminance is a function of the vsync index,
so the frequency is exact even when Windows drops a frame. A square wave is only even
when a cycle is a whole, even number of frames (60 Hz display: 30, 15, 10, 7.5, 6 Hz...);
other square frequencies alternate long and short halves, and the label says "uneven".
Sine works at any frequency below half the refresh rate.

Every change is sent as an event {kind: "flicker", freq, waveform, on, t_swap}, where
t_swap is time.perf_counter() when the first frame at the new setting reached the screen.
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import queue
import time

from .window import MEASURE_FRAMES, estimate_period, target_luminance, uneven_frequencies

PATCH_PX = 60   # photodiode patch, bottom-left, follows the target


def square_steps(refresh: float, lo: float = 1.0) -> list[float]:
    """Square-wave frequencies with a whole, even number of frames per cycle, ascending."""
    out, n = [], 2
    while refresh / n >= lo:
        out.append(refresh / n)
        n += 2
    return sorted(out)


def run_flicker(freq: float, waveform: str, screen: int, fullscreen: bool, events, abort) -> None:
    """Process entry point."""
    from PyQt6.QtCore import QRectF, Qt
    from PyQt6.QtGui import QColor, QFont, QGuiApplication, QPainter, QSurfaceFormat
    from PyQt6.QtOpenGL import QOpenGLWindow

    fmt = QSurfaceFormat()
    fmt.setSwapInterval(1)
    QSurfaceFormat.setDefaultFormat(fmt)
    app = QGuiApplication([])

    class FlickerWindow(QOpenGLWindow):
        def __init__(self) -> None:
            super().__init__()
            self.setTitle("SSVEP flicker")
            self.freq, self.waveform, self.on = freq, waveform, True
            self.typed = ""
            self.refresh = self.period = self.t_origin = 0.0
            self.swap_times: list[float] = []
            self.last_f = -1
            self.change_f = 0          # vsync index where the current setting started
            self.drops = 0
            self.pending: dict | None = None
            self.frameSwapped.connect(self.on_swapped)

        # -- timing ---------------------------------------------------------------
        def on_swapped(self) -> None:
            t = time.perf_counter()
            self.swap_times.append(t)
            if len(self.swap_times) > 4 * MEASURE_FRAMES:
                del self.swap_times[:-MEASURE_FRAMES]
            if self.pending is not None:
                events.put(dict(self.pending, t_swap=t, drops=self.drops))
                self.pending = None
            if abort.is_set():
                app.quit()
                return
            if not self.refresh and len(self.swap_times) >= MEASURE_FRAMES:
                nominal = self.screen().refreshRate()
                measured = 1.0 / estimate_period(self.swap_times[10:], nominal)
                self.refresh = nominal if nominal > 0 else measured
                self.period = 1.0 / self.refresh
                self.t_origin = self.swap_times[-1] + self.period
                events.put(dict(kind="refresh", hz=self.refresh, measured_hz=measured,
                                nominal_hz=nominal, mode="flicker"))
                self.set(self.freq)
            self.update()

        def set(self, freq: float | None = None, waveform: str | None = None,
                on: bool | None = None) -> None:
            if freq is not None:
                self.freq = max(0.5, min(freq, self.refresh / 2 if self.refresh else 60.0))
            if waveform is not None:
                self.waveform = waveform
            if on is not None:
                self.on = on
            self.change_f = self.last_f + 1   # restart the phase on the next frame
            self.pending = dict(kind="flicker", freq=self.freq, waveform=self.waveform, on=self.on,
                                uneven=self.uneven(), refresh=self.refresh)

        def uneven(self) -> bool:
            return (self.waveform == "square" and self.refresh > 0
                    and bool(uneven_frequencies([self.freq], self.refresh)))

        def step(self, direction: int, fine: bool) -> None:
            if fine:
                self.set(round(self.freq + 0.1 * direction, 2))
            elif self.waveform == "sine":
                self.set(round(self.freq * 2 + direction) / 2)
            else:
                steps = square_steps(self.refresh)
                nxt = ([s for s in steps if s > self.freq + 1e-6] if direction > 0
                       else [s for s in steps if s < self.freq - 1e-6])
                if nxt:
                    self.set(nxt[0] if direction > 0 else nxt[-1])

        # -- drawing --------------------------------------------------------------
        def paintGL(self) -> None:
            p = QPainter(self)
            w, h = self.width(), self.height()
            p.fillRect(0, 0, w, h, QColor(0, 0, 0))
            lum = 0.0
            if self.refresh:
                f = round((self.swap_times[-1] + self.period - self.t_origin) / self.period)
                f = max(f, self.last_f + 1)
                if self.last_f >= 0 and f > self.last_f + 1:
                    self.drops += f - self.last_f - 1
                self.last_f = f
                lum = (target_luminance(self.freq, 0.0, f - self.change_f, self.refresh, self.waveform)
                       if self.on else 0.5)
                side = 0.6 * min(w, h)
                rect = QRectF((w - side) / 2, (h - side) / 2 - 0.04 * h, side, side)
                p.fillRect(rect, QColor.fromRgbF(lum, lum, lum))
                dot = max(6.0, side * 0.025)  # fixation point
                p.fillRect(QRectF(rect.center().x() - dot / 2, rect.center().y() - dot / 2, dot, dot),
                           QColor(220, 40, 40))
                self.draw_label(p, w, h)
            else:
                p.setPen(QColor(110, 110, 110))
                p.drawText(QRectF(0, 0, w, h), Qt.AlignmentFlag.AlignCenter, "measuring refresh rate…")
            p.fillRect(0, h - PATCH_PX, PATCH_PX, PATCH_PX, QColor.fromRgbF(lum, lum, lum))
            p.end()

        def draw_label(self, p: QPainter, w: int, h: int) -> None:
            if self.typed:
                text = f"type a frequency: {self.typed}_   (Enter to set, Esc to cancel)"
            else:
                state = f"{self.freq:.2f} Hz {self.waveform}" if self.on else "OFF (steady grey)"
                warn = "   UNEVEN at this refresh: use S for sine or Up/Down" if self.on and self.uneven() else ""
                text = (f"{state}{warn}      display {self.refresh:.1f} Hz, missed frames {self.drops}\n"
                        "Up/Down step · Shift fine · type digits + Enter · S square/sine · "
                        "Space on/off · F fullscreen · Esc close")
            p.setFont(QFont("Segoe UI", max(9, int(h * 0.018))))
            p.setPen(QColor(150, 150, 150))
            p.drawText(QRectF(PATCH_PX + 10, h * 0.86, w - 2 * PATCH_PX - 20, h * 0.14),
                       Qt.AlignmentFlag.AlignCenter, text)

        # -- keys -----------------------------------------------------------------
        def keyPressEvent(self, e) -> None:
            k, txt = e.key(), e.text()
            fine = bool(e.modifiers() & Qt.KeyboardModifier.ShiftModifier)
            if self.typed or (txt and (txt.isdigit() or txt == ".")):
                if txt and (txt.isdigit() or txt == "."):
                    self.typed += txt
                elif k == Qt.Key.Key_Backspace:
                    self.typed = self.typed[:-1]
                elif k in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
                    try:
                        self.set(float(self.typed))
                    except ValueError:
                        pass
                    self.typed = ""
                elif k == Qt.Key.Key_Escape:
                    self.typed = ""
                return
            if not self.refresh:
                if k == Qt.Key.Key_Escape:
                    abort.set()
                return
            if k == Qt.Key.Key_Up:
                self.step(+1, fine)
            elif k == Qt.Key.Key_Down:
                self.step(-1, fine)
            elif k == Qt.Key.Key_S:
                self.set(waveform="sine" if self.waveform == "square" else "square")
            elif k == Qt.Key.Key_Space:
                self.set(on=not self.on)
            elif k == Qt.Key.Key_F:
                self.showNormal() if self.visibility() == self.Visibility.FullScreen else self.showFullScreen()
            elif k == Qt.Key.Key_Escape:
                abort.set()

    win = FlickerWindow()
    screens = QGuiApplication.screens()
    scr = screens[min(screen, len(screens) - 1)]
    win.setScreen(scr)
    g = scr.availableGeometry()
    side = int(min(g.width(), g.height()) * 0.8)
    win.setGeometry(g.x() + (g.width() - side) // 2, g.y() + (g.height() - side) // 2, side, side)
    win.showFullScreen() if fullscreen else win.show()
    app.exec()
    events.put(dict(kind="flicker_closed", t_swap=time.perf_counter(), drops=win.drops))


def start(freq: float, waveform: str = "square", screen: int = 0, fullscreen: bool = False):
    """Launch the flicker in its own process. Returns (process, events queue, abort event)."""
    ctx = mp.get_context("spawn")
    events, abort = ctx.Queue(), ctx.Event()
    proc = ctx.Process(target=run_flicker, args=(freq, waveform, screen, fullscreen, events, abort),
                       daemon=True)
    proc.start()
    return proc, events, abort


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("freq", nargs="?", type=float, default=15.0, help="starting frequency, Hz (default 15)")
    ap.add_argument("--waveform", default="square", choices=["square", "sine"])
    ap.add_argument("--screen", type=int, default=0)
    ap.add_argument("--fullscreen", action="store_true")
    a = ap.parse_args()
    proc, events, _ = start(a.freq, a.waveform, a.screen, a.fullscreen)
    while proc.is_alive() or not events.empty():
        try:
            ev = events.get(timeout=0.5)
        except queue.Empty:
            continue
        if ev["kind"] == "refresh":
            print(f"display {ev['hz']:.2f} Hz (measured {ev['measured_hz']:.2f}); "
                  f"even square-wave frequencies: "
                  + ", ".join(f"{f:g}" for f in square_steps(ev["hz"], 4.0)))
        elif ev["kind"] == "flicker":
            print(f"{ev['freq']:.2f} Hz {ev['waveform']}" + ("" if ev["on"] else " OFF")
                  + (" (uneven)" if ev["uneven"] else ""))


if __name__ == "__main__":
    main()
