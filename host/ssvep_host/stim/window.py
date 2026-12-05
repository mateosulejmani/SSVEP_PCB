"""Frame-locked stimulus window. Runs in its own process with its own QApplication so
plots, BLE and file writes in the control window can never delay a frame.

Timing rule: every luminance is a function of the vsync index, the number of refresh
periods since the schedule began, at which that frame will be on screen. Painting
happens on frameSwapped. When the system misses vsyncs (Windows does, ~16 ms stalls),
the next frame jumps ahead to the right index: the stall shows as one frame held
longer, but frequency and phase stay exact. Missed vsyncs are counted as drops, and
the photodiode records what the screen really did.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np

from .config import StimConfig

MEASURE_FRAMES = 120


@dataclass
class Segment:
    kind: str     # "lead", "cue", "stim", "rest", "white", "black"
    start: int    # frame index (relative to schedule start)
    frames: int
    trial: int = -1
    target: int = -1


def build_schedule(cfg: StimConfig, refresh: float) -> tuple[list[Segment], list[int]]:
    def nf(seconds: float) -> int:
        return max(1, round(seconds * refresh))

    order = cfg.trial_order()
    segs: list[Segment] = []
    t = 0
    for kind, frames, trial, target in [("lead", nf(cfg.lead_in_s), -1, -1)] + [
        x for k, tgt in enumerate(order)
        for x in (("cue", nf(cfg.cue_s), k, tgt), ("stim", nf(cfg.stim_s), k, tgt),
                  ("rest", nf(cfg.rest_s), k, tgt))
    ]:
        segs.append(Segment(kind, t, frames, trial, target))
        t += frames
    return segs, order


def live_schedule(cfg: StimConfig, refresh: float) -> list[Segment]:
    """Live decoding: a dark lead-in, then every target flickers until the window closes."""
    lead = max(1, round(cfg.lead_in_s * refresh))
    return [Segment("lead", 0, lead), Segment("free", lead, 10**9)]


def calibration_schedule(refresh: float, cycles: int = 3, seconds: float = 2.0) -> list[Segment]:
    n = round(seconds * refresh)
    segs, t = [Segment("black", 0, n)], n
    for _ in range(cycles):
        segs += [Segment("white", t, n), Segment("black", t + n, n)]
        t += 2 * n
    return segs


def target_rects(cfg: StimConfig, w: float, h: float) -> list[tuple[float, float, float]]:
    """(left, top, side) in pixels for each target.

    "corners" pushes targets out to the screen edges, as far apart as they can be. They
    stay at least two patch widths in from every edge, so the sync patch in its corner
    always has a black gap around it and the photodiode cannot see a target."""
    n = len(cfg.targets)
    if cfg.layout == "single":  # one target in the centre; only the cued one is drawn
        side = min(0.6 * h, w - 6 * cfg.patch_px)
        return [((w - side) / 2, (h - side) / 2, side)] * n
    if cfg.layout != "corners":
        return [(t.x * w - t.size * h / 2, t.y * h - t.size * h / 2, t.size * h) for t in cfg.targets]
    m = max(0.05 * h, 2 * cfg.patch_px)
    side = min(cfg.targets[0].size * h if n else 0, (h - 3 * m) / 2)
    lo_x, hi_x, lo_y, hi_y = m, w - m - side, m, h - m - side
    mid_y = (h - side) / 2
    corner = {"top-left": (lo_x, lo_y), "top-right": (hi_x, lo_y),
              "bottom-left": (lo_x, hi_y), "bottom-right": (hi_x, hi_y)}
    if n == 1:
        spots = [((w - side) / 2, mid_y)]
    elif n == 2:
        spots = [(lo_x, mid_y), (hi_x, mid_y)]
    elif n == 3:  # the three corners the patch is not in
        spots = [xy for name, xy in corner.items() if name != cfg.patch_corner]
    elif n == 4:
        spots = [corner["top-left"], corner["top-right"], corner["bottom-left"], corner["bottom-right"]]
    else:  # grid stretched to the edges
        cols = 3 if n <= 6 else 4
        rows = (n + cols - 1) // cols
        side = min(side, (w - (cols + 1) * m) / cols, (h - (rows + 1) * m) / rows)
        xs = [lo_x + (w - 2 * m - side) * c / (cols - 1) for c in range(cols)]
        ys = [lo_y + (h - 2 * m - side) * r / max(rows - 1, 1) for r in range(rows)]
        spots = [(xs[i % cols], ys[i // cols]) for i in range(n)]
    return [(x, y, side) for x, y in spots]


def estimate_period(times: list[float], nominal_hz: float = 0.0) -> float:
    """Refresh period from swap times that may include stalls: take the typical interval
    near the nominal rate, number every swap on that vsync grid, and fit the slope."""
    t = np.asarray(times, dtype=float)
    d = np.diff(t)
    p0 = 1.0 / nominal_hz if nominal_hz > 0 else float(np.median(d))
    near = d[(d > 0.75 * p0) & (d < 1.25 * p0)]
    p0 = float(np.median(near)) if len(near) >= 10 else float(np.median(d))
    # Number swaps from their neighbours (each gap is a small whole number of periods),
    # so an error in p0 cannot accumulate across the record.
    n = np.concatenate([[0], np.cumsum(np.maximum(1, np.round(d / p0)))])
    return float(np.polyfit(n, t, 1)[0])


def target_luminance(freq: float, phase: float, frame: int, refresh: float,
                     waveform: str = "sine") -> float:
    """Luminance 0..1 of a target on a frame. Square is white for the first half of each
    cycle (phase in radians shifts both waveforms the same way)."""
    cycles = freq * frame / refresh + phase / (2 * math.pi)
    if waveform == "square":
        return 1.0 if cycles % 1.0 < 0.5 else 0.0
    return 0.5 * (1 + math.sin(2 * math.pi * cycles))


def uneven_frequencies(freqs: list[float], refresh: float, tol: float = 0.02) -> list[float]:
    """Square-wave frequencies whose cycle is not a whole number of frames: their
    on/off halves alternate in length, so they flicker unevenly."""
    return [f for f in freqs if abs(refresh / f - round(refresh / f)) > tol
            or round(refresh / f) % 2]


def run_stimulus(mode: str, cfg_dict: dict, events, abort, luminance=None, commands=None,
                 gaze_from_mouse: bool = False) -> None:
    """Process entry point. mode: "session", "calibrate" or "live". Events go to `events`
    (a multiprocessing.Queue) as dicts; setting `abort` (an Event) ends the run.

    live: all targets flicker continuously. `commands` (a Queue) takes dicts
    {"cue": k} (red outline on target k, -1 = none) and {"select": k} (green outline: the
    decoder's choice). Each change is reported as a "cue" / "select" event with the swap
    time of the frame that first showed it. The speller also sends {"labels": [str per
    target]}, {"text": str} (typed so far), {"prompt": str} and {"progress": [k, 0..1]}
    (dwell bar beside target k); these are display only and not reported. `luminance` (the simulator's input) follows
    the gazed target: the one under the mouse with gaze_from_mouse, else the cued one."""
    from PyQt6.QtCore import QRectF, Qt, QTimer
    from PyQt6.QtGui import QColor, QCursor, QFont, QGuiApplication, QPainter, QPen, QSurfaceFormat
    from PyQt6.QtOpenGL import QOpenGLWindow

    cfg = StimConfig.from_dict(cfg_dict)

    fmt = QSurfaceFormat()
    fmt.setSwapInterval(1)
    QSurfaceFormat.setDefaultFormat(fmt)
    app = QGuiApplication([])

    def send(kind: str, **kw) -> None:
        events.put(dict(kind=kind, **kw))

    class StimWindow(QOpenGLWindow):
        def __init__(self) -> None:
            super().__init__()
            self.frame = -1               # frames painted since the window opened
            self.refresh = 0.0
            self.period = 0.0
            self.t_origin = 0.0           # when schedule frame 0 is on screen
            self.last_f = -1
            self.swap_times: list[float] = []
            self.schedule: list[Segment] = []
            self.seg_i = -1
            self.pending: list[dict] = [] # events for the frame being painted
            self.drops = 0
            self.trial_drops = 0
            self.cue = -1                 # live: target outlined red (look here)
            self.selected = -1            # live: decoder's choice, outlined green
            self.gaze_lum = 0.5           # live + simulator: luminance of the gazed target
            self.labels: list[str] = []   # speller: text on each target
            self.text: str | None = None  # speller: typed text, shown in the middle
            self.prompt = ""              # speller: line above the typed text
            self.progress = (-1, 0.0)     # speller: (target, 0..1) dwell bar
            self.fonts: dict[int, QFont] = {}
            self.frameSwapped.connect(self.on_swapped)

        # -- timing ------------------------------------------------------------
        def on_swapped(self) -> None:
            t = time.perf_counter()
            self.swap_times.append(t)
            for ev in self.pending:
                ev["t_swap"] = t
                events.put(ev)
            self.pending = []

            if abort.is_set():
                send("aborted", frame=self.frame, drops=self.drops)
                app.quit()
                return
            if not self.refresh and len(self.swap_times) >= MEASURE_FRAMES:
                self.start_schedule()
            self.update()  # next frame, painted after this vsync

        def start_schedule(self) -> None:
            # The vsync grid is the panel's rate, which Windows reports exactly. Measured
            # swaps can run slower (a throttled or covered window skips vsyncs, which the
            # vsync-time frame index absorbs) or faster (vsync forced off), so they are
            # only a check, used as the rate only when the OS gives none.
            nominal = self.screen().refreshRate()
            measured = 1.0 / estimate_period(self.swap_times[10:], nominal)
            use_nominal = nominal > 0 and abs(measured / nominal - 1) < 0.03
            self.refresh = nominal if nominal > 0 else measured
            self.period = 1.0 / self.refresh
            self.t_origin = self.swap_times[-1] + self.period
            self.first_sched_paint = self.frame
            if mode == "calibrate":
                self.schedule = calibration_schedule(self.refresh)
                order = []
            elif mode == "live":
                self.schedule, order = live_schedule(cfg, self.refresh), []
            else:
                self.schedule, order = build_schedule(cfg, self.refresh)
            self.drops = 0
            send("refresh", hz=self.refresh, measured_hz=measured, nominal_hz=nominal,
                 vsync_ok=use_nominal, order=order, waveform=cfg.waveform,
                 uneven=(uneven_frequencies([t.freq for t in cfg.targets], self.refresh)
                         if cfg.waveform == "square" else []),
                 targets=[t.__dict__ for t in cfg.targets], mode=mode)

        # -- drawing -----------------------------------------------------------
        def segment_at(self, f: int) -> Segment | None:
            while self.seg_i + 1 < len(self.schedule) and self.schedule[self.seg_i + 1].start <= f:
                self.seg_i += 1
                seg = self.schedule[self.seg_i]
                ev = dict(kind=seg.kind + "_start", frame=f, trial=seg.trial, target=seg.target)
                if seg.kind == "stim":
                    tgt = cfg.targets[seg.target]
                    ev.update(freq=tgt.freq, phase=tgt.phase)
                    self.trial_drops = 0
                if seg.kind == "rest" and seg.trial >= 0:
                    ev["drops_in_stim"] = self.trial_drops
                self.pending.append(ev)
            if self.seg_i < 0:
                return None
            seg = self.schedule[self.seg_i]
            if f >= seg.start + seg.frames:
                return None
            return seg

        def level(self, lum: float) -> QColor:
            v = max(0.0, min(1.0, lum)) ** (1.0 / cfg.gamma)
            return QColor.fromRgbF(v, v, v)

        def paintGL(self) -> None:
            self.frame += 1
            p = QPainter(self)
            w, h = self.width(), self.height()
            p.fillRect(0, 0, w, h, QColor(0, 0, 0))
            patch = 0.0

            if self.refresh:
                # Index of the vsync this frame will appear on.
                f = round((self.swap_times[-1] + self.period - self.t_origin) / self.period)
                f = max(f, self.last_f + 1)
                if self.last_f >= 0 and f > self.last_f + 1:
                    self.drops += f - self.last_f - 1
                    self.trial_drops += f - self.last_f - 1
                self.last_f = f
                self.take_commands(f)
                seg = self.segment_at(f)
                if seg is None:
                    if not self.pending:
                        send("done", frame=f, drops=self.drops,
                             painted=self.frame - self.first_sched_paint)
                        p.end()
                        QTimer.singleShot(0, app.quit)
                        return
                elif mode == "calibrate":
                    patch = 1.0 if seg.kind == "white" else 0.0
                else:
                    patch = self.draw_targets(p, seg, f, w, h)
            else:
                p.setPen(QColor(90, 90, 90))
                p.drawText(QRectF(0, 0, w, h), Qt.AlignmentFlag.AlignCenter, "measuring refresh rate…")

            self.draw_patch(p, patch, w, h)
            p.end()
            if luminance is not None:
                luminance.value = self.gaze_lum if mode == "live" else patch

        def take_commands(self, f: int) -> None:
            while commands is not None:
                try:
                    cmd = commands.get_nowait()
                except Exception:
                    return
                if "labels" in cmd:
                    self.labels = list(cmd["labels"])
                if "text" in cmd:
                    self.text = cmd["text"]
                if "prompt" in cmd:
                    self.prompt = cmd["prompt"]
                if "progress" in cmd:
                    self.progress = (int(cmd["progress"][0]), float(cmd["progress"][1]))
                for key in ("cue", "select"):
                    if key in cmd:
                        k = int(cmd[key])
                        attr = "cue" if key == "cue" else "selected"
                        if getattr(self, attr) != k:
                            setattr(self, attr, k)
                            self.pending.append(dict(kind=key, frame=f, target=k,
                                                     freq=cfg.targets[k].freq if k >= 0 else None,
                                                     **{x: v for x, v in cmd.items() if x != key}))

        def gazed(self, rects) -> int:
            if gaze_from_mouse:
                pos = self.mapFromGlobal(QCursor.pos())
                for i, (x0, y0, side) in enumerate(rects):
                    if x0 <= pos.x() <= x0 + side and y0 <= pos.y() <= y0 + side:
                        return i
                return -1
            return self.cue

        def draw_free(self, p: QPainter, seg: Segment, f: int, w: int, h: int) -> float:
            """Live: every target flickers; outlines show the cue (red) and the choice (green)."""
            rects = target_rects(cfg, w, h)
            lums = [target_luminance(t.freq, t.phase, f - seg.start, self.refresh, cfg.waveform)
                    for t in cfg.targets]
            for i, (x0, y0, side) in enumerate(rects):
                rect = QRectF(x0, y0, side, side)
                p.fillRect(rect, self.level(lums[i]))
                for k, color, off in ((self.cue, QColor(220, 40, 40), 0.12),
                                      (self.selected, QColor(40, 200, 70), 0.05)):
                    if k == i:
                        pen = QPen(color)
                        pen.setWidthF(max(4.0, side * 0.035))
                        p.setPen(pen)
                        p.drawRect(rect.adjusted(-side * off, -side * off, side * off, side * off))
            if self.labels or self.text is not None:
                self.draw_speller(p, rects, w, h)
            elif 0 <= self.selected < len(cfg.targets):
                p.setPen(QColor(40, 200, 70))
                p.setFont(self.font_px(max(18, h // 20)))
                p.drawText(QRectF(0, 0, w, h), Qt.AlignmentFlag.AlignCenter,
                           f"{cfg.targets[self.selected].freq:g} Hz")
            g = self.gazed(rects)
            self.gaze_lum = lums[g] if 0 <= g < len(lums) else 0.5
            k = self.cue if self.cue >= 0 else 0
            return lums[k] if lums else 0.0

        def font_px(self, px: int, bold: bool = False) -> QFont:
            key = px * 2 + bold
            if key not in self.fonts:
                font = QFont()
                font.setPixelSize(max(8, px))
                font.setBold(bold)
                self.fonts[key] = font
            return self.fonts[key]

        def draw_speller(self, p: QPainter, rects, w: int, h: int) -> None:
            """Speller: a label on each target, a dwell bar beside the leading one, and the
            typed text (with the prompt above it) in the middle of the screen."""
            flags = Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap
            for i, (x0, y0, side) in enumerate(rects):
                label = self.labels[i] if i < len(self.labels) else ""
                if label:
                    size = 0.32 if len(label) <= 5 else 0.13
                    p.setFont(self.font_px(int(side * size), bold=True))
                    p.setPen(QColor(255, 140, 0))
                    p.drawText(QRectF(x0 + side * 0.06, y0, side * 0.88, side), flags, label)
                k, frac = self.progress
                if k == i and frac > 0:
                    bar_h = max(8.0, side * 0.06)
                    top = y0 + side * 1.17 if y0 + side / 2 < h / 2 else y0 - side * 0.17 - bar_h
                    p.fillRect(QRectF(x0, top, side, bar_h), QColor(60, 60, 60))
                    p.fillRect(QRectF(x0, top, side * min(frac, 1.0), bar_h), QColor(40, 200, 70))
            if self.text is not None:
                mid = QRectF(0, h * 0.40, w, h * 0.14)
                p.setPen(QColor(240, 240, 240))
                p.setFont(self.font_px(h // 12))
                shown = self.text[-18:] + "_"   # steady cursor: a blinking one would flicker too
                p.drawText(mid, Qt.AlignmentFlag.AlignCenter, shown)
            if self.prompt:
                p.setPen(QColor(150, 150, 150))
                p.setFont(self.font_px(h // 28))
                p.drawText(QRectF(0, h * 0.30, w, h * 0.09), Qt.AlignmentFlag.AlignCenter, self.prompt)

        def draw_targets(self, p: QPainter, seg: Segment, f: int, w: int, h: int) -> float:
            if seg.kind == "free":
                return self.draw_free(p, seg, f, w, h)
            patch = 0.0
            for i, (tgt, (x0, y0, side)) in enumerate(zip(cfg.targets, target_rects(cfg, w, h))):
                if cfg.layout == "single" and i != seg.target:
                    continue
                rect = QRectF(x0, y0, side, side)
                if seg.kind == "stim":
                    lum = target_luminance(tgt.freq, tgt.phase, f - seg.start, self.refresh,
                                           cfg.waveform)
                    if i == seg.target:
                        marker = f - seg.start < cfg.onset_marker_frames
                        patch = 1.0 if marker else lum
                elif seg.kind == "lead":
                    lum = 0.0
                else:
                    lum = cfg.idle_level
                p.fillRect(rect, self.level(lum))
                if cfg.layout == "single" and seg.kind != "lead":  # fixation point
                    dot = max(6.0, side * 0.025)
                    c = rect.center()
                    p.fillRect(QRectF(c.x() - dot / 2, c.y() - dot / 2, dot, dot), QColor(220, 40, 40))
                if seg.kind == "cue" and i == seg.target:
                    pen = QPen(QColor(220, 40, 40))
                    pen.setWidthF(max(4.0, side * 0.04))
                    p.setPen(pen)
                    p.drawRect(rect.adjusted(-side * 0.08, -side * 0.08, side * 0.08, side * 0.08))
            return patch

        def draw_patch(self, p: QPainter, lum: float, w: int, h: int) -> None:
            s = cfg.patch_px
            x = 0 if "left" in cfg.patch_corner else w - s
            y = 0 if "top" in cfg.patch_corner else h - s
            p.fillRect(x, y, s, s, self.level(lum))

        def keyPressEvent(self, e) -> None:
            if e.key() == Qt.Key.Key_Escape:
                abort.set()
            elif mode == "live" and e.text():
                send("key", key=e.text())

    win = StimWindow()
    screens = QGuiApplication.screens()
    screen = screens[min(cfg.screen, len(screens) - 1)]
    win.setScreen(screen)
    if cfg.windowed:
        win.resize(640, 360)
        win.show()
    else:
        win.setGeometry(screen.geometry())
        if not gaze_from_mouse:
            win.setCursor(Qt.CursorShape.BlankCursor)
        win.showFullScreen()
    app.exec()
