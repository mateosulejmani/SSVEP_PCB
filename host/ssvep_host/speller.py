"""SSVEP speller: type by looking at four flickering boxes.

    python -m ssvep_host.speller                          # type anything
    python -m ssvep_host.speller --phrase "HELLO WORLD"   # copy a phrase; red outline = where to look
    python -m ssvep_host.speller --sim --windowed --phrase "HI"   # no hardware: watch it type itself
    python -m ssvep_host.speller --sim --windowed         # no hardware: the mouse is your gaze

Each letter takes three choices, one box at a time:

    1. a group of 7:     A-G  |  H-N  |  O-U  |  V-Z space del
    2. part of it:       e.g. A B C  |  D E  |  F G  |  back
    3. the letter:       e.g. A  |  B  |  C  |  back

"back" (bottom right) goes up a step if you picked the wrong group; "del" deletes the
last character.

A box is chosen only after you have held your gaze on it for --dwell seconds (default 1
when typing freely, 2 when copying a --phrase):
every 0.25 s the decoder (FBCCA, the same as `live`) names the box that leads by the
score margin, and that box's green bar grows by 0.25 s. Updates naming a different box,
or no box, shrink every other bar by the same amount, so a few noisy updates slow a
choice down but cannot make one. When a bar is full the box is chosen: it gets a green
outline, the labels change, and nothing is decoded for --pause seconds (default 1) while
you find the next box. The decoder then starts afresh, so data from before the choice is
never used. In practice a choice takes the 1 s the decoder needs to start plus the dwell,
so about 2-3 s plus the pause, and about 9-12 s per letter.

With --phrase, the box to look at next is outlined red (--no-hints turns that off), and
when the phrase is done, the time, the choices that went the way the hint said and
characters per minute are printed and saved. Keys in the stimulus window: [ / ] shorten
or lengthen the dwell by 0.25 s, + / - change the margin, Esc ends. Everything is
recorded to sessions/speller-<time>/ (EEG, every decoder update and every choice), with
the text in typed.txt.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from .live import STEP_S, LiveWindow, add_common_args, run_app
from .online import itr_bits_per_min

SYMBOLS = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ") + ["SPC", "DEL"]
BACK = "BACK"
SHOWN = {"SPC": "space", "DEL": "del", BACK: "back"}


def chunks(items: list, n: int) -> list[list]:
    """Split items into n near-equal runs, longer ones first (some may be empty)."""
    q, r = divmod(len(items), n)
    out, i = [], 0
    for j in range(n):
        k = q + (j < r)
        out.append(items[i:i + k])
        i += k
    return out


class Speller:
    """The choice tree: the top level splits the symbols over all targets; below it, the
    last target is "back" and the rest split the group further, down to one symbol."""

    def __init__(self, n_targets: int, symbols: list[str] = SYMBOLS) -> None:
        if n_targets < 3:
            raise ValueError("the speller needs at least 3 targets")
        self.n = n_targets
        self.root = list(symbols)
        self.stack = [self.root]

    @property
    def depth(self) -> int:
        return len(self.stack) - 1

    def options(self) -> list:
        node = self.stack[-1]
        if len(self.stack) == 1:
            return chunks(node, self.n)
        return chunks(node, self.n - 1) + [BACK]

    def labels(self) -> list[str]:
        out = []
        for opt in self.options():
            if opt == BACK:
                out.append(SHOWN[BACK])
            else:
                out.append(" ".join(SHOWN.get(s, s) for s in opt))
        return out

    def choose(self, i: int) -> str | None:
        """Take option i. Returns the symbol typed, if this choice finished one."""
        opt = self.options()[i]
        if opt == BACK:
            if len(self.stack) > 1:
                self.stack.pop()
            return None
        if not opt:
            return None
        if len(opt) == 1:
            self.stack = [self.root]
            return opt[0]
        self.stack.append(opt)
        return None

    def option_for(self, symbol: str) -> int:
        """The option that leads to `symbol` (back if it is not under this group)."""
        for i, opt in enumerate(self.options()):
            if opt != BACK and symbol in opt:
                return i
        return self.n - 1 if len(self.stack) > 1 else -1


def apply(text: str, symbol: str | None) -> str:
    if symbol is None:
        return text
    if symbol == "DEL":
        return text[:-1]
    return text + (" " if symbol == "SPC" else symbol)


def next_symbol(text: str, phrase: str) -> str | None:
    """What to type next to reach `phrase`: delete back to the last correct character,
    then the next one. None when done."""
    if not phrase.startswith(text):
        return "DEL"
    if len(text) >= len(phrase):
        return None
    c = phrase[len(text)]
    return "SPC" if c == " " else c


class Dwell:
    """Leaky dwell timer per target. Each update the decoder's candidate (-1 = none) gains
    `step` seconds and every other target loses `step`; a target is chosen when it
    reaches `dwell_s`."""

    def __init__(self, n: int, dwell_s: float, step: float = STEP_S) -> None:
        self.n, self.dwell_s, self.step = n, dwell_s, step
        self.held = np.zeros(n)

    def clear(self) -> None:
        self.held[:] = 0

    def update(self, candidate: int) -> int:
        gain = np.zeros(self.n, bool)
        if candidate >= 0:
            gain[candidate] = True
        self.held = np.where(gain, self.held + self.step, np.maximum(self.held - self.step, 0))
        k = int(np.argmax(self.held))
        if self.held[k] >= self.dwell_s - 1e-9:
            self.clear()
            return k
        return -1

    def leader(self) -> tuple[int, float]:
        k = int(np.argmax(self.held))
        return (k, float(self.held[k] / self.dwell_s)) if self.held[k] > 0 else (-1, 0.0)


class SpellerWindow(LiveWindow):
    def __init__(self, dev, name, rec, stim, commands, decoder_kw: dict, freqs: list[float],
                 dwell_s: float, pause_s: float, phrase: str, hints: bool) -> None:
        super().__init__(dev, name, rec, stim, commands, decoder_kw, freqs, None)
        self.setWindowTitle("SSVEP speller" + (f" — recording {rec.folder.name}" if rec else ""))
        self.stim_ended = "running (speller)"
        self.sp = Speller(len(freqs))
        self.dwell = Dwell(len(freqs), dwell_s)
        self.pause_s = pause_s
        self.phrase, self.hints = phrase, hints
        self.typed = ""
        self.paused_until: float | None = None
        self.done = False
        self.log: list[dict] = []
        self.push_display()

    # ----------------------------------------------------------------- display

    def hint(self) -> int:
        sym = next_symbol(self.typed, self.phrase) if self.phrase else None
        return self.sp.option_for(sym) if sym else -1

    def push_display(self) -> None:
        prompt = (f"copy:  {self.phrase}" if self.phrase
                  else "look at a box until its green bar fills")
        self.send_cmd(labels=self.sp.labels(), text=self.typed, prompt=prompt, progress=[-1, 0.0])
        self.send_cmd(cue=self.hint() if self.hints and not self.done else -1)

    def extra_lines(self) -> list[str]:
        k, frac = self.dwell.leader()
        lead = f"{self.sp.labels()[k]!r} {frac * self.dwell.dwell_s:.2f}/{self.dwell.dwell_s:.2f} s" \
            if k >= 0 else "none"
        lines = ["", f"typed:  {self.typed!r}", f"step {self.sp.depth + 1} of 3, dwell: {lead}"
                 + ("  (pause)" if self.paused_until else "")]
        if self.phrase:
            ok = sum(e["option"] == e["hint"] for e in self.log)
            lines.append(f"copying {self.phrase!r}: {len(self.log)} choices, {ok} as hinted")
        if self.summary_text:
            lines.append(self.summary_text)
        lines.append("keys: [ / ] dwell -/+ 0.25 s")
        return lines

    # ----------------------------------------------------------------- decoding

    def on_decision(self, d) -> None:
        if self.done or self.paused_until is not None:
            return
        k = self.dwell.update(d.candidate)
        if k >= 0:
            self.choose(k)
        else:
            lead, frac = self.dwell.leader()
            self.send_cmd(progress=[lead, frac])

    def choose(self, k: int) -> None:
        now = time.perf_counter()
        hint, label = self.hint(), self.sp.labels()[k]
        sym = self.sp.choose(k)
        self.typed = apply(self.typed, sym)
        entry = dict(t=now, option=k, label=label, hint=hint, symbol=sym, text=self.typed)
        self.log.append(entry)
        if self.recorder:
            self.recorder.add_event(dict(kind="speller", **entry))
        print(f"chose {label!r:>16}" + (f"  -> typed {self.typed!r}" if sym else "")
              + ("" if hint < 0 or hint == k else "   (hint was another box)"))
        if self.phrase and self.typed == self.phrase:
            self.done = True
        self.send_cmd(select=k)
        self.push_display()
        self.paused_until = now + self.pause_s

    def clock(self) -> None:
        if self.paused_until is None or time.perf_counter() < self.paused_until:
            return
        self.paused_until = None
        self.send_cmd(select=-1)
        self.dwell.clear()
        if self.done:
            self.finish()
        elif self.decoder():
            self.dec.reset(self.index_at(time.perf_counter()))

    def finish(self) -> None:
        elapsed = self.log[-1]["t"] - self.free_t
        n = len(self.log)
        ok = sum(e["option"] == e["hint"] for e in self.log)
        p = ok / n
        per = elapsed / n
        self.summary_text = (f"typed {self.phrase!r} in {elapsed:.0f} s: {n} choices "
                             f"({per:.1f} s each), {ok} as hinted ({100 * p:.0f}%), "
                             f"{len(self.phrase) / elapsed * 60:.1f} characters/min, "
                             f"ITR {itr_bits_per_min(self.sp.n, p, per):.1f} bits/min")
        print("\n" + self.summary_text)
        if self.recorder:
            self.recorder.add_event(dict(kind="speller_done", phrase=self.phrase, elapsed_s=elapsed,
                                         choices=n, as_hinted=ok))
        self.stim_ended = "phrase done"
        self.send_cmd(prompt="done: " + self.summary_text.split(":")[1].strip())
        self.flicker[2].set()

    def on_key(self, key: str) -> None:
        if key in ("[", "]"):
            d = self.dwell.dwell_s + (0.25 if key == "]" else -0.25)
            self.dwell.dwell_s = max(0.5, d)
            print(f"dwell {self.dwell.dwell_s:.2f} s")
        else:
            super().on_key(key)

    def save_files(self, folder: Path) -> None:
        body = self.typed + "\n" + (self.summary_text + "\n" if self.summary_text else "")
        (folder / "typed.txt").write_text(body, encoding="utf-8")

    def closeEvent(self, e) -> None:
        print(f"\ntyped: {self.typed!r}")
        super().closeEvent(e)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dwell", type=float, default=None,
                    help="seconds of gaze to choose a box (default 1 typing freely, 2 with --phrase)")
    ap.add_argument("--pause", type=float, default=1.0, help="seconds after a choice before decoding again")
    ap.add_argument("--phrase", default="", help="copy-spelling: the phrase to type (A-Z and spaces)")
    ap.add_argument("--no-hints", action="store_true", help="with --phrase: no red outline on the next box")
    add_common_args(ap)
    a = ap.parse_args()
    phrase = " ".join(a.phrase.upper().split())
    bad = sorted(set(phrase) - set("ABCDEFGHIJKLMNOPQRSTUVWXYZ "))
    if bad:
        ap.error(f"--phrase can only use A-Z and spaces (not {''.join(bad)!r})")
    if len(a.freqs.split(",")) < 3:
        ap.error("the speller needs at least 3 frequencies")
    hints = bool(phrase) and not a.no_hints
    dwell = a.dwell if a.dwell is not None else (2.0 if phrase else 1.0)
    # Simulator: the mouse is the gaze, unless hints are on (then the gaze follows the hint).
    run_app(a, "copy" if phrase else "free",
            lambda *args: SpellerWindow(*args, dwell, a.pause, phrase, hints),
            dict(speller=dict(dwell_s=dwell, pause_s=a.pause, phrase=phrase, hints=hints)),
            gaze_from_mouse=not hints, prefix="speller",
            banner="look at a box until its green bar fills; Esc ends")


if __name__ == "__main__":
    main()
