"""Session recording: raw ADC codes with their sample index, plus the stimulus log.

Layout of a session folder:
    data.npz     index (int64), raw (int32, n x ch), channels, gain_codes, fs, scale,
                 packet_index / packet_time (host perf_counter when each packet arrived)
    events.json  stimulus log from the stimulus window, settings, notes
Sample index is the authority for timing; host times are only a fallback.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, is_dataclass
from pathlib import Path

import numpy as np

from . import protocol as P


class Recorder:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.folder: Path | None = None
        self._chunks: list[np.ndarray] = []
        self._index: list[np.ndarray] = []
        self._pkt_index: list[int] = []
        self._pkt_time: list[float] = []
        self.events: list[dict] = []
        self.meta: dict = {}
        self.channels: list[int] | None = None

    @property
    def active(self) -> bool:
        return self.folder is not None

    @property
    def n_samples(self) -> int:
        return sum(len(c) for c in self._chunks)

    def start(self, meta: dict) -> Path:
        stamp = time.strftime("%Y%m%d-%H%M%S")
        self.folder = self.root / stamp
        self.folder.mkdir(parents=True, exist_ok=True)
        self._chunks, self._index, self._pkt_index, self._pkt_time = [], [], [], []
        self.events = []
        self.channels = None
        self.meta = dict(meta, started=stamp)
        return self.folder

    def add_packet(self, t_host: float, pkt: P.DataPacket) -> None:
        if not self.active:
            return
        if self.channels is None:
            self.channels = pkt.channels
        elif pkt.channels != self.channels:
            return  # channel set changed mid-session; settings are locked while recording
        self._chunks.append(pkt.samples)
        self._index.append(pkt.first_index + np.arange(len(pkt.samples), dtype=np.int64))
        self._pkt_index.append(pkt.first_index)
        self._pkt_time.append(t_host)

    def add_event(self, event: dict) -> None:
        if self.active:
            self.events.append(event)

    def stop(self, status: P.Status | None) -> Path | None:
        if not self.active:
            return None
        folder = self.folder
        channels = self.channels or []
        raw = np.concatenate(self._chunks) if self._chunks else np.zeros((0, len(channels)), np.int32)
        index = np.concatenate(self._index) if self._index else np.zeros(0, np.int64)
        gains = status.gain if status else [0] * 8
        fs = status.fs if status else float("nan")
        np.savez_compressed(
            folder / "data.npz",
            index=index, raw=raw, channels=np.array(channels), gain_codes=np.array(gains),
            fs=fs, scale=P.scale_to_units(channels, gains),
            packet_index=np.array(self._pkt_index, np.int64),
            packet_time=np.array(self._pkt_time),
        )
        meta = dict(self.meta, status=asdict(status) if is_dataclass(status) else None,
                    ina_gain=P.INA_GAIN, pd_channel=P.PD_CHANNEL, eeg_channels=list(P.EEG_CHANNELS))
        (folder / "events.json").write_text(json.dumps({"meta": meta, "events": self.events}, indent=1))
        self.folder = None
        return folder


class StreamRecorder:
    """Long recordings (bench scope): samples go to disk as they arrive, so a crash or a
    pulled cable loses at most the last second. finish() packs them into data.npz and
    events.json in the same layout as Recorder; finish_folder() does the same for a
    recording that was cut short."""

    RAW, PACKETS, META, EVENTS = "raw.i32", "packets.bin", "meta.json", "events.jsonl"
    PKT = np.dtype([("first", "<i8"), ("n", "<i4"), ("t", "<f8")])

    def __init__(self, root: Path, meta: dict, prefix: str = "scope") -> None:
        stamp = time.strftime("%Y%m%d-%H%M%S")
        self.folder = Path(root) / f"{prefix}-{stamp}"
        self.folder.mkdir(parents=True, exist_ok=True)
        self.meta = dict(meta, started=stamp)
        self.channels: list[int] | None = None
        self.n_samples = 0
        self.fs = float("nan")
        self._raw = open(self.folder / self.RAW, "ab")
        self._pkts = open(self.folder / self.PACKETS, "ab")
        self._events = open(self.folder / self.EVENTS, "a", encoding="utf-8")

    @property
    def megabytes(self) -> float:
        return self.n_samples * len(self.channels or []) * 4 / 1e6

    def add_packet(self, t_host: float, pkt: P.DataPacket, status: P.Status) -> None:
        if self.channels is None:
            self.channels = pkt.channels
            self.fs = status.fs
            self.meta.update(channels=self.channels, gain_codes=list(status.gain), fs=status.fs,
                             status_at_start=asdict(status))
            (self.folder / self.META).write_text(json.dumps(self.meta, indent=1))
        elif pkt.channels != self.channels:
            return
        self._raw.write(np.ascontiguousarray(pkt.samples, dtype="<i4").tobytes())
        self._pkts.write(np.array([(pkt.first_index, len(pkt.samples), t_host)], self.PKT).tobytes())
        self.n_samples += len(pkt.samples)

    def add_event(self, event: dict) -> None:
        """Stimulus events (e.g. the flicker window's), one JSON line each, kept in order."""
        self._events.write(json.dumps(event) + "\n")

    def flush(self) -> None:
        self._raw.flush()
        self._pkts.flush()
        self._events.flush()

    def finish(self, status: P.Status | None) -> Path | None:
        self._raw.close()
        self._pkts.close()
        self._events.close()
        return finish_folder(self.folder, status)


def finish_folder(folder: Path, status: P.Status | None = None) -> Path | None:
    """Pack a StreamRecorder folder into data.npz + events.json. None if it holds no data."""
    folder = Path(folder)
    R = StreamRecorder
    if not (folder / R.META).exists():
        for name in (R.RAW, R.PACKETS, R.EVENTS):
            (folder / name).unlink(missing_ok=True)
        if not any(folder.iterdir()):
            folder.rmdir()
        return None
    meta = json.loads((folder / R.META).read_text())
    channels = meta["channels"]
    raw = np.fromfile(folder / R.RAW, dtype="<i4")
    n = len(raw) // len(channels)
    raw = raw[:n * len(channels)].reshape(n, len(channels))
    pk = np.fromfile(folder / R.PACKETS, dtype=R.PKT)
    counts = pk["n"].astype(np.int64)
    starts = np.repeat(pk["first"] - (np.cumsum(counts) - counts), counts)
    index = (starts + np.arange(len(starts)))[:n]
    raw = raw[:len(index)]
    gains = status.gain if status else meta["gain_codes"]
    fs = status.fs if status else meta["fs"]
    np.savez_compressed(
        folder / "data.npz",
        index=index, raw=raw, channels=np.array(channels), gain_codes=np.array(gains),
        fs=fs, scale=P.scale_to_units(channels, gains),
        packet_index=pk["first"].copy(), packet_time=pk["t"].copy(),
    )
    meta.update(status=asdict(status) if is_dataclass(status) else None, ina_gain=P.INA_GAIN,
                pd_channel=P.PD_CHANNEL, eeg_channels=list(P.EEG_CHANNELS),
                samples=int(len(index)), seconds=float(len(index) / fs))
    events = []
    if (folder / R.EVENTS).exists():
        for line in (folder / R.EVENTS).read_text(encoding="utf-8").splitlines():
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:  # torn last line after a crash
                pass
    (folder / "events.json").write_text(json.dumps({"meta": meta, "events": events}, indent=1))
    for name in (R.RAW, R.PACKETS, R.META, R.EVENTS):
        (folder / name).unlink(missing_ok=True)
    return folder


def load(folder: Path) -> tuple[dict, dict]:
    """Return (arrays, events_json). arrays['data'] is scaled: uV for EEG, V for the photodiode."""
    folder = Path(folder)
    z = np.load(folder / "data.npz")
    arrays = {k: z[k] for k in z.files}
    arrays["data"] = arrays["raw"] * arrays["scale"]
    return arrays, json.loads((folder / "events.json").read_text())
