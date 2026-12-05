"""Presentation figures for the two feature approaches, from one training trial.

    python notebooks/feature_figures.py                 # 8.5 Hz, run train-20261120-010650
    python notebooks/feature_figures.py --freq 12

Writes to host/figures/ (dark and light versions of each):
  features_<f>Hz_<theme>.png   both approaches side by side (16:9)
  spectral_<f>Hz_<theme>.png   A: Oz amplitude spectrum + spectral SNR score per candidate
  cca_<f>Hz_<theme>.png        B: the four channels, the CCA mix vs its reference, rho per candidate

The trial shown is the one with the median CCA margin among that frequency's trials (not
the best one), and both scores are computed from the same 3.9 s window the offline
classifier uses (from 0.14 s after onset, mains notched).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

HOST = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HOST))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy.signal import butter, sosfiltfilt  # noqa: E402

from ssvep_host.analysis import load_trials  # noqa: E402
from ssvep_host.analysis.cca import references, remove_mains  # noqa: E402
from ssvep_host.analysis.epochs import epochs  # noqa: E402
from ssvep_host.decoder.features import _log_snr  # noqa: E402

THEMES = {
    "dark": dict(bg="#262626", text="#f0efec", text2="#c3c2b7", muted="#8f8e88", grid="#3d3d3b",
                 accent="#3987e5", ref="#d95926", other="#6f6e69", band="#3987e5"),
    "light": dict(bg="#ffffff", text="#0b0b0b", text2="#52514e", muted="#7a7974", grid="#e4e3df",
                  accent="#2a78d6", ref="#eb6834", other="#b5b4ae", band="#2a78d6"),
}
DELAY_S = 0.14
MONTAGE = ["Oz", "O1", "O2", "POz"]   # ch0..ch3; reference on the left mastoid


def cca_detail(Xc: np.ndarray, Yc: np.ndarray):
    """Largest canonical correlation, the two matched signals and the channel weights."""
    Xc, Yc = Xc - Xc.mean(0), Yc - Yc.mean(0)
    qx, rx = np.linalg.qr(Xc)
    qy, ry = np.linalg.qr(Yc)
    u, sv, vt = np.linalg.svd(qx.T @ qy)
    w = np.linalg.solve(rx, u[:, 0])
    v = np.linalg.solve(ry, vt[0])
    a, b = Xc @ w, Yc @ v
    sign = np.sign(a @ b) or 1.0
    return sv[0], a / a.std(), sign * b / b.std(), w


def snr_score(x: np.ndarray, f: float, fs: float) -> float:
    """The spectral feature: log10 SNR at f plus at 2f, mean over channels."""
    n = x.shape[1]
    t = np.arange(n) / fs
    xc = (x - x.mean(1, keepdims=True)) * np.hanning(n)
    return _log_snr(xc, t, f) + _log_snr(xc, t, 2 * f)


def amp_spectrum(x: np.ndarray, fs: float, pad: int = 8):
    n = len(x)
    win = np.hanning(n)
    X = np.fft.rfft((x - x.mean()) * win, n=pad * n)
    return np.fft.rfftfreq(pad * n, 1 / fs), 2 * np.abs(X) / win.sum()


def prepare(run: str, freq: float):
    s = load_trials(HOST / "sessions" / run)
    rec, freqs, fs = s["rec"], s["freqs"], s["rec"].fs
    if freq not in freqs:
        raise SystemExit(f"{run} has {freqs} Hz, not {freq:g}")
    X, y = epochs(rec, s["trials"], s["stim"]["stim_s"] - DELAY_S, DELAY_S)
    X = remove_mains(X, fs)
    k = freqs.index(freq)
    n = X.shape[2]
    rows = []
    for i in np.flatnonzero(y == k):
        rhos = np.array([cca_detail(X[i].T, references(f, fs, n, 3))[0] for f in freqs])
        others = np.delete(rhos, k)
        rows.append((rhos[k] - others.max(), i))
    rows.sort()
    trial = rows[len(rows) // 2][1]                 # median margin: a typical trial
    x = X[trial]
    det = [cca_detail(x.T, references(f, fs, n, 3)) for f in freqs]
    return dict(run=run, fs=fs, freqs=freqs, k=k, x=x, others=X[y != k], trial=int(trial),
                n_trials=int(np.sum(y == k)), rho=np.array([d[0] for d in det]), det=det[k],
                snr=np.array([snr_score(x, f, fs) for f in freqs]))


def style(ax, th, grid_y=True):
    ax.set_facecolor(th["bg"])
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(th["grid"])
    ax.tick_params(colors=th["text2"], labelsize=9, length=0, pad=4)
    if grid_y:
        ax.grid(axis="y", color=th["grid"], lw=0.8)
        ax.set_axisbelow(True)
    ax.xaxis.label.set_color(th["text2"])
    ax.yaxis.label.set_color(th["text2"])


def score_bars(ax, th, d, values, title, fmt):
    freqs, k = d["freqs"], d["k"]
    colors = [th["accent"] if i == k else th["other"] for i in range(len(freqs))]
    ax.bar(range(len(freqs)), values, width=0.62, color=colors, zorder=2)
    lo, hi = min(values.min(), 0.0), max(values.max(), 0.0)
    span = hi - lo
    for i, v in enumerate(values):
        ax.text(i, v + (0.03 if v >= 0 else -0.03) * span, fmt(v), ha="center",
                va="bottom" if v >= 0 else "top", fontsize=9,
                color=th["text"] if i == k else th["text2"])
    ax.axhline(0, color=th["muted"], lw=1)
    ax.set_xticks(range(len(freqs)), [f"{f:g} Hz" for f in freqs])
    ax.set_ylim(lo - (0.2 * span if lo < 0 else 0), hi + 0.2 * span)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    style(ax, th, grid_y=False)
    ax.spines["bottom"].set_visible(False)
    ax.set_title(title, fontsize=10.5, loc="left", color=th["text"])


def draw_spectral(fig, gs, th, d):
    fs, f, freqs = d["fs"], d["freqs"][d["k"]], d["freqs"]
    ax = fig.add_subplot(gs[0])
    fr, amp = amp_spectrum(d["x"][0], fs)
    other = np.mean([amp_spectrum(e[0], fs)[1] for e in d["others"]], axis=0)
    keep = (fr >= 3) & (fr <= 32)
    for c in (f, 2 * f):
        for sgn in (-1, 1):
            lo, hi = sorted((c + sgn * 0.5, c + sgn * 1.5))
            ax.axvspan(lo, hi, color=th["band"], alpha=0.13, lw=0)
    for g in freqs:
        if g != f:
            ax.axvline(g, color=th["muted"], lw=0.8, ls=(0, (2, 3)))
    ax.plot(fr[keep], other[keep], color=th["other"], lw=1.4, label="Oz, mean of trials at the other targets")
    ax.plot(fr[keep], amp[keep], color=th["accent"], lw=2, label=f"Oz, this trial (looking at {f:g} Hz)")
    top = amp[keep].max()
    ax.set_ylim(0, top * 1.28)
    for c, name in ((f, "f"), (2 * f, "2f")):
        i = np.argmin(np.abs(fr - c))
        snr = 10 ** _log_snr(((d["x"][:1] - d["x"][:1].mean()) * np.hanning(d["x"].shape[1])),
                             np.arange(d["x"].shape[1]) / fs, c)
        left = name == "2f"           # 2f label to the left of its peak, clear of the legend
        ax.annotate(f"{name} = {c:g} Hz\npeak / sides = {snr:.1f}×", (c, amp[i]),
                    xytext=(c - 1.2, amp[i]) if left else (c + 1.0, amp[i] + top * 0.06),
                    fontsize=9.5, color=th["text"], va="center" if left else "bottom",
                    ha="right" if left else "left",
                    bbox=dict(boxstyle="round,pad=0.25", fc=th["bg"], ec="none", alpha=0.9))
    for g in freqs:
        if g != f:
            ax.text(g, top * 1.26, f"{g:g}", ha="center", va="top", fontsize=8.5, color=th["muted"])
    ax.set_xlim(3, 32)
    ax.set_xlabel("frequency (Hz)")
    ax.set_ylabel("amplitude (µV)")
    style(ax, th)
    ax.set_title("A  Spectral SNR: how far f and 2f stand out from the bins beside them",
                 fontsize=11.5, loc="left", fontweight="bold", color=th["text"])
    leg = ax.legend(loc="upper right", bbox_to_anchor=(1, 0.93), frameon=False, fontsize=8.5,
                    labelcolor=th["text2"])
    del leg
    ax.text(0.0, -0.22, "shaded: the side bins (0.5–1.5 Hz away) used as the noise level;  "
            "dotted: the other targets' frequencies", transform=ax.transAxes, fontsize=8.5, color=th["muted"])
    bars = fig.add_subplot(gs[1])
    score_bars(bars, th, d, d["snr"], "score per target: log₁₀ SNR at f + 2f, mean of 4 channels",
               lambda v: f"{v:.2f}")


def draw_cca(fig, gs, th, d):
    fs, f = d["fs"], d["freqs"][d["k"]]
    rho, a, b, w = d["det"]
    t0, t1 = 1.0, 2.0                                  # one second of the window
    i0, i1 = int(t0 * fs), int(t1 * fs)
    t = np.arange(i0, i1) / fs + DELAY_S
    ax = fig.add_subplot(gs[0])
    sos = butter(4, (3, 40), btype="band", fs=fs, output="sos")
    xs = sosfiltfilt(sos, d["x"], axis=1)[:, i0:i1]
    wn = w * d["x"].std(1)                             # weight × channel size = its share of the mix
    wn = wn / np.abs(wn).max()
    gap = 4.2 * np.median(xs.std(1))
    for c, name in enumerate(MONTAGE):
        off = -c * gap
        ax.plot(t, xs[c] + off, color=th["text2"], lw=1.1)
        ax.text(t[0] - 0.012, off, name, ha="right", va="center", fontsize=9.5, color=th["text"])
        ax.text(t[-1] + 0.012, off, f"× {wn[c]:+.2f}", ha="left", va="center", fontsize=9.5,
                color=th["accent"])
    ax.text(t[-1] + 0.012, gap * 0.75, "CCA weight", ha="left", va="center", fontsize=8.5, color=th["muted"])
    ax.set_ylim(-3 * gap - gap * 0.9, gap * 1.05)
    ax.set_xlim(t[0] - 0.09, t[-1] + 0.13)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    style(ax, th, grid_y=False)
    ax.set_title("B  CCA: mix the 4 channels so they best match sine/cosine at f, 2f, 3f",
                 fontsize=11.5, loc="left", fontweight="bold", color=th["text"])
    ax.text(0.0, -0.06, "EEG, 3–40 Hz for display, 1 s of the trial", transform=ax.transAxes,
            fontsize=8.5, color=th["muted"], va="top")

    ax2 = fig.add_subplot(gs[1])
    ax2.plot(t, b[i0:i1], color=th["ref"], lw=1.6, ls=(0, (4, 2)),
             label=f"best-matching reference ({f:g}, {2 * f:g}, {3 * f:g} Hz)")
    ax2.plot(t, a[i0:i1], color=th["accent"], lw=1.8, label="weighted mix of the 4 channels")
    ax2.set_ylim(-3.6, 4.4)
    ax2.set_yticks([])
    ax2.spines["left"].set_visible(False)
    ax2.set_xlabel("time from flicker onset (s)")
    style(ax2, th, grid_y=False)
    ax2.legend(loc="upper left", ncol=2, frameon=False, fontsize=8.5, labelcolor=th["text2"],
               borderaxespad=0.1)
    ax2.set_title(f"correlation ρ = {rho:.2f}", loc="right", fontsize=10.5, fontweight="bold",
                  color=th["text"], pad=2)
    bars = fig.add_subplot(gs[2])
    score_bars(bars, th, d, d["rho"], "score per target: canonical correlation ρ", lambda v: f"{v:.2f}")


def footer(fig, d, th):
    f = d["freqs"][d["k"]]
    fig.text(0.01, 0.008, f"One {d['x'].shape[1] / d['fs']:.1f} s trial looking at {f:g} Hz "
             f"(a typical one: median margin of {d['n_trials']}), run {d['run']}; "
             f"targets {', '.join(f'{g:g}' for g in d['freqs'])} Hz; both scores from the same window.",
             fontsize=8, color=th["muted"])


def render(d, theme: str, out: Path) -> list[Path]:
    th = THEMES[theme]
    plt.rcParams.update({"font.family": "DejaVu Sans", "savefig.facecolor": th["bg"]})
    f = d["freqs"][d["k"]]
    tag = f"{f:g}".replace(".", "p")
    paths = []

    fig = plt.figure(figsize=(16, 9), facecolor=th["bg"])
    outer = fig.add_gridspec(1, 2, left=0.055, right=0.965, top=0.93, bottom=0.07, wspace=0.16)
    draw_spectral(fig, outer[0].subgridspec(2, 1, height_ratios=[2.3, 1], hspace=0.45), th, d)
    draw_cca(fig, outer[1].subgridspec(3, 1, height_ratios=[1.55, 1, 0.95], hspace=0.38), th, d)
    footer(fig, d, th)
    paths.append(out / f"features_{tag}Hz_{theme}.png")
    fig.savefig(paths[-1], dpi=200)
    plt.close(fig)

    fig = plt.figure(figsize=(9, 7.5), facecolor=th["bg"])
    draw_spectral(fig, fig.add_gridspec(2, 1, height_ratios=[2.3, 1], hspace=0.45, left=0.09,
                                        right=0.97, top=0.93, bottom=0.07), th, d)
    paths.append(out / f"spectral_{tag}Hz_{theme}.png")
    fig.savefig(paths[-1], dpi=200)
    plt.close(fig)

    fig = plt.figure(figsize=(9, 8), facecolor=th["bg"])
    draw_cca(fig, fig.add_gridspec(3, 1, height_ratios=[1.55, 1, 0.95], hspace=0.38, left=0.09,
                                   right=0.9, top=0.94, bottom=0.06), th, d)
    paths.append(out / f"cca_{tag}Hz_{theme}.png")
    fig.savefig(paths[-1], dpi=200)
    plt.close(fig)
    return paths


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="train-20261120-010650", help="training run (folder in sessions/)")
    ap.add_argument("--freq", type=float, default=8.5)
    ap.add_argument("--out", type=Path, default=HOST / "figures")
    a = ap.parse_args()
    a.out.mkdir(exist_ok=True)
    d = prepare(a.run, a.freq)
    print(f"trial {d['trial']}: rho {np.round(d['rho'], 3)}  snr score {np.round(d['snr'], 2)}")
    for theme in THEMES:
        for p in render(d, theme, a.out):
            print(p)


if __name__ == "__main__":
    main()
