"""Train the feature decoder on some runs and test it on the others.

    python -m ssvep_host.decoder sessions/train-*
    python -m ssvep_host.decoder sessions/train-* --test train-20261120-011201,train-20261120-011654
    python -m ssvep_host.decoder sessions/train-* --save models/feature_decoder.json --window 2

Two evaluations, each at 1 s, 2 s and the full trial:
  split   train on the runs not named in --test (default: all but the last two), test on
          those named. Runs are whole sessions, so no trial from a test run is ever seen in
          training.
  LORO    leave-one-run-out: train on all runs but one, test on that one, for every run.
Plain CCA and FBCCA, which need no training, are scored on the same test trials.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from ..analysis import load_trials
from ..analysis.cca import classify, remove_mains
from ..analysis.epochs import epochs
from .features import FEATURES, candidate_features
from .model import FeatureDecoder

DELAY_S = 0.14


def load_runs(folders: list[Path]) -> list[dict]:
    runs = []
    for folder in folders:
        try:
            s = load_trials(folder)
        except Exception as e:
            print(f"  skipped {folder.name}: {e}")
            continue
        if not s["trials"]:
            print(f"  skipped {folder.name}: no trials")
            continue
        X, y = epochs(s["rec"], s["trials"], s["stim"]["stim_s"] - DELAY_S, DELAY_S)
        runs.append(dict(name=folder.name, X=X, y=y, freqs=s["freqs"], fs=s["rec"].fs))
    return runs


def windowed(run: dict, L: float) -> np.ndarray:
    n = min(run["X"].shape[2], int(round(L * run["fs"])))
    return remove_mains(run["X"][:, :, :n], run["fs"])


def features(runs: list[dict], L: float) -> None:
    for r in runs:
        Xw = windowed(r, L)
        r[("F", L)] = [candidate_features(x, r["freqs"], r["fs"]) for x in Xw]


def evaluate(train: list[dict], test: list[dict], L: float, l2: float) -> dict:
    model = FeatureDecoder(l2=l2, window_s=L).fit(
        [f for r in train for f in r[("F", L)]], np.concatenate([r["y"] for r in train]))
    out = dict(model=model, n=0, feature=0, cca=0, fbcca=0)
    for r in test:
        Xw = windowed(r, L)
        out["n"] += len(r["y"])
        out["feature"] += int(np.sum(model.predict_features(r[("F", L)]) == r["y"]))
        out["cca"] += int(np.sum(classify(Xw, r["freqs"], r["fs"], "cca", mains=None) == r["y"]))
        out["fbcca"] += int(np.sum(classify(Xw, r["freqs"], r["fs"], "fbcca", mains=None) == r["y"]))
    return out


def fmt(res: dict) -> str:
    n = res["n"]
    return "  ".join(f"{m} {100 * res[m] / n:5.1f}% ({res[m]}/{n})" for m in ("feature", "cca", "fbcca"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folders", nargs="+", type=Path)
    ap.add_argument("--test", help="comma-separated run names to hold out (default: the last two)")
    ap.add_argument("--l2", type=float, default=1.0, help="weight penalty (default 1)")
    ap.add_argument("--windows", default="1,2,full", help="window lengths, s (default 1,2,full)")
    ap.add_argument("--save", type=Path, help="also train on every run and save the model here")
    ap.add_argument("--window", type=float, default=2.0, help="window for --save (default 2 s)")
    a = ap.parse_args()

    folders = sorted({f for pat in a.folders for f in ([pat] if pat.exists() else Path().glob(str(pat)))})
    runs = load_runs(folders)
    if len(runs) < 2:
        raise SystemExit("need at least two runs with trials")
    full = min(r["X"].shape[2] / r["fs"] for r in runs)
    windows = [full if w == "full" else float(w) for w in a.windows.split(",")]
    for L in windows:
        features(runs, L)

    test_names = a.test.split(",") if a.test else [r["name"] for r in runs[-2:]]
    train = [r for r in runs if r["name"] not in test_names]
    test = [r for r in runs if r["name"] in test_names]

    def describe(rs: list[dict]) -> str:
        return ", ".join(f"{r['name']} ({len(r['y'])}, {'/'.join(f'{f:g}' for f in r['freqs'])} Hz)" for r in rs)

    seen = {tuple(r["freqs"]) for r in train}
    print(f"features ({len(FEATURES)} per candidate): {', '.join(FEATURES)}\n")
    print(f"train: {describe(train)}")
    print(f"test:  {describe(test)}")
    for r in test:
        if tuple(r["freqs"]) not in seen:
            print(f"       {r['name']}: frequencies never seen in training")

    print("\nSPLIT: accuracy on the held-out runs")
    models = {}
    for L in windows:
        res = evaluate(train, test, L, a.l2)
        models[L] = res["model"]
        print(f"  {L:4.2f} s  {fmt(res)}")
        for r in test:
            one = evaluate(train, [r], L, a.l2)
            print(f"           {r['name']}: {fmt(one)}")

    print("\nLEAVE-ONE-RUN-OUT: train on the other runs, test on each, pooled")
    for L in windows:
        tot = dict(n=0, feature=0, cca=0, fbcca=0)
        for r in runs:
            res = evaluate([q for q in runs if q is not r], [r], L, a.l2)
            for k in tot:
                tot[k] += res[k]
        print(f"  {L:4.2f} s  {fmt(tot)}")

    print("\nlearned weights (split model; features standardized, so sizes are comparable)")
    print("  " + " ".join(f"{name:>9}" for name in FEATURES))
    for L in windows:
        print(f"  {L:4.2f} s " + " ".join(f"{v:>9.2f}" for v in models[L].w)[1:])

    if a.save:
        features(runs, a.window)
        model = FeatureDecoder(l2=a.l2, window_s=a.window).fit(
            [f for r in runs for f in r[("F", a.window)]], np.concatenate([r["y"] for r in runs]))
        model.save(a.save, trained_on=[r["name"] for r in runs])
        print(f"\nsaved a {a.window:g} s model trained on all {len(runs)} runs to {a.save}")


if __name__ == "__main__":
    main()
