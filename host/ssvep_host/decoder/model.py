"""The model: a multinomial logit over a trial's candidates.

Each candidate gets a score w . z, where z is its features standardized with the
training set's mean and spread. P(candidate is the target) = softmax of the scores over
that trial's candidates. Training maximizes the log probability of the true targets,
with an L2 penalty on w (so no feature gets a huge weight from a handful of trials).
Decoding picks the highest score. Linear, a few weights, trains in well under a second.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

from .features import FEATURES, candidate_features


@dataclass
class FeatureDecoder:
    l2: float = 1.0
    window_s: float = 2.0
    mean: np.ndarray = field(default_factory=lambda: np.zeros(len(FEATURES)))
    std: np.ndarray = field(default_factory=lambda: np.ones(len(FEATURES)))
    w: np.ndarray = field(default_factory=lambda: np.zeros(len(FEATURES)))

    # -- training -------------------------------------------------------------------
    def fit(self, feats: list[np.ndarray], y: np.ndarray) -> "FeatureDecoder":
        """feats: per trial, (candidates, features). y: index of the true candidate."""
        allf = np.concatenate(feats)
        self.mean, self.std = allf.mean(0), allf.std(0) + 1e-9
        Z = [(f - self.mean) / self.std for f in feats]

        def loss(w: np.ndarray) -> tuple[float, np.ndarray]:
            total, grad = 0.5 * self.l2 * w @ w, self.l2 * w
            for z, k in zip(Z, y):
                s = z @ w
                p = np.exp(s - logsumexp(s))
                total -= s[k] - logsumexp(s)
                grad = grad - (z[k] - p @ z)
            return total, grad

        self.w = minimize(loss, np.zeros(len(FEATURES)), jac=True, method="L-BFGS-B").x
        return self

    # -- decoding -------------------------------------------------------------------
    def scores(self, feats: np.ndarray) -> np.ndarray:
        return ((feats - self.mean) / self.std) @ self.w

    def predict_features(self, feats: list[np.ndarray]) -> np.ndarray:
        return np.array([int(np.argmax(self.scores(f))) for f in feats])

    def predict(self, x: np.ndarray, freqs: list[float], fs: float) -> int:
        """One window x (channels, n), mains notched."""
        return int(np.argmax(self.scores(candidate_features(x, freqs, fs))))

    # -- saving ---------------------------------------------------------------------
    def save(self, path: Path, **info) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(dict(
            features=FEATURES, l2=self.l2, window_s=self.window_s, mean=self.mean.tolist(),
            std=self.std.tolist(), w=self.w.tolist(), **info), indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "FeatureDecoder":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        if d["features"] != FEATURES:
            raise ValueError(f"{path} was trained on different features")
        return cls(d["l2"], d["window_s"], np.array(d["mean"]), np.array(d["std"]), np.array(d["w"]))
