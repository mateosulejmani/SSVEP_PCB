"""Trained, frequency-agnostic SSVEP feature decoder.

Every candidate frequency in a trial is described by the same features (CCA
correlations per harmonic, SNR per harmonic, and how far it leads the other
candidates). A linear model learns how much each feature counts, and the decoder picks
the candidate with the highest score. Nothing in it is tied to a particular frequency,
so a model trained on one frequency set can decode another.

    python -m ssvep_host.decoder sessions/train-*          # train/test split + leave-one-run-out
    python -m ssvep_host.decoder sessions/train-* --save models/feature_decoder.json
"""

from .features import FEATURES, candidate_features
from .model import FeatureDecoder

__all__ = ["FEATURES", "candidate_features", "FeatureDecoder"]
