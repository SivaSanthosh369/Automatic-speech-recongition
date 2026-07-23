"""Placeholder MFCC feature extractor."""

import numpy as np


def extract_mfcc(signal: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
    """Return a simple placeholder feature matrix."""
    return np.asarray(signal[:256], dtype=np.float32).reshape(1, -1)
