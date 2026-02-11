"""
Data loading, filtering, and preprocessing for the CIFAR-10 cat/dog task.

Provides utilities for:
  - Loading CIFAR-10 and filtering cat (3) / dog (5) classes
  - Converting RGB to grayscale (for Scattering)
  - Creating fixed-size subsets for reproducible experiments
  - Adding Gaussian noise for robustness evaluation
"""

from __future__ import annotations

import numpy as np
from tensorflow.keras.datasets import cifar10

from src.config import (
    CAT_LABEL, DOG_LABEL,
    SUBSET_TRAIN, SUBSET_TEST,
    SEED,
)


# ── Conversions ─────────────────────────────────────────────────────

def to_grayscale(images: np.ndarray) -> np.ndarray:
    """Convert RGB images to grayscale using NTSC luminance weights.

    Parameters
    ----------
    images : ndarray of shape (N, H, W, 3)

    Returns
    -------
    ndarray of shape (N, H, W), dtype float32, values in [0, 1]
    """
    gray = np.dot(images[..., :3], [0.299, 0.587, 0.114])
    return (gray / 255.0).astype(np.float32)


def normalize_rgb(images: np.ndarray) -> np.ndarray:
    """Normalize RGB images to [0, 1] range.

    Parameters
    ----------
    images : ndarray of shape (N, H, W, 3), uint8

    Returns
    -------
    ndarray of shape (N, H, W, 3), dtype float32
    """
    return (images / 255.0).astype(np.float32)


# ── Dataset loading ─────────────────────────────────────────────────

def load_catdog_data(
    subset_train: int = SUBSET_TRAIN,
    subset_test: int = SUBSET_TEST,
) -> dict:
    """Load CIFAR-10 cat/dog subset with both grayscale and RGB versions.

    Returns
    -------
    dict with keys:
        Xtr_gray, Xte_gray : grayscale images (N, 32, 32)
        Xtr_rgb, Xte_rgb   : RGB images (N, 32, 32, 3)
        ytr, yte            : binary labels (0=cat, 1=dog)
    """
    (X_train, y_train), (X_test, y_test) = cifar10.load_data()
    y_train, y_test = y_train.ravel(), y_test.ravel()

    # Filter cat (3) and dog (5) classes
    mask_tr = np.isin(y_train, [CAT_LABEL, DOG_LABEL])
    mask_te = np.isin(y_test, [CAT_LABEL, DOG_LABEL])

    Xtr, ytr = X_train[mask_tr], y_train[mask_tr]
    Xte, yte = X_test[mask_te], y_test[mask_te]

    # Binary encoding: 0 = cat, 1 = dog
    ytr = (ytr == DOG_LABEL).astype(int)
    yte = (yte == DOG_LABEL).astype(int)

    # Create subsets
    Xtr = Xtr[:subset_train]
    ytr = ytr[:subset_train]
    Xte = Xte[:subset_test]
    yte = yte[:subset_test]

    return {
        "Xtr_gray": to_grayscale(Xtr),
        "Xte_gray": to_grayscale(Xte),
        "Xtr_rgb": normalize_rgb(Xtr),
        "Xte_rgb": normalize_rgb(Xte),
        "ytr": ytr,
        "yte": yte,
    }


# ── Noise injection ────────────────────────────────────────────────

def add_gaussian_noise(
    images: np.ndarray,
    sigma: float = 0.1,
    seed: int | None = SEED,
) -> np.ndarray:
    """Add Gaussian noise to images and clip to [0, 1].

    Parameters
    ----------
    images : ndarray, values in [0, 1]
    sigma  : noise standard deviation
    seed   : random seed for reproducibility

    Returns
    -------
    ndarray, same shape, clipped to [0, 1]
    """
    rng = np.random.default_rng(seed)
    noisy = images + sigma * rng.standard_normal(images.shape).astype(np.float32)
    return np.clip(noisy, 0.0, 1.0)
