"""
Scattering Transform feature extraction and SVM classification pipeline.

Key design choices:
  - Uses Kymatio's NumPy backend for Scattering2D
  - LinearSVC with max_iter=5000 to guarantee convergence
  - StandardScaler(with_mean=False) for high-dimensional sparse-like features
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, f1_score, classification_report

from kymatio.numpy import Scattering2D

from src.config import (
    SCAT_J, SCAT_L, SCAT_MAX_ORDER,
    IMAGE_SHAPE, SVM_C, SVM_MAX_ITER,
    SCAT_J_RANGE, SCAT_L_RANGE,
)


def scattering_apply(scat: Scattering2D, x: np.ndarray) -> np.ndarray:
    """Apply scattering transform, handling API variations."""
    return scat.forward(x) if hasattr(scat, "forward") else scat(x)


def compute_scattering_features(
    images: np.ndarray,
    scat: Scattering2D,
) -> np.ndarray:
    """Extract flattened scattering coefficients for a batch of grayscale images.

    Parameters
    ----------
    images : ndarray of shape (N, H, W)
    scat   : Scattering2D object

    Returns
    -------
    ndarray of shape (N, d) where d is the flattened scattering dimension
    """
    features = []
    for img in images:
        S = scattering_apply(scat, img.astype(np.float32))
        features.append(S.ravel())
    return np.stack(features, axis=0)


def build_svm_pipeline(C: float = SVM_C, max_iter: int = SVM_MAX_ITER):
    """Create a StandardScaler + LinearSVC pipeline.

    Uses max_iter=5000 (up from default 1000) to ensure convergence
    on high-dimensional scattering features.
    """
    return make_pipeline(
        StandardScaler(with_mean=False),
        LinearSVC(C=C, max_iter=max_iter, random_state=42),
    )


def run_scattering_experiment(
    Xtr_gray: np.ndarray,
    Xte_gray: np.ndarray,
    ytr: np.ndarray,
    yte: np.ndarray,
    J: int = SCAT_J,
    L: int = SCAT_L,
    max_order: int = SCAT_MAX_ORDER,
) -> dict:
    """Full Scattering2D + SVM experiment for a given (J, L) configuration.

    Returns
    -------
    dict with keys: J, L, max_order, accuracy, f1_macro, f1_binary, n_features
    """
    scat = Scattering2D(J=J, shape=IMAGE_SHAPE, L=L, max_order=max_order)

    Ztr = compute_scattering_features(Xtr_gray, scat)
    Zte = compute_scattering_features(Xte_gray, scat)

    clf = build_svm_pipeline()
    clf.fit(Ztr, ytr)
    y_pred = clf.predict(Zte)

    return {
        "J": J,
        "L": L,
        "max_order": max_order,
        "accuracy": accuracy_score(yte, y_pred),
        "f1_macro": f1_score(yte, y_pred, average="macro"),
        "f1_binary": f1_score(yte, y_pred),
        "n_features": Ztr.shape[1],
    }


def grid_search_scattering(
    Xtr_gray: np.ndarray,
    Xte_gray: np.ndarray,
    ytr: np.ndarray,
    yte: np.ndarray,
    J_range: list = SCAT_J_RANGE,
    L_range: list = SCAT_L_RANGE,
) -> pd.DataFrame:
    """Run scattering experiments for all (J, L) combinations.

    Returns
    -------
    DataFrame with columns: J, L, max_order, accuracy, f1_macro, f1_binary, n_features
    """
    results = []
    for J_val in J_range:
        for L_val in L_range:
            res = run_scattering_experiment(
                Xtr_gray, Xte_gray, ytr, yte,
                J=J_val, L=L_val,
            )
            results.append(res)
            print(f"  J={J_val}, L={L_val}: acc={res['accuracy']:.3f}, "
                  f"F1(macro)={res['f1_macro']:.3f}")

    return pd.DataFrame(results).sort_values("accuracy", ascending=False)
