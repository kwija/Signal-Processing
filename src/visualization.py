"""
Visualization utilities for publication-quality figures.

Provides:
  - Model comparison bar charts (accuracy + F1)
  - Training curves (learning dynamics)
  - Robustness comparison (clean vs noisy)
  - Scattering hyperparameter heatmaps
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams.update({
    "figure.dpi": 150,
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "legend.fontsize": 9,
})

# ── Color palette ───────────────────────────────────────────────────
SCAT_COLOR = "#2196F3"   # Blue for Scattering
CNN_S_COLOR = "#FF9800"  # Orange for CNN simple
CNN_B_COLOR = "#4CAF50"  # Green for CNN amélioré


def plot_model_comparison(
    labels: list[str],
    accuracies: list[float],
    f1_scores: list[float],
    title: str = "Model Comparison (500 test images)",
    save_path: str | None = None,
) -> None:
    """Bar chart comparing accuracy and F1-score across models."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    x = np.arange(len(labels))
    width = 0.32

    bars1 = ax.bar(x - width/2, accuracies, width, label="Accuracy",
                   color=[SCAT_COLOR, CNN_S_COLOR, CNN_B_COLOR], alpha=0.85)
    bars2 = ax.bar(x + width/2, f1_scores, width, label="F1 (macro)",
                   color=[SCAT_COLOR, CNN_S_COLOR, CNN_B_COLOR], alpha=0.5,
                   hatch="//")

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0.35, 0.75)
    ax.set_ylabel("Score")
    ax.set_title(title)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    # Value labels on bars
    for bar in list(bars1) + list(bars2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + 0.005, f"{h:.3f}",
                ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, bbox_inches="tight")
    plt.show()


def plot_training_curves(
    histories: dict[str, list[float]],
    title: str = "Training Curves",
    ylabel: str = "Test Accuracy",
    save_path: str | None = None,
) -> None:
    """Plot training/test accuracy curves for multiple models."""
    fig, ax = plt.subplots(figsize=(7, 4))
    colors = [CNN_S_COLOR, CNN_B_COLOR, SCAT_COLOR]

    for i, (name, hist) in enumerate(histories.items()):
        ax.plot(range(1, len(hist)+1), hist, label=name,
                color=colors[i % len(colors)], linewidth=2)

    ax.set_xlabel("Epoch")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, bbox_inches="tight")
    plt.show()


def plot_robustness_comparison(
    models: list[str],
    clean_acc: list[float],
    noisy_acc: list[float],
    sigma: float = 0.1,
    save_path: str | None = None,
) -> None:
    """Grouped bar chart comparing clean vs noisy performance."""
    fig, ax = plt.subplots(figsize=(6, 4))
    x = np.arange(len(models))
    width = 0.3

    ax.bar(x - width/2, clean_acc, width, label="Clean", color=SCAT_COLOR, alpha=0.8)
    ax.bar(x + width/2, noisy_acc, width, label=f"Noisy (σ={sigma})",
           color="#F44336", alpha=0.7)

    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylabel("Accuracy")
    ax.set_title(f"Robustness to Gaussian Noise (σ = {sigma})")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, bbox_inches="tight")
    plt.show()
