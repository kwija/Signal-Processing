"""
Training, evaluation, and benchmarking utilities for CNN models.

Provides:
  - Generic training loop with train/test accuracy tracking
  - Model evaluation with comprehensive metrics (accuracy, macro F1, binary F1)
  - Timing benchmarks for fair comparison with Scattering+SVM
"""

from __future__ import annotations

import time
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score, f1_score, classification_report

from src.config import (
    CNN_LR, CNN_WEIGHT_DECAY, CNN_EPOCHS,
    CNN_BATCH_SIZE, CNN_TEST_BATCH_SIZE, SEED,
)


def set_seed(seed: int = SEED) -> None:
    """Fix all random seeds for reproducibility."""
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def prepare_loaders(
    Xtr_rgb: np.ndarray,
    ytr: np.ndarray,
    Xte_rgb: np.ndarray,
    yte: np.ndarray,
    batch_size: int = CNN_BATCH_SIZE,
    test_batch_size: int = CNN_TEST_BATCH_SIZE,
) -> tuple[DataLoader, DataLoader]:
    """Create PyTorch DataLoaders from NumPy arrays.

    Expects RGB images of shape (N, H, W, C) — transposes to (N, C, H, W).
    """
    Xtr_t = torch.tensor(Xtr_rgb.transpose(0, 3, 1, 2), dtype=torch.float32)
    ytr_t = torch.tensor(ytr, dtype=torch.long)
    Xte_t = torch.tensor(Xte_rgb.transpose(0, 3, 1, 2), dtype=torch.float32)
    yte_t = torch.tensor(yte, dtype=torch.long)

    train_loader = DataLoader(
        TensorDataset(Xtr_t, ytr_t),
        batch_size=batch_size, shuffle=True,
    )
    test_loader = DataLoader(
        TensorDataset(Xte_t, yte_t),
        batch_size=test_batch_size, shuffle=False,
    )
    return train_loader, test_loader


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    """Run one training epoch. Returns (avg_loss, accuracy)."""
    model.train()
    total, correct, loss_sum = 0, 0, 0.0

    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()
        logits = model(xb)
        loss = criterion(logits, yb)
        loss.backward()
        optimizer.step()

        loss_sum += loss.item() * xb.size(0)
        correct += (logits.argmax(1) == yb).sum().item()
        total += xb.size(0)

    return loss_sum / total, correct / total


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate a model on a DataLoader. Returns (y_true, y_pred)."""
    model.eval()
    all_true, all_pred = [], []

    for xb, yb in loader:
        xb = xb.to(device)
        preds = model(xb).argmax(1).cpu().numpy()
        all_pred.append(preds)
        all_true.append(yb.numpy())

    return np.concatenate(all_true), np.concatenate(all_pred)


def train_and_evaluate(
    model: nn.Module,
    train_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
    n_epochs: int = CNN_EPOCHS,
    lr: float = CNN_LR,
    weight_decay: float = CNN_WEIGHT_DECAY,
    verbose: bool = True,
) -> dict:
    """Full training pipeline with epoch-by-epoch tracking.

    Returns
    -------
    dict with keys:
        train_acc_history, test_acc_history : lists of float
        y_true, y_pred : final test predictions
        accuracy, f1_macro, f1_binary : final metrics
        report : classification report string
    """
    model = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()

    train_acc_hist, test_acc_hist = [], []

    for epoch in range(n_epochs):
        tr_loss, tr_acc = train_epoch(model, train_loader, optimizer, criterion, device)
        y_true, y_pred = evaluate_model(model, test_loader, device)
        te_acc = accuracy_score(y_true, y_pred)

        train_acc_hist.append(tr_acc)
        test_acc_hist.append(te_acc)

        if verbose:
            print(f"  Epoch {epoch+1:02d}: train acc {tr_acc:.3f} | test acc {te_acc:.3f}")

    # Final evaluation
    y_true, y_pred = evaluate_model(model, test_loader, device)
    acc = accuracy_score(y_true, y_pred)
    f1_m = f1_score(y_true, y_pred, average="macro")
    f1_b = f1_score(y_true, y_pred)
    report = classification_report(y_true, y_pred, target_names=["cat", "dog"])

    return {
        "train_acc_history": train_acc_hist,
        "test_acc_history": test_acc_hist,
        "y_true": y_true,
        "y_pred": y_pred,
        "accuracy": acc,
        "f1_macro": f1_m,
        "f1_binary": f1_b,
        "report": report,
    }


def benchmark_pipeline(
    func: Callable,
    label: str,
    **kwargs,
) -> dict:
    """Time a pipeline function and return results with timing info."""
    t0 = time.perf_counter()
    result = func(**kwargs)
    elapsed = time.perf_counter() - t0
    result["method"] = label
    result["total_time_s"] = elapsed
    return result
