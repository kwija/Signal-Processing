"""
Configuration constants for the Signal Processing project.

This module centralizes all hyperparameters and settings to ensure
reproducibility and easy experimentation.
"""

# ── Reproducibility ─────────────────────────────────────────────────
SEED = 42

# ── Dataset ─────────────────────────────────────────────────────────
CAT_LABEL = 3          # CIFAR-10 class index for "cat"
DOG_LABEL = 5          # CIFAR-10 class index for "dog"
SUBSET_TRAIN = 500     # Number of training samples
SUBSET_TEST = 500      # Number of test samples

# ── Scattering Transform ────────────────────────────────────────────
SCAT_J = 2             # Decomposition depth (scale invariance)
SCAT_L = 4             # Number of wavelet orientations
SCAT_MAX_ORDER = 2     # Maximum scattering order
IMAGE_SHAPE = (32, 32) # CIFAR-10 image dimensions

# Grid search ranges
SCAT_J_RANGE = [1, 2, 3]
SCAT_L_RANGE = [4, 8]

# ── SVM ─────────────────────────────────────────────────────────────
SVM_C = 1.0
SVM_MAX_ITER = 5000    # Increased from default 1000 to ensure convergence

# ── CNN ─────────────────────────────────────────────────────────────
CNN_LR = 1e-3
CNN_WEIGHT_DECAY = 1e-4
CNN_EPOCHS = 30
CNN_BATCH_SIZE = 64
CNN_TEST_BATCH_SIZE = 128

# ── Robustness ──────────────────────────────────────────────────────
NOISE_SIGMA = 0.1      # Gaussian noise std for robustness test
