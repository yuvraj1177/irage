"""Validation framework: stratified K-fold, adversarial-weighted evaluation, SO3_T group CV."""

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, KFold

import config


def make_stratified_kfold(
    y: np.ndarray,
    n_folds: int = config.N_FOLDS,
    seed: int = config.RANDOM_SEED,
    n_bins: int = 20,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Stratified K-fold by binned target (handles continuous targets)."""
    bins = pd.qcut(y, q=n_bins, labels=False, duplicates="drop")
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    return list(skf.split(np.zeros(len(y)), bins))


def make_random_kfold(
    n: int,
    n_folds: int = config.N_FOLDS,
    seed: int = config.RANDOM_SEED,
) -> list[tuple[np.ndarray, np.ndarray]]:
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
    return list(kf.split(np.zeros(n)))


def make_so3t_group_folds(
    so3t_values: np.ndarray,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Leave-one-band-out CV using the discrete SO3_T clusters."""
    bands = _assign_so3t_bands(so3t_values)
    unique_bands = np.unique(bands)
    folds = []
    for b in unique_bands:
        val_mask = bands == b
        tr_idx = np.where(~val_mask)[0]
        va_idx = np.where(val_mask)[0]
        if len(va_idx) > 100:
            folds.append((tr_idx, va_idx))
    return folds


def _assign_so3t_bands(values: np.ndarray) -> np.ndarray:
    """Assign each SO3_T value to its nearest cluster band."""
    band_centers = [0.001, 0.0035, 0.006, 0.007, 0.0085, 0.0095, 0.014, 0.0175]
    centers = np.array(band_centers)
    bands = np.abs(values[:, None] - centers[None, :]).argmin(axis=1)
    return bands


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    weights: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute RMSE and Pearson correlation, optionally weighted."""
    residuals = y_true - y_pred

    if weights is not None:
        w = weights / weights.sum() * len(weights)
        rmse = np.sqrt((w * residuals**2).mean())
    else:
        rmse = np.sqrt((residuals**2).mean())

    if y_pred.std() < 1e-12 or y_true.std() < 1e-12:
        corr = 0.0
    else:
        corr = float(np.corrcoef(y_true, y_pred)[0, 1])

    return {"rmse": rmse, "corr": corr}


def evaluate_oof(
    y_true: np.ndarray,
    oof_preds: np.ndarray,
    adv_weights: np.ndarray | None = None,
) -> dict:
    """Report both unweighted and adversarial-weighted OOF metrics."""
    plain = compute_metrics(y_true, oof_preds)
    result = {"plain": plain}
    if adv_weights is not None:
        weighted = compute_metrics(y_true, oof_preds, weights=adv_weights)
        result["adversarial_weighted"] = weighted
    return result
