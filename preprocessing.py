"""Preprocessing: dedup, winsorize, target clip, correlation-based dedup."""

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

import config


def _build_duplicate_drop_list(columns: list[str]) -> list[str]:
    """Expand base duplicate names to include their lag variants."""
    drop = []
    for base in config.DUPLICATE_DROP_BASE:
        if base in columns:
            drop.append(base)
        for lag in ("_LagT1", "_LagT2", "_LagT3"):
            name = base + lag
            if name in columns:
                drop.append(name)
    return drop


def remove_duplicates(
    train: pd.DataFrame, test: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    drop = _build_duplicate_drop_list(train.columns.tolist())
    train = train.drop(columns=[c for c in drop if c in train.columns])
    test = test.drop(columns=[c for c in drop if c in test.columns])
    return train, test


def compute_winsor_bounds(
    train: pd.DataFrame, feature_cols: list[str]
) -> dict[str, tuple[float, float]]:
    bounds = {}
    for col in feature_cols:
        lo = train[col].quantile(config.WINSOR_LOWER)
        hi = train[col].quantile(config.WINSOR_UPPER)
        bounds[col] = (lo, hi)
    return bounds


def apply_winsorization(
    df: pd.DataFrame, bounds: dict[str, tuple[float, float]]
) -> pd.DataFrame:
    for col, (lo, hi) in bounds.items():
        if col in df.columns:
            df[col] = df[col].clip(lo, hi)
    return df


def clip_target(train: pd.DataFrame) -> tuple[pd.DataFrame, tuple[float, float]]:
    lo = train[config.TARGET_COL].quantile(config.TARGET_CLIP_LOWER)
    hi = train[config.TARGET_COL].quantile(config.TARGET_CLIP_UPPER)
    train[config.TARGET_COL] = train[config.TARGET_COL].clip(lo, hi)
    return train, (lo, hi)


def correlation_dedup(
    train: pd.DataFrame,
    feature_cols: list[str],
    threshold: float = config.CORR_DEDUP_THRESHOLD,
    sample_size: int = 30_000,
    seed: int = config.RANDOM_SEED,
) -> list[str]:
    """Remove one feature from each pair with |r| > threshold (keep higher variance)."""
    rng = np.random.RandomState(seed)
    n = min(sample_size, len(train))
    idx = rng.choice(len(train), n, replace=False)
    X = train[feature_cols].values[idx]

    corr = np.corrcoef(X, rowvar=False)
    np.fill_diagonal(corr, 0)
    variances = np.var(X, axis=0)

    drop_set: set[int] = set()
    for i in range(len(feature_cols)):
        if i in drop_set:
            continue
        for j in range(i + 1, len(feature_cols)):
            if j in drop_set:
                continue
            if abs(corr[i, j]) > threshold:
                if variances[i] <= variances[j]:
                    drop_set.add(i)
                else:
                    drop_set.add(j)

    return [c for i, c in enumerate(feature_cols) if i not in drop_set]


def preprocess(
    train: pd.DataFrame, test: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Full preprocessing pipeline."""
    train, test = remove_duplicates(train, test)

    feature_cols = [
        c for c in train.columns if c not in (config.ID_COL, config.TARGET_COL)
    ]

    bounds = compute_winsor_bounds(train, feature_cols)
    train = apply_winsorization(train, bounds)
    test = apply_winsorization(test, bounds)

    train, clip_bounds = clip_target(train)

    deduped_cols = correlation_dedup(train, feature_cols)

    meta = {
        "feature_cols": feature_cols,
        "deduped_cols": deduped_cols,
        "winsor_bounds": bounds,
        "target_clip": clip_bounds,
        "dropped_corr_dedup": len(feature_cols) - len(deduped_cols),
    }
    return train, test, meta
