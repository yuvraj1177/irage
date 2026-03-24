"""Feature stability analysis: KS tests between train and test distributions."""

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

import config


def compute_ks_statistics(
    train: pd.DataFrame,
    test: pd.DataFrame,
    feature_cols: list[str],
    sample_size: int = 50_000,
    seed: int = config.RANDOM_SEED,
) -> pd.DataFrame:
    """Compute two-sample KS statistic for each feature between train and test."""
    rng = np.random.RandomState(seed)
    n_tr = min(sample_size, len(train))
    n_te = min(sample_size, len(test))
    tr_idx = rng.choice(len(train), n_tr, replace=False)
    te_idx = rng.choice(len(test), n_te, replace=False)

    records = []
    for col in feature_cols:
        ks_stat, ks_pval = ks_2samp(
            train[col].values[tr_idx], test[col].values[te_idx]
        )
        records.append({"feature": col, "ks_stat": ks_stat, "ks_pval": ks_pval})

    df = pd.DataFrame(records).sort_values("ks_stat", ascending=False).reset_index(drop=True)
    return df


def categorize_features(
    ks_df: pd.DataFrame,
    stable_threshold: float = config.KS_STABLE,
    moderate_threshold: float = config.KS_MODERATE,
) -> dict[str, list[str]]:
    """Split features into stable / moderate / unstable tiers."""
    stable = ks_df.loc[ks_df["ks_stat"] <= stable_threshold, "feature"].tolist()
    moderate = ks_df.loc[
        (ks_df["ks_stat"] > stable_threshold) & (ks_df["ks_stat"] <= moderate_threshold),
        "feature",
    ].tolist()
    unstable = ks_df.loc[ks_df["ks_stat"] > moderate_threshold, "feature"].tolist()
    return {"stable": stable, "moderate": moderate, "unstable": unstable}


def select_features_by_tier(
    tiers: dict[str, list[str]], mode: str = "stable+moderate"
) -> list[str]:
    """Return a feature list based on the selected tier mode.

    Modes: 'stable', 'stable+moderate', 'all'
    """
    if mode == "stable":
        return tiers["stable"]
    if mode == "stable+moderate":
        return tiers["stable"] + tiers["moderate"]
    return tiers["stable"] + tiers["moderate"] + tiers["unstable"]
