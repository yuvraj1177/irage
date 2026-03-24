"""Adversarial validation: classify train vs test, produce sample weights."""

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold

import config


def compute_adversarial_weights(
    train_features: np.ndarray,
    test_features: np.ndarray,
    feature_names: list[str] | None = None,
    n_folds: int = 5,
    seed: int = config.RANDOM_SEED,
) -> tuple[np.ndarray, dict]:
    """Train a classifier to distinguish train from test rows.

    Returns
    -------
    weights : ndarray of shape (n_train,)
        Per-row weights: p(test) / (1 - p(test)), clipped and normalised so
        they sum to n_train.  Rows that look more like test get higher weight.
    info : dict
        Feature importances and OOF AUC.
    """
    n_train = len(train_features)
    n_test = len(test_features)

    X = np.vstack([train_features, test_features])
    y = np.concatenate([np.zeros(n_train), np.ones(n_test)])

    oof_probs = np.zeros(len(X))
    importances = np.zeros(train_features.shape[1])

    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    params = {
        "objective": "binary",
        "metric": "auc",
        "verbosity": -1,
        "num_leaves": 31,
        "learning_rate": 0.05,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
    }

    for fold, (tr_idx, va_idx) in enumerate(skf.split(X, y)):
        dtrain = lgb.Dataset(X[tr_idx], label=y[tr_idx])
        dval = lgb.Dataset(X[va_idx], label=y[va_idx], reference=dtrain)
        model = lgb.train(
            params,
            dtrain,
            num_boost_round=500,
            valid_sets=[dval],
            callbacks=[lgb.early_stopping(50), lgb.log_evaluation(0)],
        )
        oof_probs[va_idx] = model.predict(X[va_idx])
        importances += model.feature_importance(importance_type="gain")

    importances /= n_folds

    from sklearn.metrics import roc_auc_score

    auc = roc_auc_score(y, oof_probs)

    # Extract train-row probabilities and convert to importance weights
    train_probs = oof_probs[:n_train]
    # Clip to avoid division by zero or extreme weights
    train_probs = np.clip(train_probs, 0.01, 0.99)
    raw_weights = train_probs / (1.0 - train_probs)
    # Clip extreme weights and normalise so mean == 1
    raw_weights = np.clip(raw_weights, np.percentile(raw_weights, 1),
                          np.percentile(raw_weights, 99))
    weights = raw_weights / raw_weights.mean()

    info = {
        "auc": auc,
        "feature_importances": dict(zip(feature_names or [], importances)),
        "weight_stats": {
            "min": float(weights.min()),
            "max": float(weights.max()),
            "mean": float(weights.mean()),
            "std": float(weights.std()),
        },
    }
    return weights, info
