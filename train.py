"""Training pipeline: preprocessing -> multi-seed XGB training.

No feature engineering (ratio/consistency features removed).
No adversarial reweighting (confirmed harmful by ablation).
"""

import os
import json
import time
import numpy as np
import pandas as pd
import xgboost as xgb

import config
import preprocessing as prep
import validation as val


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    log("Loading data...")
    train = pd.read_parquet(config.TRAIN_PATH)
    test = pd.read_parquet(config.TEST_PATH)
    log(f"  Train: {train.shape}, Test: {test.shape}")
    return train, test


def run_preprocessing(
    train: pd.DataFrame, test: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    log("Preprocessing: dedup, winsorize, target clip, correlation dedup...")
    train, test, meta = prep.preprocess(train, test)
    lo, hi = meta["target_clip"]
    log(f"  Target clipped to [{lo:.6f}, {hi:.6f}]")
    log(f"  Features after name-dedup: {len(meta['feature_cols'])}")
    log(f"  Features after corr-dedup: {len(meta['deduped_cols'])} "
        f"(dropped {meta['dropped_corr_dedup']})")
    return train, test, meta


def train_xgb(
    X: np.ndarray,
    y: np.ndarray,
    feature_cols: list[str],
    folds: list[tuple[np.ndarray, np.ndarray]],
    seed: int = config.RANDOM_SEED,
) -> tuple[np.ndarray, list, list[dict]]:
    """Train XGBoost with K-fold CV. Returns OOF predictions, models, fold metrics."""
    oof = np.zeros(len(y))
    models = []
    fold_metrics = []
    params = {**config.XGB_PARAMS, "seed": seed}

    for i, (tr_idx, va_idx) in enumerate(folds):
        dtrain = xgb.DMatrix(X[tr_idx], label=y[tr_idx],
                             feature_names=feature_cols)
        dval = xgb.DMatrix(X[va_idx], label=y[va_idx],
                           feature_names=feature_cols)

        model = xgb.train(
            params,
            dtrain,
            num_boost_round=config.XGB_ROUNDS,
            evals=[(dval, "val")],
            early_stopping_rounds=config.XGB_EARLY_STOP,
            verbose_eval=500,
        )
        pred = model.predict(dval)
        oof[va_idx] = pred
        models.append(model)

        m = val.compute_metrics(y[va_idx], pred)
        fold_metrics.append(m)
        log(f"  XGB seed={seed} Fold {i}: RMSE={m['rmse']:.6f}, "
            f"Corr={m['corr']:.6f}, iters={model.best_iteration}")

    overall = val.compute_metrics(y, oof)
    log(f"  XGB seed={seed} OOF: RMSE={overall['rmse']:.6f}, "
        f"Corr={overall['corr']:.6f}")
    return oof, models, fold_metrics


def main() -> dict:
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    results: dict = {}

    train_raw, test_raw = load_data()
    train, test, meta = run_preprocessing(train_raw, test_raw)

    selected_cols = meta["deduped_cols"]
    log(f"Using {len(selected_cols)} features (deduped, no FE)")

    X = train[selected_cols].values.astype(np.float32)
    y = train[config.TARGET_COL].values.astype(np.float64)
    X_test = test[selected_cols].values.astype(np.float32)
    test_ids = test[config.ID_COL].values

    folds = val.make_stratified_kfold(y)

    # Multi-seed XGB training
    all_oof = []
    all_models = []

    seeds = [config.RANDOM_SEED + i * 1000 for i in range(config.N_SEEDS)]
    for seed in seeds:
        log(f"\n===== XGBoost (seed={seed}) =====")
        oof, models, metrics = train_xgb(X, y, selected_cols, folds, seed=seed)
        all_oof.append(oof)
        all_models.append(models)

    # Average OOF across seeds
    avg_oof = np.mean(all_oof, axis=0)
    avg_metrics = val.compute_metrics(y, avg_oof)
    log(f"\n===== Multi-seed averaged OOF =====")
    log(f"  RMSE={avg_metrics['rmse']:.6f}, Corr={avg_metrics['corr']:.6f}")

    # R² calculation
    ss_res = ((y - avg_oof) ** 2).sum()
    ss_tot = ((y - y.mean()) ** 2).sum()
    r2 = 1.0 - ss_res / ss_tot
    log(f"  R²={r2:.6f}")
    results["oof_r2"] = r2
    results["oof_corr"] = avg_metrics["corr"]

    # Save artefacts
    log("Saving artefacts...")
    np.save(os.path.join(config.OUTPUT_DIR, "oof_xgb_avg.npy"), avg_oof)
    np.save(os.path.join(config.OUTPUT_DIR, "y_train.npy"), y)
    np.save(os.path.join(config.OUTPUT_DIR, "X_test.npy"), X_test)
    np.save(os.path.join(config.OUTPUT_DIR, "test_ids.npy"), test_ids)

    with open(os.path.join(config.OUTPUT_DIR, "selected_cols.json"), "w") as f:
        json.dump(selected_cols, f)

    for s_idx, models in enumerate(all_models):
        for f_idx, m in enumerate(models):
            m.save_model(os.path.join(
                config.OUTPUT_DIR, f"xgb_s{s_idx}_f{f_idx}.json"))

    with open(os.path.join(config.OUTPUT_DIR, "results.json"), "w") as f:
        json.dump(results, f, indent=2, default=str)

    log("Training complete.")
    return results


if __name__ == "__main__":
    main()
