"""Generate test predictions: multi-seed XGB averaging + shrinkage sweep."""

import os
import json
import time
import numpy as np
import pandas as pd
import xgboost as xgb

import config


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def predict_xgb_test(
    X_test: np.ndarray, feature_cols: list[str]
) -> np.ndarray:
    """Average predictions across all seeds and folds."""
    dtest = xgb.DMatrix(X_test, feature_names=feature_cols)
    preds = []
    for s_idx in range(config.N_SEEDS):
        for f_idx in range(config.N_FOLDS):
            path = os.path.join(
                config.OUTPUT_DIR, f"xgb_s{s_idx}_f{f_idx}.json")
            if not os.path.exists(path):
                continue
            model = xgb.Booster()
            model.load_model(path)
            preds.append(model.predict(dtest))

    log(f"  Averaged {len(preds)} model predictions "
        f"({config.N_SEEDS} seeds x {config.N_FOLDS} folds)")
    return np.mean(preds, axis=0)


def postprocess(preds: np.ndarray, alpha: float) -> np.ndarray:
    """Apply shrinkage and clipping."""
    preds = preds * alpha
    preds = np.clip(preds, config.PRED_CLIP_LO, config.PRED_CLIP_HI)
    return preds


def write_submission(
    test_ids: np.ndarray, preds: np.ndarray, suffix: str = ""
) -> str:
    sub = pd.DataFrame({config.ID_COL: test_ids, config.TARGET_COL: preds})
    sub = sub.sort_values(config.ID_COL).reset_index(drop=True)
    fname = f"submission{suffix}.csv"
    out_path = os.path.join(config.OUTPUT_DIR, fname)
    sub.to_csv(out_path, index=False)
    return out_path


def main() -> None:
    log("Loading artefacts...")
    X_test = np.load(os.path.join(config.OUTPUT_DIR, "X_test.npy"))
    test_ids = np.load(os.path.join(config.OUTPUT_DIR, "test_ids.npy"))

    with open(os.path.join(config.OUTPUT_DIR, "selected_cols.json")) as f:
        selected_cols = json.load(f)

    log("Generating test predictions...")
    raw_preds = predict_xgb_test(X_test, selected_cols)
    log(f"  Raw pred stats: mean={raw_preds.mean():.6f}, "
        f"std={raw_preds.std():.6f}, "
        f"min={raw_preds.min():.6f}, max={raw_preds.max():.6f}")

    # Generate submissions at multiple shrinkage levels
    alphas = [0.1, 0.3, 0.5, 0.7, 1.0]
    log(f"\nGenerating {len(alphas)} submission variants...")

    sample_sub = pd.read_csv(config.SAMPLE_SUB_PATH)

    for alpha in alphas:
        preds = postprocess(raw_preds, alpha)
        suffix = f"_a{alpha:.1f}".replace(".", "")
        path = write_submission(test_ids, preds, suffix)

        sub = pd.read_csv(path)
        assert len(sub) == len(sample_sub), "Row count mismatch!"
        assert set(sub[config.ID_COL]) == set(sample_sub[config.ID_COL]), \
            "ID mismatch!"

        log(f"  alpha={alpha:.1f}: std={preds.std():.6f}, "
            f"abs_mean={np.abs(preds).mean():.6f} -> {path}")

    # Also write the default submission at configured alpha
    default_preds = postprocess(raw_preds, config.SHRINKAGE_ALPHA)
    path = write_submission(test_ids, default_preds)
    log(f"\n  Default (alpha={config.SHRINKAGE_ALPHA}): {path}")
    log("Done.")


if __name__ == "__main__":
    main()
