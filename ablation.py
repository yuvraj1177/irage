"""
Ablation experiments: simplicity ladder under distribution shift.

Mandatory preprocessing for ALL arms:
  - Remove ratio features (201/210 broken, extreme outliers)
  - Remove consistency features (0.1% importance)
  - Remove near-duplicate pairs (|r| > 0.95)

Arms test: adversarial weights, feature stability, model depth.

Run: python3 -u ablation.py 2>&1 | tee output/ablation_log.txt
"""

import sys
import json
import time
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import StratifiedKFold


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def r2_score(y_true, y_pred):
    ss_res = ((y_true - y_pred) ** 2).sum()
    ss_tot = ((y_true - y_true.mean()) ** 2).sum()
    return 1.0 - ss_res / ss_tot


def optimal_alpha(y_true, y_pred):
    cov = np.cov(y_true, y_pred)[0, 1]
    var_pred = np.var(y_pred)
    if var_pred < 1e-15:
        return 0.0
    return cov / var_pred


def run_arm(name, X, y, folds, feat_names, weights, xgb_params,
            adv_w_full, hw_mask, lw_mask):
    """Train XGB with K-fold CV, return comprehensive metrics."""
    log(f"  ARM {name}: {X.shape[1]} features, "
        f"weights={'adv' if weights is not None else 'uniform'}, "
        f"depth={xgb_params.get('max_depth', 6)}")

    oof = np.zeros(len(y))
    fold_corrs = []
    fold_iters = []

    for i, (tr_idx, va_idx) in enumerate(folds):
        w_tr = weights[tr_idx] if weights is not None else None
        dtrain = xgb.DMatrix(X[tr_idx], label=y[tr_idx], weight=w_tr,
                             feature_names=feat_names)
        dval = xgb.DMatrix(X[va_idx], label=y[va_idx],
                           feature_names=feat_names)

        model = xgb.train(
            xgb_params, dtrain, 2000,
            evals=[(dval, "val")],
            early_stopping_rounds=100,
            verbose_eval=0,
        )
        pred = model.predict(dval)
        oof[va_idx] = pred
        fold_corrs.append(np.corrcoef(y[va_idx], pred)[0, 1])
        fold_iters.append(model.best_iteration)

    overall_corr = np.corrcoef(y, oof)[0, 1]
    overall_r2 = r2_score(y, oof)
    hw_r2 = r2_score(y[hw_mask], oof[hw_mask])
    lw_r2 = r2_score(y[lw_mask], oof[lw_mask])
    hw_corr = np.corrcoef(y[hw_mask], oof[hw_mask])[0, 1]
    lw_corr = np.corrcoef(y[lw_mask], oof[lw_mask])[0, 1]
    opt_a = optimal_alpha(y, oof)

    shrink_r2 = {}
    for alpha in [0.1, 0.3, 0.5, 0.7]:
        shrink_r2[alpha] = r2_score(y, oof * alpha)

    result = {
        "name": name,
        "n_features": X.shape[1],
        "overall_corr": overall_corr,
        "overall_r2": overall_r2,
        "hw_r2": hw_r2,
        "lw_r2": lw_r2,
        "hw_corr": hw_corr,
        "lw_corr": lw_corr,
        "opt_alpha": opt_a,
        "shrink_r2": shrink_r2,
        "fold_std": np.std(fold_corrs),
        "mean_iters": np.mean(fold_iters),
        "fold_corrs": fold_corrs,
    }

    log(f"    Overall: Corr={overall_corr:.6f}, R²={overall_r2:+.6f}")
    log(f"    HW (test-like): R²={hw_r2:+.6f}, Corr={hw_corr:.4f}")
    log(f"    LW (pessimistic): R²={lw_r2:+.6f}, Corr={lw_corr:.4f}")
    log(f"    Opt alpha={opt_a:.4f}, Fold std={np.std(fold_corrs):.6f}, "
        f"Mean iters={np.mean(fold_iters):.0f}")
    log(f"    Shrinkage R²: " + ", ".join(
        f"a={a}:{v:+.6f}" for a, v in shrink_r2.items()))
    return result


def main():
    log("Loading data...")
    y_full = np.load("output/y_train.npy")
    adv_w_full = np.load("output/adv_weights.npy")

    with open("output/feature_lists.json") as f:
        feat_lists = json.load(f)

    all_deduped = feat_lists["all_deduped"]
    stable_only = feat_lists["stable_only"]
    top50_stable = feat_lists["top50_stable"]

    train_df = pd.read_parquet("data/train-001.parquet")

    log("Subsampling 200K rows...")
    np.random.seed(42)
    N = 200_000
    idx = np.random.choice(len(y_full), N, replace=False)
    y = y_full[idx]
    adv_w = adv_w_full[idx]

    med_w = np.median(adv_w)
    hw_mask = adv_w > med_w
    lw_mask = adv_w <= med_w
    log(f"  HW rows: {hw_mask.sum()}, LW rows: {lw_mask.sum()}")

    X_all = train_df[all_deduped].values[idx].astype(np.float32)
    X_stable = train_df[stable_only].values[idx].astype(np.float32)
    X_top50 = train_df[top50_stable].values[idx].astype(np.float32)
    log(f"  Feature sets: all_deduped={X_all.shape[1]}, "
        f"stable={X_stable.shape[1]}, top50={X_top50.shape[1]}")

    del train_df

    bins = pd.qcut(y, 20, labels=False, duplicates="drop")
    skf = StratifiedKFold(5, shuffle=True, random_state=42)
    folds = list(skf.split(np.zeros(N), bins))

    base_params = {
        "objective": "reg:pseudohubererror",
        "eval_metric": "rmse",
        "learning_rate": 0.03,
        "subsample": 0.75,
        "colsample_bytree": 0.55,
        "reg_alpha": 0.5,
        "reg_lambda": 5.0,
        "tree_method": "hist",
        "verbosity": 0,
        "seed": 42,
    }

    results = []

    # ── Arm 1: Cleaned baseline (all deduped, adv weights, depth 6) ────
    params1 = {**base_params, "max_depth": 6, "min_child_weight": 1500}
    r = run_arm("1_baseline_d6_advw", X_all, y, folds,
                all_deduped, adv_w, params1, adv_w, hw_mask, lw_mask)
    results.append(r)

    # ── Arm 2: No adversarial weights (all deduped, uniform, depth 6) ──
    r = run_arm("2_no_weights_d6", X_all, y, folds,
                all_deduped, None, params1, adv_w, hw_mask, lw_mask)
    results.append(r)

    # ── Arm 3: Moderate depth (all deduped, uniform, depth 4) ──────────
    params3 = {**base_params, "max_depth": 4, "min_child_weight": 2000}
    r = run_arm("3_no_weights_d4", X_all, y, folds,
                all_deduped, None, params3, adv_w, hw_mask, lw_mask)
    results.append(r)

    # ── Arm 4: Stable features only (uniform, depth 6) ────────────────
    params4 = {**base_params, "max_depth": 6, "min_child_weight": 1500}
    r = run_arm("4_stable_d6", X_stable, y, folds,
                stable_only, None, params4, adv_w, hw_mask, lw_mask)
    results.append(r)

    # ── Arm 5: Stable + shallow (uniform, depth 3) ────────────────────
    params5 = {**base_params, "max_depth": 3, "min_child_weight": 3000}
    r = run_arm("5_stable_d3", X_stable, y, folds,
                stable_only, None, params5, adv_w, hw_mask, lw_mask)
    results.append(r)

    # ── Arm 6: Ultra-minimal (top 50 stable, uniform, depth 2) ────────
    params6 = {**base_params, "max_depth": 2, "min_child_weight": 5000}
    r = run_arm("6_minimal_d2", X_top50, y, folds,
                top50_stable, None, params6, adv_w, hw_mask, lw_mask)
    results.append(r)

    # ── Grand summary ──────────────────────────────────────────────────
    log("\n" + "=" * 90)
    log("GRAND SUMMARY")
    log("=" * 90)
    header = (f"{'Arm':<28} {'Feats':>5} {'OOF R²':>10} {'OOF Corr':>10} "
              f"{'HW R²':>10} {'LW R²':>10} {'Opt α':>7} {'R²@0.3':>10} "
              f"{'Fold σ':>8}")
    log(header)
    log("-" * len(header))
    for r in results:
        log(f"{r['name']:<28} {r['n_features']:>5} "
            f"{r['overall_r2']:>+10.6f} {r['overall_corr']:>10.6f} "
            f"{r['hw_r2']:>+10.6f} {r['lw_r2']:>+10.6f} "
            f"{r['opt_alpha']:>7.3f} {r['shrink_r2'][0.3]:>+10.6f} "
            f"{r['fold_std']:>8.6f}")

    log("\n" + "=" * 90)
    log("KEY COMPARISONS")
    log("=" * 90)

    def compare(a_idx, b_idx, dimension):
        a, b = results[a_idx], results[b_idx]
        delta_r2 = b["overall_r2"] - a["overall_r2"]
        delta_lw = b["lw_r2"] - a["lw_r2"]
        log(f"  {dimension}:")
        log(f"    {a['name']} → {b['name']}")
        log(f"    ΔR²(overall)={delta_r2:+.6f}, ΔR²(LW)={delta_lw:+.6f}")
        winner = b["name"] if delta_r2 > 0 else a["name"]
        robust = b["name"] if delta_lw > 0 else a["name"]
        log(f"    Better overall: {winner}, More robust: {robust}")

    compare(0, 1, "Adv weights vs uniform (depth 6, all features)")
    compare(1, 2, "Depth 6 vs 4 (uniform, all features)")
    compare(1, 3, "All features vs stable-only (depth 6, uniform)")
    compare(3, 4, "Depth 6 vs 3 (stable features, uniform)")
    compare(4, 5, "133 features d3 vs 50 features d2 (ultra-minimal)")

    with open("output/ablation_results.json", "w") as f:
        json.dump(results, f, indent=2, default=str)
    log("\nResults saved to output/ablation_results.json")
    log("Done.")


if __name__ == "__main__":
    main()
