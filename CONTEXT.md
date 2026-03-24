# Project Context: Short-Horizon Return Prediction (iRage Hackathon)

This document provides everything an AI assistant needs to resume work on this project.
Read this first, then `DIAGNOSTICS.md` for detailed experimental results.

---

## 1. Competition Overview

- **Platform**: Kaggle
- **URL**: `https://www.kaggle.com/competitions/short-horizon-return-prediction-challenge-by-i-rage`
- **Task**: Predict short-horizon financial returns from anonymized tabular data
- **Metric**: R² (coefficient of determination) — higher is better, negative means worse than predicting the mean
- **Timeline**: ~19 days remaining as of 2026-03-24, 5 submissions per day
- **Key constraint**: ALL leaderboard scores (across all competitors) are negative R². This is an extremely low signal-to-noise ratio problem with severe distribution shift between train and test.

## 2. Data

```
data/
  train-001.parquet    — 661,574 rows, 447 columns (~2.3 GB)
  test.parquet         — 165,394 rows, 446 columns (~1.5 GB)
  sample_submission.csv — expected output format (ID, TARGET)
```

### Schema
- `ID`: Integer identifier (arbitrary, NOT temporal — verified in H1)
- `TARGET`: `100 * (Price[t+H] - Price[t]) / Price[t]` — percentage return, heavy-tailed (kurtosis=48), mean≈0, std≈0.031
- `Price`: Base price (~100), mild shift between train/test (KS=0.057)
- `SO3_T`: Discrete categorical variable (NOT a time proxy — verified in H2), duplicate of S03_V06_W02
- **Features**: 112 base features + 333 lag-difference features (LagT1/T2/T3 variants)
  - Prefixes: S01, S02, S03 (feature families)
  - Suffixes: T01–T06 (intra-family groups), LagT1/T2/T3 (lag variants)
- Data is **shuffled**: no temporal order preserved

### Critical data properties
- Distribution shift: train vs test are perfectly separable (adversarial AUC=1.0)
- 299/445 features have KS > 0.05 between train and test
- The features driving adversarial separability are NOT the same as the predictive features (overlap 1/20)
- Signal concentrates in large |target| values (Corr=0.284 for P90-P99 vs Corr=0.026 for P0-P25)

## 3. Codebase Architecture

```
Irage/
├── config.py              — All hyperparameters and paths (60 lines)
├── preprocessing.py       — Dedup, winsorize, target clip, correlation dedup (117 lines)
├── feature_engineering.py — EMPTY: all FE removed after ablation (9 lines)
├── feature_stability.py   — KS-test between train/test distributions (61 lines)
├── adversarial_validation.py — Train/test classifier for sample weights (88 lines)
├── validation.py          — Stratified K-fold, metrics computation (88 lines)
├── train.py               — Main training pipeline: preprocessing → multi-seed XGB (151 lines)
├── predict.py             — Multi-seed XGB prediction + shrinkage sweep (97 lines)
├── ablation.py            — Controlled experiment runner, 200K subsample (240 lines)
├── requirements.txt       — pandas, pyarrow, numpy, scipy, scikit-learn, lightgbm, xgboost
├── DIAGNOSTICS.md         — Living experiment log with all findings (259 lines)
├── CONTEXT.md             — This file
├── data/                  — Raw data (parquet files)
└── output/                — Models, predictions, submissions, intermediate artifacts
```

### Pipeline flow
```
train.py:
  1. Load parquet data
  2. Preprocessing (preprocessing.py):
     a. Remove known duplicate features (6 base names + lag variants)
     b. Winsorize features at 1st/99th percentile (train bounds applied to test)
     c. Clip target at 1st/99th percentile
     d. Correlation dedup: remove one from pairs with |r| > 0.95 (keep higher variance)
     → Results in ~347 features
  3. Multi-seed XGB training (3 seeds × 5 stratified folds = 15 models)
     - Objective: reg:pseudohubererror (Huber loss)
     - depth=6, min_child_weight=1500, lr=0.02, 4000 rounds, early_stop=200
     - NO adversarial reweighting (removed — confirmed harmful)
     - NO feature engineering (removed — ratios broken, consistency dead)
  4. Save 15 XGB models + OOF predictions + metadata

predict.py:
  1. Load 15 saved models
  2. Average predictions across all seeds and folds
  3. Generate submissions at shrinkage alphas [0.1, 0.3, 0.5, 0.7, 1.0]
  4. Apply prediction clipping
```

### Key config values (config.py)
```python
XGB_PARAMS = {
    "objective": "reg:pseudohubererror",
    "max_depth": 6,
    "min_child_weight": 1500,
    "learning_rate": 0.02,
    "subsample": 0.75,
    "colsample_bytree": 0.55,
    "reg_alpha": 0.5,
    "reg_lambda": 5.0,
}
XGB_ROUNDS = 4000
XGB_EARLY_STOP = 200
N_SEEDS = 3  # seeds: 42, 1042, 2042
N_FOLDS = 5
```

## 4. What Has Been Tried (and Results)

### Pipeline V0 (abandoned)
- 3 models: XGBoost + LightGBM + Ridge, with ensemble
- Adversarial reweighting (sample weights from train/test classifier)
- Feature engineering: ratio features (LagT2/LagT1), consistency features (sign agreement)
- 615 total features
- OOF: XGB Corr=0.188, R²=0.035
- Never submitted to leaderboard in this form

### Pipeline V1 (current)
- XGBoost only, 3 seeds × 5 folds
- No adversarial weights, no feature engineering
- 347 deduped features
- OOF: Corr=0.398, R²=0.103
- **Leaderboard: R²=-0.02880 at α=1.0, R²=-0.00021 at α=0.1**

### Ablation experiments (200K subsample, 6 arms)
Tested: adversarial weights, feature stability filtering, model depth
- Adversarial reweighting: catastrophically harmful (15x worse R², collapses ESS)
- Shallower models: just weaker, not more robust
- Stable-only features: 55% worse absolute R², marginally better HW/LW ratio
- Ultra-simple models: kill signal entirely
- Winner: all deduped features, uniform weights, depth 6

### Things that were removed and why
| Component | Reason | Evidence |
|-----------|--------|----------|
| Adversarial reweighting | Collapses ESS to 18.9%, causes early stopping | Ablation H8 |
| Ratio features (210) | 201/210 numerically broken (near-zero denominators) | Feature analysis |
| Consistency features (105) | 0.1% importance, 78 have zero importance | Feature analysis |
| LightGBM | Weaker than XGB (Corr 0.160 vs 0.188), no unique signal | OOF comparison |
| Ridge | Corr=0.026, near-random | OOF comparison |
| Ensemble module | Single best model (XGB) outperformed all blends | Ensemble optimization |

## 5. The Core Problem (read this carefully)

**OOF R²=0.103 but leaderboard R²≈0.** The model learns real patterns in training data that do NOT transfer to test data.

From 4 leaderboard submissions at different shrinkage levels, we fitted:
```
R²(α) = 2αc − α²v
c = +0.000435  (signal: barely positive)
v = 0.02967    (noise: prediction variance / target variance)
optimal α = 0.015
max R² = +0.000006
```

The model IS pointing in the right direction (c > 0), but the signal is ~900x weaker on test than on train. Prediction variance overwhelms signal by ~34x at any useful alpha.

**Why this happens**: The most predictive features have moderate distribution shift (KS 0.05–0.14). The feature-target relationships learned in raw feature space partially break down on test. Corr(predictive_importance, KS_stat) = 0.45 — the most useful features are the most shifted.

**What needs to change**: We need to increase c (signal transfer) by ~40x to reach R²=+0.01. This requires a fundamentally different approach to feature representation, not incremental tuning. The current plan prioritizes **RankGauss feature transformation** (making the model learn in rank-space, invariant to marginal distribution shifts) as the highest-impact intervention.

## 6. Settled Questions (do NOT re-investigate)

These have been rigorously tested. See DIAGNOSTICS.md Section 2 for full evidence.

| Question | Answer |
|----------|--------|
| Are IDs temporal? | NO — arbitrary post-shuffle indices |
| Is SO3_T a time proxy? | NO — duplicate of S03_V06_W02, discrete bands |
| Does adversarial reweighting help? | NO — catastrophically harmful |
| Do shallower models generalize better? | NO — just weaker, HW/LW ratio unchanged |
| Do stable-only features generalize better? | MIXED — marginally better ratio, 55% worse absolute |
| Do ratio features add value? | UNKNOWN — they were broken (near-zero denominators), properly-clipped ratios untested |
| Does the OOF signal transfer to test? | BARELY — c=+0.000435, max R²≈0 |

## 7. Next Steps (Implementation Plan)

See the plan file in `.cursor/plans/` for full details. Priority order:

1. **RankGauss feature transformation** — Transform all features to N(0,1) via quantile mapping (fit on train, apply to both). This makes the model invariant to marginal distribution shifts. THE single highest-priority experiment.
2. **Ridge regression on RankGauss features** — Linear models have lower prediction variance (v). Even with less signal, c/v ratio may improve.
3. **Aggressive target clipping** (5th/95th) — Force the model away from extreme events that may not transfer.
4. **MAE loss** — More robust than Huber to kurtosis=48 target.
5. **Diverse ensembles** — Average XGB + Ridge + different representations to reduce v.

### Experimental protocol
Every experiment should:
1. Run on 200K subsample first (~20 min)
2. Measure OOF R², Corr, fold std
3. If promising, full 661K training (~3h)
4. Submit at 2 alphas, fit c and v from leaderboard score
5. Document in DIAGNOSTICS.md

### Key equations
```
Leaderboard R²(α) = 2αc − α²v
c = Cov(pred, y_test) / Var(y_test)    — signal strength
v = Var(pred) / Var(y_test)             — variance penalty
optimal α = c / v
max R² = c² / v
```
For each new model, submit at 2+ alphas to estimate its c and v. A model is better if it has higher c²/v.

## 8. Output Directory Contents

```
output/
  # Current V1 models (15 XGB models)
  xgb_s{0,1,2}_f{0,1,2,3,4}.json  — XGB model files (seed × fold)
  
  # Predictions and metadata
  oof_xgb_avg.npy          — Averaged OOF predictions (661K)
  y_train.npy              — Training targets
  X_test.npy               — Test features (347 cols, float32)
  test_ids.npy             — Test IDs
  selected_cols.json       — Feature column names used
  results.json             — OOF metrics
  
  # Submissions
  submission.csv           — Default (α=1.0)
  submission_a{01,03,05,07,10}.csv — Shrinkage variants
  
  # Legacy artifacts (from V0, can be ignored)
  adv_weights.npy          — Adversarial weights (no longer used in training)
  feature_lists.json       — Feature lists including stable/unstable categorization
  lgb_fold*.txt            — Old LightGBM models
  xgb_fold{0-4}.json       — Old single-seed XGB models
  oof_lgb.npy, oof_ridge.npy, oof_xgb.npy — Old OOF predictions
  ridge_models.pkl         — Old Ridge models
  ablation_results.json    — Ablation experiment results
```

## 9. Environment

- macOS (darwin 25.0.0)
- Python 3 (system python with `--break-system-packages` for pip)
- Dependencies: pandas, pyarrow, numpy, scipy, scikit-learn, lightgbm, xgboost
- No GPU (CPU-only XGBoost with `tree_method='hist'`)
- Full training takes ~2h 47min on this machine
- 200K subsample ablation takes ~20 min per arm

## 10. Critical Lessons Learned

1. **High OOF ≠ good test score.** OOF R²=0.103 → leaderboard R²≈0. Always validate with leaderboard.
2. **Adversarial reweighting is dangerous.** It collapsed ESS to 18.9% and was 15x worse than uniform weights.
3. **Feature engineering must be numerically stable.** Ratio features with near-zero denominators dominated model importance but were fitting noise.
4. **The quadratic shrinkage model R²(α) = 2αc − α²v is exact.** Submit at 2+ alphas to characterize any model's signal transfer (c) and variance penalty (v).
5. **Marginal feature distribution shift is the core problem.** Predictive features have KS=0.05–0.14. Rank-based representations may solve this by making the model invariant to marginal shifts.
6. **Ablate before building.** Every assumption was wrong until tested. Test one thing at a time on 200K subsample before committing to full training.
7. **Document everything in DIAGNOSTICS.md.** This prevents re-investigating settled questions and provides evidence for decisions.

---

*Last updated: 2026-03-24*
