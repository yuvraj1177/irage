---
name: Long-Term Model Improvement
overview: "Systematic 19-day research plan to improve test R² from ~0 to positive territory, addressing the core problem: OOF Corr=0.40 does not transfer (test c=0.000435, effectively zero). The plan prioritizes feature representation changes (RankGauss) and model diversity over hyperparameter tuning, structured as controlled experiments with mandatory documentation."
todos:
  - id: diag-update
    content: "Update DIAGNOSTICS.md: add all 4 leaderboard scores, correct c to +0.000435, add H12 verdict, add 4-point quadratic model"
    status: completed
  - id: rankgauss-subsample
    content: "Phase 1c: Implement RankGauss transform in preprocessing.py + run 200K subsample ablation (RankGauss XGB vs raw XGB vs RankGauss Ridge vs raw Ridge)"
    status: pending
  - id: quick-baselines
    content: "Phase 1b/1d: Train Ridge regression on raw + RankGauss features, submit all-zeros baseline"
    status: pending
  - id: rankgauss-full
    content: "Phase 2a: If RankGauss subsample is promising, full 661K training with best representation + submit at multiple alphas"
    status: pending
  - id: target-engineering
    content: "Phase 3: Test aggressive target clipping (5th/95th) and MAE loss on 200K subsample"
    status: pending
  - id: model-diversity
    content: "Phase 5: Build diverse ensemble (Ridge + XGB, multi-representation) based on Phase 1-3 winners"
    status: pending
  - id: experiment-framework
    content: "Create experiment.py: generalized ablation script supporting different feature transforms, losses, and models with standardized output"
    status: pending
isProject: false
---

# Long-Term Model Improvement Plan

## Situation Analysis (from 4 leaderboard submissions)

All 4 scores fit the quadratic R²(a) = 2ac - a²v with:

- **c = +0.000435** (signal: barely positive, not negative)
- **v = 0.02967** (noise: prediction variance / target variance)
- **Optimal a = 0.015, max R² = +0.000006** (current model is at ceiling)

The model captures a trivially small positive signal that is completely overwhelmed by prediction variance (v/2c ratio ~ 34x). OOF Corr=0.40 collapses to effectively Corr~0.01 on test.

**To reach R²=+0.01, we need c >= 0.017 — a 40x increase in signal transfer.** Incremental tuning cannot achieve this. We need fundamentally different feature representations or modeling approaches.

## Root Cause Diagnosis

The 5 tensions and their current status:

- **Objective vs Heavy Tails**: Target kurtosis=48. Signal concentrates in large |y| (Corr=0.284 at P90-P99). These extreme events may be the MOST distribution-dependent. The model over-indexes on them, and those patterns reverse on test. Current Huber loss is already semi-robust but still sensitive to extremes.
- **Signal vs Stability**: Top predictive features have KS=0.05-0.14. Removing them kills OOF (ablation H10: -55% R²). But their RAW values shift between train and test. The solution is NOT to remove features, but to transform them into a distribution-invariant representation (ranks/quantiles).
- **Distribution Shift**: Adversarial AUC=1 confirms shift. The features DRIVING the shift are not the predictive features (overlap 1/20). But the predictive features have moderate marginal shift. Key question: is the conditional relationship y|rank(X) more stable than y|X? If yes, rank features solve this.
- **Model Capacity**: Depth 6 is necessary (ablation H9: depth 4 loses 41% R²). The model underfits at lower depths. Don't reduce capacity — change the representation.
- **Generalization**: HW/LW R² ratio was ~1.2x in ablation, suggesting moderate uniformity within train. But train-to-test transfer is the real gap (900x signal collapse). We need experiments that test actual leaderboard transfer, not just HW/LW proxies.

## Experimental Protocol

Every experiment follows this protocol:

1. **Hypothesis** — clear statement of what we expect and why
2. **Quick run** — 200K subsample, 1 seed, 5-fold XGB (~20 min)
3. **Measure** — OOF R², Corr, fold std, HW/LW R²
4. **Compare** — against baseline Arm 2 (current winner: R²=+0.022 on 200K)
5. **If promising (OOF R² >= 0.015)** — full 661K training (3 seeds, ~3h)
6. **Submit** — at optimal alpha (from OOF) + at alpha=0.1 (safe hedge)
7. **Record** — update DIAGNOSTICS.md with leaderboard result, fitted c and v
8. **Learn** — update c/v model, adjust strategy

For each full submission, we can fit the quadratic to estimate c and v for that model variant, allowing direct comparison of signal transfer across approaches.

---

## Phase 1: Diagnostics Update + Quick Baselines (Days 1-2)

### 1a. Update DIAGNOSTICS.md

- Record all 4 leaderboard scores
- Correct c estimate to +0.000435 (from -0.00135)
- Add H12: "OOF signal transfers to test" — MOSTLY REJECTED (900x collapse)
- Update the extrapolation model with 4-point fit

### 1b. Ridge Regression Baseline (30 min compute)

- **Hypothesis**: Linear models have much lower v (prediction variance). Even if c is smaller, c/v ratio may improve, giving better R² at optimal alpha.
- Train Ridge (with RankGauss features, see 1c) on full 661K data
- Ridge trains in seconds — test multiple regularization strengths
- Ridge naturally produces smaller predictions than XGB, reducing v

### 1c. RankGauss Feature Transform (the single highest-priority experiment)

- **Hypothesis**: If feature RANKINGS are more stable than raw values across train/test, training on rank-transformed features will dramatically increase c (signal transfer).
- Implementation: `sklearn.preprocessing.QuantileTransformer(output_distribution='normal')` fit on train, applied to both train and test
- This makes every feature N(0,1) distributed, so the model learns purely from relative ordering
- Test with BOTH XGB and Ridge
- **Why this is #1 priority**: Jane Street competition winners used rank transformations. Research confirms rank transforms make features distribution-invariant. Our features have moderate KS shift in RAW values — but if their relative rankings are preserved, RankGauss eliminates the shift entirely.

### 1d. All-zeros baseline

- Submit a constant prediction (e.g., mean of training target ≈ 0) to confirm R²=0.0 as baseline
- This costs 1 submission but establishes ground truth

## Phase 2: Feature Representation Deep Dive (Days 3-6)

### 2a. RankGauss + XGB (full training if 1c looks good on subsample)

- 3-seed, 5-fold training on RankGauss features
- Submit at multiple alphas to fit c and v for this representation

### 2b. Quantile-Uniform Transform

- **Hypothesis**: Uniform [0,1] output may work better than normal for tree models (trees split on thresholds, uniform spacing is optimal)
- `QuantileTransformer(output_distribution='uniform')`

### 2c. Per-feature Percentile Binning

- **Hypothesis**: Discretizing features into 50-100 bins (based on train percentiles) forces the model to use only rank-order information AND reduces noise from exact values
- Effectively a coarser version of RankGauss that's more robust to distribution tail differences

### 2d. Feature-level Distribution Alignment

- **Hypothesis**: Instead of transforming to ranks, map TEST features to match TRAIN distributions using quantile-quantile mapping
- `QuantileTransformer` fit on test, transform test; OR fit separate transformers on train and test, then use train's inverse transform after test's forward transform
- This preserves the raw-value space the model was trained on, but aligns test marginals to match

## Phase 3: Target Engineering (Days 4-7, parallel with Phase 2)

### 3a. Aggressive Target Clipping (5th/95th percentile)

- **Hypothesis**: Signal at extreme |y| is real in-sample but distribution-dependent. By clipping to 5th/95th, we force the model to focus on moderate returns where signal might be more stable.
- Current clipping is 1st/99th (very mild)
- Compare OOF R² and leaderboard R²

### 3b. Target Winsorization at 2nd/98th Percentile

- Intermediate between current (1st/99th) and aggressive (5th/95th)
- Helps understand the sensitivity curve

### 3c. Target Rank Regression

- **Hypothesis**: Train on rank(target) instead of raw target. This makes the loss equally sensitive at all target levels, preventing the model from over-indexing on extreme returns.
- After prediction, convert ranks back to values using the training CDF
- NOTE: Research suggests tree models may struggle with rank targets (constant predictions). Test carefully on subsample first.

## Phase 4: Loss Function & Regularization (Days 5-8)

### 4a. MAE Loss (`reg:absoluteerror`)

- **Hypothesis**: MAE is the most outlier-robust loss. With kurtosis=48, even Huber may give too much weight to extremes.
- XGB supports this natively

### 4b. Squared Error Loss (`reg:squarederror`)

- Baseline comparison — understand how much the choice of loss matters

### 4c. Stronger Regularization

- **Hypothesis**: Current model may still be too complex for the signal. Test:
  - `min_child_weight`: 1500 -> 3000, 5000
  - `reg_lambda`: 5 -> 15, 30
  - `colsample_bytree`: 0.55 -> 0.3
  - `subsample`: 0.75 -> 0.5
- These reduce v without changing the representation

### 4d. Feature Subsampling per Split

- `colsample_bylevel` and `colsample_bynode` — force the model to use diverse feature subsets within each tree, reducing reliance on any single unstable feature

## Phase 5: Model Diversity & Ensemble (Days 8-14)

### 5a. Ridge + XGB Ensemble

- **Hypothesis**: If Ridge and XGB make different errors, averaging reduces v while preserving c
- Weight the ensemble to minimize variance: w_ridge, w_xgb optimized on OOF
- Key test: do their errors have low correlation?

### 5b. Multi-Representation Ensemble

- Train XGB on raw features, RankGauss features, and quantile-uniform features separately
- Average predictions — each representation captures different aspects of the signal

### 5c. Bagging with Heavy Subsampling

- **Hypothesis**: Training many models on small random subsets (20-30% of rows + 50% of features) and averaging produces more diverse models whose errors cancel
- Train 50-100 shallow XGB models (depth 4, 500 rounds), average all predictions
- This is different from XGB's internal bagging — it creates truly independent models

### 5d. ElasticNet / LASSO

- L1 regularization for automatic feature selection
- May discover a small subset of features whose signal transfers

## Phase 6: Advanced Techniques (Days 12-17)

### 6a. Domain-Adversarial Feature Learning (if Phases 1-5 don't yield results)

- Train a neural network with adversarial head: main head predicts target, adversarial head predicts train/test membership
- Optimize to maximize target prediction while MINIMIZING train/test distinguishability
- Produces domain-invariant features

### 6b. Conditional Stability Analysis

- For each feature, measure whether the feature-target relationship (not just the marginal distribution) is stable
- Compute partial correlation of feature with target in different subsets of the data
- Select features where the partial correlation is stable

### 6c. Interaction Features

- Many of the 263 features are from the same family. Cross-family interactions might be more stable than raw features.
- Use feature importance to identify promising pairs

## Submission Strategy

- **Days 1-7**: 2 submissions/day for validation experiments (save 1-2 daily for unexpected findings)
- **Days 8-14**: 3 submissions/day for best candidates
- **Days 15-19**: 4-5 submissions/day for final optimization
- **Every submission**: Record alpha, leaderboard R², compute fitted c and v, update DIAGNOSTICS.md
- **Track a c-vs-v scatter plot**: Each model variant is a point. We want to move up (higher c) and left (lower v).

## Decision Framework

After each experiment, classify the result:

- **Signal transfer improved (c increased)**: The representation change helped. Double down on this direction.
- **Variance reduced (v decreased) but c similar**: The model is less harmful. May help in ensemble.
- **Both c and v changed proportionally**: No real improvement — the fundamental problem wasn't addressed.
- **OOF R² high but leaderboard worse**: Classic overfitting. The change made the model fit distribution-specific patterns harder.

## Key Files to Create/Modify

- [preprocessing.py](preprocessing.py): Add `rankgauss_transform()` function using `QuantileTransformer`
- [train.py](train.py): Support for multiple feature representations, loss functions, and model types
- [config.py](config.py): New configuration parameters for each experimental track
- [experiment.py](experiment.py): New script for running controlled experiments on 200K subsample (generalizing `ablation.py`)
- [predict.py](predict.py): Support for different model types and feature transforms at inference
- [DIAGNOSTICS.md](DIAGNOSTICS.md): Updated after every experiment with leaderboard results and c/v analysis

