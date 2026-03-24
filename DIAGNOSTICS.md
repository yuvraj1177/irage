# Diagnostics Ledger

Living document. Updated after every experiment. Numbers are evidence; conclusions are verdicts.

---

## 1. Data Characteristics

- **Train**: 661,574 rows, 447 original columns (ID, TARGET, Price, SO3_T, 112 base features, 333 lag-difference features)
- **Test**: 165,394 rows, 446 columns (no TARGET)
- **Target**: `100 * (Price[t+H] - Price[t]) / Price[t]` — heavy-tailed, kurtosis 48, mean ~0, std ~0.031
- **Data is shuffled**: no temporal order preserved; IDs are arbitrary post-shuffle indices
- **Feature families**: S01, S02, S03 prefixes; LagT1/T2/T3 variants; T01–T06 intra-family groups

## 2. Settled Hypotheses

### H1: IDs encode temporal order
- **Test**: KS-test across ID deciles, autocorrelation of target sorted by ID
- **Evidence**: No significant KS variation across deciles; zero autocorrelation
- **Verdict**: REJECTED. IDs are arbitrary.

### H2: SO3_T is an intra-day time proxy
- **Test**: Autocorrelation of SO3_T, correlation with other features, distribution analysis
- **Evidence**: SO3_T is highly correlated with S03_V06_W02 (r ≈ 1.0). Forms discrete bands, not continuous time.
- **Verdict**: REJECTED. SO3_T is essentially a duplicate of S03_V06_W02, not a time variable.

### H3: Adversarial AUC=1 means the model is threatened by distribution shift
- **Test**: Compared top-20 adversarial-important features vs top-20 predictive-important features
- **Evidence**: Overlap = 1/20. All top adversarial features (S03_A02_A04_D03_F04_U03, S02_F01_U01, etc.) have predictive importance = 0 because KS filtering already removed them.
- **Verdict**: PARTIALLY CONFIRMED. Distribution shift is real (AUC=1.0), but the features driving it are NOT the features the model uses. The KS stability filter mitigates the direct threat. However, the predictive features themselves are moderately unstable (mean KS=0.077 for top-50).

### H4: Signal concentrates in large |y| regimes
- **Test**: OOF Corr and R² by target magnitude quintile
- **Evidence**:
  - Small |y| (P0–P25): Corr=0.026, near-random
  - Medium-high |y| (P50–P75): Corr=0.124
  - Very large |y| (P90–P99): Corr=0.284
  - Sign accuracy: 52% small, 56% medium, 61% large
- **Verdict**: CONFIRMED. Signal is real but concentrated in large returns. Model is near-random for small moves.

### H5: Prediction calibration is correct
- **Test**: Binned predictions vs actual means (20 quantile bins)
- **Evidence**: Monotonically calibrated. Extreme predictions (P1, P99) correctly predict extreme outcomes (~±0.029). No collapse to mean.
- **Verdict**: CONFIRMED.

### H6: Model generalizes across the training distribution
- **Test**: OOF R² by adversarial weight tier
- **Evidence**:
  - Low-weight rows (non-test-like half): R² = **-0.004**, Corr=0.062, optimal alpha=0.41
  - High-weight rows (test-like half): R² = +0.078, Corr=0.296, optimal alpha=1.48
- **Verdict**: REJECTED. The model's predictions are harmful on data that doesn't resemble the test distribution. It has learned distribution-specific patterns.

### H7: Adversarial reweighting helps generalization
- **Test**: ESS analysis, R² by weight tier, ablation (Arm 1 vs 2)
- **Evidence**: ESS = 18.9% (extreme concentration). Ablation confirmed: removing adversarial weights improved R² 15x and flipped LW R² from -0.003 to +0.020.
- **Verdict**: REJECTED. Adversarial reweighting is catastrophically harmful. (Confirmed by ablation H8.)

### H8: Adversarial reweighting helps the model
- **Test**: Ablation Arm 1 (adv weights) vs Arm 2 (uniform weights), 200K subsample
- **Evidence**: R² +0.0015 → +0.022 (15x), LW R² -0.003 → +0.020, iterations 142 → 1995, fold std 0.010 → 0.003
- **Verdict**: REJECTED. Adversarial reweighting collapses ESS to 18.9%, causing early stopping and distribution-specific overfitting.

### H9: Shallower models are more robust
- **Test**: Ablation Arm 2 (depth 6) vs Arm 3 (depth 4), 200K subsample
- **Evidence**: R² drops 41%, LW R² drops 40% proportionally. HW/LW ratio stays ~1.2x for both.
- **Verdict**: REJECTED. Depth doesn't affect robustness — it only reduces capacity. The model is underfitting at lower depths.

### H10: Restricting to stable features improves robustness
- **Test**: Ablation Arm 2 (263 features) vs Arm 4 (133 stable features), 200K subsample
- **Evidence**: R² drops 55%. HW/LW ratio improves slightly (1.18x → 1.31x) but absolute performance much worse.
- **Verdict**: MIXED. Marginally better uniformity but far worse absolute performance. Moderate-KS features carry real signal.

### H11: Ultra-simple models avoid harm
- **Test**: Ablation Arms 5 (133 feat, depth 3) and 6 (50 feat, depth 2)
- **Evidence**: R²=+0.003 and R²=+0.000 respectively.
- **Verdict**: CONFIRMED as harmful. Extreme simplification kills signal entirely.

### H12: OOF signal transfers to test
- **Test**: 4 leaderboard submissions at different shrinkage alphas (see Section 7)
- **Evidence**: OOF Corr=0.398, R²=0.103. Leaderboard: fitted c=+0.000435 (signal is ~900x weaker on test). Theoretical max R²=+0.000006 at optimal α=0.015.
- **Verdict**: MOSTLY REJECTED. A trivially small positive signal exists (c>0), but it is completely overwhelmed by prediction variance. The model's learned patterns do NOT meaningfully transfer to the test distribution.

## 3. Feature Analysis

### Feature counts

**Original pipeline (V0, abandoned)**:
- Original features (after name-dedup): 297
- Ratio features (LagT2/LagT1, LagT3/LagT1): 210 — REMOVED (broken)
- Consistency features (sign agreement across lags): 105 — REMOVED (dead)
- Compression features (mean/std/slope of T01-T06 groups): 3
- Total: 615

**Current pipeline (V1)**:
- Original features (after name-dedup): ~420 (all non-ID/TARGET columns minus known duplicates)
- After correlation dedup (|r| > 0.95): **347** features
- No engineered features (all removed after ablation)

### Ratio features: BROKEN
- 201/210 have extreme outliers far beyond P1–P99 range
- Root cause: `eps = 1e-9` in denominator, but 99.86% of LagT1 values are < 0.001
- Example: S01_O02 ratio ranges [-220M, +334M], std = 547K
- Despite this, they contribute **25.1% of LGB importance** (1121/4461 total gain)
- They may be fitting noise rather than capturing signal
- Winsorization was applied BEFORE feature engineering, so extreme ratios were never cleaned

### Consistency features: DEAD
- 105 features, **0.1% of total importance** (4/4461 gain)
- 78 features have zero importance
- Verdict: Remove entirely.

### Compression features: MARGINAL
- 3 features (S03_V03_mean, S03_V03_std, S03_V03_slope), 1.9% importance
- std and slope are r=-0.99 correlated (near-duplicate)
- Verdict: Keep mean, drop std/slope.

### Near-duplicate pairs
- 51 feature pairs with |r| > 0.95 (computed on 30K sample)
- Many at |r| = 1.0: S03_V07_V06 lags vs S03_V04_T06 lags (negatives of each other)
- Ratio T2_T1 vs T3_T1 for same base: r > 0.99
- Verdict: Remove one from each pair (the one with lower variance).

### Importance vs stability tension
- Corr(predictive_importance, KS_stat) = **0.45**
- 38/50 top predictive features have KS > 0.05
- 44% of total model importance comes from features with KS >= 0.05
- 29% of importance from stable features (KS < 0.05)
- This is the core generalization risk: the most useful features are the most shifted.

## 4. Distribution Shift Analysis

- **Adversarial AUC**: 1.0 (train vs test perfectly separable)
- **Feature-level KS**: 299/445 features with KS > 0.05
- **Adversarial vs predictive overlap**: 1/20 in top features
- **The shift is real but mitigated by KS filtering**: features driving the adversarial classifier are not used by the model
- **Residual risk**: predictive features have moderate KS (0.05–0.14), meaning learned patterns may partially reverse on test
- **Price KS**: 0.057 (mild shift), Price mean: train 99.98, test 100.01

### Adversarial weight distribution
- Min: 0.125, Median: 0.264, P75: 0.838, P90: 2.386, Max: 13.975
- ESS: 124,975 (18.9% of 661K)
- Power damping options: w^0.3 → ESS 83.8%, w^0.5 → ESS 59.5%

## 5. Ablation Log

*(Updated after each experiment)*

### Old baseline (with adversarial weights, ratios, 3 models)
- **XGB**: Corr=0.188, R²=+0.035, pred_std=0.0055
- **LGB**: Corr=0.160, R²=+0.025, pred_std=0.0052
- **Ridge**: Corr=0.026, R²≈0 (dead)
- Low-weight R²: -0.004 (harmful on non-test-like rows)

### Final pipeline (full 661K, 3-seed x 5-fold XGB, no adv weights, deduped features)
- **Seed 42**: OOF RMSE=0.029606, Corr=0.390739
- **Seed 1042**: OOF RMSE=0.029598, Corr=0.391899
- **Seed 2042**: OOF RMSE=0.029600, Corr=0.391762
- **Multi-seed averaged OOF**: RMSE=0.029587, Corr=0.397822, **R²=0.1033**
- Training time: ~2h 47min (all 15 fold-seed combos)

### Submission variants generated
| File | Shrinkage α | pred_std | pred_abs_mean |
|------|------------|----------|---------------|
| submission_a01.csv | 0.1 | 0.000459 | 0.000331 |
| submission_a03.csv | 0.3 | 0.001377 | 0.000992 |
| submission_a05.csv | 0.5 | 0.002295 | 0.001653 |
| submission_a07.csv | 0.7 | 0.003213 | 0.002315 |
| submission_a10.csv / submission.csv | 1.0 | 0.004590 | 0.003307 |

Raw prediction stats: mean=0.000600, std=0.004590, range=[-0.046, 0.051]

## 7. Leaderboard Results

### Model V1: XGB depth-6, 347 deduped features, no adv weights, 3 seeds x 5 folds

| Submission | α | Leaderboard R² | Date |
|-----------|---|----------------|------|
| submission.csv | 1.0 | **-0.02880** | 2026-03-24 |
| submission_a05.csv | 0.5 | **-0.00683** | 2026-03-24 |
| submission_a03.csv | 0.3 | **-0.00226** | 2026-03-24 |
| submission_a01.csv | 0.1 | **-0.00021** | 2026-03-24 |

### Quadratic Signal Model (4-point fit)

R²(α) = 2αc − α²v, where c = Cov(pred,y)/Var(y), v = Var(pred)/Var(y)

Solving from α=0.1 and α=1.0 data points:
- **c = +0.000435** (predictions are VERY SLIGHTLY positively correlated with test target)
- **v = 0.02967** (prediction variance relative to target variance)
- **Optimal α = c/v = 0.015**
- **Max achievable R² = c²/v = +0.0000064** (essentially zero)

Verification against all 4 data points:

| α | Predicted R² | Observed R² | Error |
|---|-------------|-------------|-------|
| 0.1 | -0.000210 | -0.00021 | ~0 |
| 0.3 | -0.002409 | -0.00226 | 0.0001 |
| 0.5 | -0.006983 | -0.00683 | 0.0002 |
| 1.0 | -0.028800 | -0.02880 | ~0 |

The quadratic model fits all 4 points almost perfectly. This confirms the model is well-characterized.

**CORRECTION**: Earlier 1-point estimate (from α=0.5 alone) suggested c ≈ −0.00135 (anti-correlated). The 4-point fit reveals c is actually slightly POSITIVE (+0.000435). The predictions are not anti-correlated — they carry a tiny real signal that is completely overwhelmed by variance.

### Implications

1. **Signal transfer is ~900x weaker than in-sample**: OOF Corr=0.398 → test c=0.000435 (effective test Corr ≈ 0.01)
2. **The problem is variance, not direction**: c > 0 means the model IS pointing in the right direction, but v/2c ≈ 34, so noise overwhelms signal at any reasonable alpha
3. **Shrinkage cannot fix this**: Even at optimal α=0.015, max R²≈0. We need fundamentally higher c (more signal transfer) or lower v relative to c.
4. **To reach R²=+0.01**: Need c ≥ sqrt(0.01 × v) ≈ 0.017, which is ~40x the current c. This requires a fundamentally different approach, not incremental tuning.
5. **All competitors face similar issues**: Leaderboard shows negative R² across the board, confirming this is a systemic low-SNR + distribution shift problem.

### What must change

The model's OOF signal (Corr=0.40) comes from learning feature-target relationships in RAW feature space. These relationships partially reverse on test due to moderate feature distribution shift (KS 0.05–0.14 on predictive features). Potential paths to higher c:
- **Feature rank transformation** (RankGauss/quantile): makes model invariant to marginal distribution shifts
- **Linear models** (Ridge): lower v, may have better c/v ratio
- **Aggressive target clipping**: reduces model's focus on extreme events that may not transfer
- **Diverse ensembles**: reduce v through model diversity while preserving c

---

## 6. Ablation Results (200K subsample, 5-fold XGB, no ratios, no consistency, deduped)

All arms use mandatory preprocessing: remove 210 ratio features, remove 105 consistency features, remove 34 near-duplicate pairs. Base features: 263 (deduped originals).

### Results Table

| Arm | Features | Weights | Depth | OOF R² | OOF Corr | HW R² | LW R² | Opt α | R²@0.3 | Fold σ |
|-----|----------|---------|-------|--------|----------|-------|-------|-------|--------|--------|
| 1 baseline | 263 | adv | 6 | +0.0015 | 0.051 | +0.007 | **-0.003** | 0.61 | +0.002 | 0.010 |
| 2 no_weights | 263 | uniform | 6 | **+0.022** | **0.149** | **+0.024** | **+0.020** | 1.17 | +0.010 | 0.003 |
| 3 depth_4 | 263 | uniform | 4 | +0.013 | 0.114 | +0.014 | +0.012 | 1.11 | +0.006 | 0.003 |
| 4 stable_d6 | 133 | uniform | 6 | +0.010 | 0.100 | +0.011 | +0.009 | 0.87 | +0.006 | 0.005 |
| 5 stable_d3 | 133 | uniform | 3 | +0.003 | 0.059 | +0.004 | +0.003 | 0.90 | +0.002 | 0.005 |
| 6 minimal_d2 | 50 | uniform | 2 | +0.000 | 0.015 | +0.000 | +0.000 | 0.66 | +0.000 | 0.007 |

### Key Findings

See Settled Hypotheses H8–H11 for full verdicts. Summary:
- **H8**: Adversarial reweighting is catastrophically harmful (REJECTED)
- **H9**: Shallower models are NOT more robust — just weaker (REJECTED)
- **H10**: Stable-only features have slightly better HW/LW ratio but 55% worse absolute R² (MIXED)
- **H11**: Extreme simplification kills signal entirely (CONFIRMED as harmful)

### Overall Conclusion from Ablation

**Winner: Arm 2** (263 deduped features, NO adversarial weights, depth 6):
- Best overall R² (+0.022), best HW R² (+0.024), best LW R² (+0.020)
- Lowest fold std (0.003), opt alpha=1.17
- Primary pathology was adversarial reweighting, not model complexity or feature instability

**However**: This ablation winner (Arm 2) was trained on the full 661K dataset and scored **-0.02880 at α=1.0 on the leaderboard** (see Section 7). Strong OOF does not predict test performance. The ablation was necessary to fix adversarial weighting, but the fundamental problem — signal not transferring across distribution shift — remains unsolved.

---

*Last updated: 2026-03-24 — after 4 leaderboard submissions, 4-point quadratic model fitted, c corrected to +0.000435*
