"""Feature engineering module.

Currently empty — all FE (ratio features, consistency features) was removed
after ablation showed they either hurt or add no value:
  - Ratio features: 201/210 numerically broken (extreme outliers from near-zero denominators)
  - Consistency features: 0.1% of total model importance (105 dead features)

See DIAGNOSTICS.md for evidence.
"""
