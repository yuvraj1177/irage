# Irage — Short-horizon return prediction (baseline)

Private baseline for the i-Rage / Kaggle short-horizon return forecasting task: preprocessing, XGBoost training, diagnostics, and experiment tooling.

## Quick start

1. Place competition files under `data/` (see below).
2. Install: `pip install -r requirements.txt`
3. Train: `python3 -u train.py`
4. Predict: `python3 -u predict.py`

## Data

Download from Kaggle into `data/`:

- `train-001.parquet`
- `test.parquet`
- `sample_submission.csv`

(These files are gitignored; the repo keeps code and documentation only.)

## Documentation

- **[CONTEXT.md](CONTEXT.md)** — onboarding for developers and AI assistants (architecture, what's tried, equations).
- **[DIAGNOSTICS.md](DIAGNOSTICS.md)** — experiment log and settled hypotheses.

## License

Competition data remains subject to Kaggle / host terms. Code in this repository is provided as-is for the team’s use.
