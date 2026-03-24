import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")

TRAIN_PATH = os.path.join(DATA_DIR, "train-001.parquet")
TEST_PATH = os.path.join(DATA_DIR, "test.parquet")
SAMPLE_SUB_PATH = os.path.join(DATA_DIR, "sample_submission.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")

N_FOLDS = 5
RANDOM_SEED = 42
N_SEEDS = 3

# ---------- Feature taxonomy ----------
ID_COL = "ID"
TARGET_COL = "TARGET"

DUPLICATE_DROP_BASE = [
    "S03_V06_V15_V01",
    "S01_O01_A01",
    "S01_O02_A01",
    "S02_O01_A01",
    "S02_O02_A01",
    "S03_A07_V18_V12",
]

# ---------- Preprocessing ----------
WINSOR_LOWER = 0.01
WINSOR_UPPER = 0.99
TARGET_CLIP_LOWER = 0.01
TARGET_CLIP_UPPER = 0.99

CORR_DEDUP_THRESHOLD = 0.95

# ---------- Feature stability thresholds ----------
KS_STABLE = 0.05
KS_MODERATE = 0.15

# ---------- XGBoost ----------
XGB_PARAMS = {
    "objective": "reg:pseudohubererror",
    "eval_metric": "rmse",
    "max_depth": 6,
    "min_child_weight": 1500,
    "learning_rate": 0.02,
    "subsample": 0.75,
    "colsample_bytree": 0.55,
    "reg_alpha": 0.5,
    "reg_lambda": 5.0,
    "tree_method": "hist",
    "verbosity": 0,
}
XGB_ROUNDS = 4000
XGB_EARLY_STOP = 200

# ---------- Post-processing ----------
SHRINKAGE_ALPHA = 1.0
PRED_CLIP_LO = -1.3
PRED_CLIP_HI = 1.35
