from pathlib import Path

# Project root
ROOT = Path(__file__).resolve().parent.parent
print(ROOT)

# Directories
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
FIG_DIR = REPORT_DIR / "figures"
SHAP_DIR = REPORT_DIR / "shap"
UNCERTAINTY_DIR = REPORT_DIR / "uncertainty"
LOG_DIR = ROOT / "logs"

Directory_list = [RAW_DIR, PROCESSED_DIR, MODEL_DIR, FIG_DIR, SHAP_DIR, UNCERTAINTY_DIR, LOG_DIR]

# Create all needed folders
for d in Directory_list:
    d.mkdir(parents=True, exist_ok=True)

# Data columns
TARGET = "log_concentration"
ORIGINAL_TARGET = "concentration"
EXCLUDE_FEATURES = ["exp", "concentration", "log_concentration", "run_type"]
MISSING_VALUES = [-999.0, -999, -9.0, -9]

# Training settings
CV_SPLITS = 5
TEST_SIZE = 0.2
RANDOM_SEED = 42
N_TRIALS = {"RandomForest": 20, "ExtraTrees": 20, "XGBoost": 30}

# Optuna search spaces for tree models
TREE_SEARCH_SPACE = {
    "n_estimators": (200, 800),
    "max_depth": (3, 20),
}
XGBOOST_SEARCH_SPACE = {
    "n_estimators": (300, 1500),
    "max_depth": (3, 10),
    "learning_rate": (0.01, 0.2),
    "subsample": (0.6, 1.0),
    "colsample_bytree": (0.6, 1.0),
}

def get_file_path(filename, subdir="raw"):
    """Quick helper to get full path for a file."""
    base = {
        "raw": RAW_DIR,
        "processed": PROCESSED_DIR,
        "models": MODEL_DIR,
        "reports": REPORT_DIR,
    }.get(subdir, ROOT / subdir)
    return base / filename