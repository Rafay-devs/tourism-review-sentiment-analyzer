"""Central settings for the whole project. Every other file imports from here."""
from pathlib import Path

SEED = 42
ROOT = Path(__file__).resolve().parent.parent

# ---- data files ----
RAW_CSV = ROOT / "data" / "raw" / "tripadvisor_hotel_reviews.csv"
PROCESSED_DIR = ROOT / "data" / "processed"
CLEAN_CSV = PROCESSED_DIR / "cleaned_reviews.csv"
DEV_CSV = PROCESSED_DIR / "dev.csv"            # 80% - used for EDA, training, CV
TEST_CSV = PROCESSED_DIR / "test_locked.csv"   # 20% - touched only once, in final_test.py

# ---- model and results ----
MODELS_DIR = ROOT / "models"
MODEL_PATH = MODELS_DIR / "best_model.joblib"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
CLEANING_LOG_CSV = RESULTS_DIR / "cleaning_log.csv"
CV_RESULTS_CSV = RESULTS_DIR / "cv_results.csv"
FINAL_METRICS_JSON = RESULTS_DIR / "final_test_metrics.json"
SELECTION_RECORD = ROOT / "selection_record.md"

for folder in (PROCESSED_DIR, MODELS_DIR, RESULTS_DIR, FIGURES_DIR):
    folder.mkdir(parents=True, exist_ok=True)

# ---- experiment settings ----
LABELS = ["Negative", "Neutral", "Positive"]
TEST_SIZE = 0.2
MAX_FEATURES = 5000
CV_FOLDS = 5
TARGET_MACRO_F1 = 0.75
