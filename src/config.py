import os
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data", "MPLADS_dataset", "lok sabha")
ARTIFACTS_DIR = os.path.join(PROJECT_ROOT, "artifacts")
MODELS_DIR = os.path.join(ARTIFACTS_DIR, "models")
METRICS_DIR = os.path.join(ARTIFACTS_DIR, "metrics")

DATASET_CUTOFF_STR = "2026-11-08"
DATASET_CUTOFF_DATE = pd.Timestamp(DATASET_CUTOFF_STR)
ONE_YEAR_CUTOFF_DATE = DATASET_CUTOFF_DATE - pd.Timedelta(days=365)  # 2025-11-08

# MPLADS Guidelines 2023 Compliance Constants
SANCTION_TIMELINE_DAYS = 45
SANCTION_MAX_DAYS = 75
COMPLETION_TIMELINE_DAYS = 365
TRUST_SOCIETY_FY_LIMIT = 5_000_000  # Rs. 50 Lakh per FY per MP
CLUSTERING_THRESHOLDS = [20_000, 100_000, 500_000, 1_000_000, 2_500_000, 5_000_000]

RANDOM_STATE = 42


def ensure_dirs() -> None:
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(METRICS_DIR, exist_ok=True)
