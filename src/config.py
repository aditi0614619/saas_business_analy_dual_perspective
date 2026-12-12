"""Central path and configuration constants for the Business Analytics project."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
SQLITE_DB_PATH = PROCESSED_DATA_DIR / "business_analytics.db"

SQL_DIR = PROJECT_ROOT / "sql"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

RANDOM_SEED = 42
ANALYSIS_START_MONTH = "2024-01"
ANALYSIS_END_MONTH = "2025-12"
