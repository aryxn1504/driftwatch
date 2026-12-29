import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("DRIFTWATCH_DATA_DIR", BASE_DIR / "data"))
DB_PATH = Path(os.getenv("DRIFTWATCH_DB_PATH", DATA_DIR / "driftwatch.db"))
FRONTEND_PATH = BASE_DIR / "frontend" / "index.html"

FEATURE_NAMES = [
    "income_k",
    "debt_ratio",
    "credit_score",
    "loan_amount_k",
    "delinquencies",
    "utilization_rate",
]

PSI_WARN = float(os.getenv("DRIFTWATCH_PSI_WARN", "0.10"))
PSI_CRIT = float(os.getenv("DRIFTWATCH_PSI_CRIT", "0.25"))
KS_ALPHA = float(os.getenv("DRIFTWATCH_KS_ALPHA", "0.01"))
JS_WARN = float(os.getenv("DRIFTWATCH_JS_WARN", "0.12"))
