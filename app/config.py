"""Application configuration and telecom package catalog."""

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "telecom_data_top10.csv"
SEED_DATA_PATH = BASE_DIR / "data" / "seed_customers.json"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "xgb_upsell_model.joblib"
METADATA_PATH = ARTIFACTS_DIR / "metadata.json"


def resolve_db_path() -> Path:
    """Resolve runtime SQLite path from DB_PATH env var, defaulting to artifacts/customers.db."""
    env_db_path = os.getenv("DB_PATH", "").strip()
    if not env_db_path:
        return ARTIFACTS_DIR / "customers.db"
    candidate = Path(env_db_path)
    return candidate if candidate.is_absolute() else (BASE_DIR / candidate)


DB_PATH = resolve_db_path()
SQLITE_TIMEOUT_SECONDS = float(os.getenv("SQLITE_TIMEOUT_SECONDS", "30.0"))

# Runtime environment, security, CORS, logging & performance settings
APP_ENV = os.getenv("APP_ENV", "development").strip().lower()
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").strip().upper()

DEFAULT_DEV_ORIGINS = [
    "http://localhost:3000",
    "http://localhost:5173",
    "http://localhost:8000",
    "http://127.0.0.1:3000",
    "http://127.0.0.1:5173",
    "http://127.0.0.1:8000",
]


def get_allowed_origins() -> list[str]:
    """Parse ALLOWED_ORIGINS from env; defaults to local FE origins in development."""
    raw = os.getenv("ALLOWED_ORIGINS", "").strip()
    if not raw:
        return DEFAULT_DEV_ORIGINS if APP_ENV != "production" else []
    origins = [origin.strip().rstrip("/") for origin in raw.split(",") if origin.strip()]
    return [o for o in origins if o != "*"]


def get_api_key() -> str:
    """Read API_KEY from environment (never hardcoded in source)."""
    return os.getenv("API_KEY", "").strip()


RATE_LIMIT = os.getenv("RATE_LIMIT", "60/minute").strip()
TRANSACTION_RATE_LIMIT = os.getenv("TRANSACTION_RATE_LIMIT", "20/minute").strip()
MAX_CONCURRENT_INFERENCE = max(1, int(os.getenv("MAX_CONCURRENT_INFERENCE", "2")))
XGBOOST_NTHREAD = max(1, int(os.getenv("XGBOOST_NTHREAD", "2")))

# Package catalog aligned with telecom_data_top10.csv (price verified from balance_to_price)
PACKAGE_CATALOG = {
    "DATA5": {
        "code": "DATA5",
        "name": "Gói DATA5",
        "price_vnd": 50_000,
        "data_gb": 5,
        "requires_5g": False,
        "is_active": True,
        "description": "5GB/tháng, phù hợp nhu cầu lướt web, nhắn tin cơ bản.",
    },
    "DATA10": {
        "code": "DATA10",
        "name": "Gói DATA10",
        "price_vnd": 100_000,
        "data_gb": 10,
        "requires_5g": False,
        "is_active": True,
        "description": "10GB/tháng, phù hợp xem video ngắn và làm việc di động.",
    },
    "DATA20": {
        "code": "DATA20",
        "name": "Gói DATA20",
        "price_vnd": 150_000,
        "data_gb": 20,
        "requires_5g": False,
        "is_active": True,
        "description": "20GB/tháng tốc độ cao, thoải mái xem phim và họp trực tuyến.",
    },
    "DATA30": {
        "code": "DATA30",
        "name": "Gói DATA30",
        "price_vnd": 180_000,
        "data_gb": 30,
        "requires_5g": False,
        "is_active": True,
        "description": "30GB/tháng thế hệ mới, tối ưu chi phí cho người dùng data ổn định.",
    },
    "DATA50": {
        "code": "DATA50",
        "name": "Gói DATA50",
        "price_vnd": 250_000,
        "data_gb": 50,
        "requires_5g": False,
        "is_active": True,
        "description": "50GB/tháng dung lượng lớn cho người dùng data thường xuyên.",
    },
    "DATA100": {
        "code": "DATA100",
        "name": "Gói DATA100 5G",
        "price_vnd": 400_000,
        "data_gb": 100,
        "requires_5g": True,
        "is_active": True,
        "description": "100GB/tháng tốc độ siêu cao 5G, không lo gián đoạn.",
    },
}

# Ordinal encoding map matched to the trained xgb_upsell_model.joblib (DO NOT change)
PACKAGE_ORDER = {
    "DATA5": 1,
    "DATA10": 2,
    "DATA20": 3,
    "DATA30": 4,
    "DATA50": 5,
    "DATA100": 6,
}

# Business tier hierarchy for Rule 5 (tier_jump): preserves core 5-package spacing (1..5)
# while placing intermediate DATA30 at 3.5 so DATA10 -> DATA50 remains a 2-tier jump.
BUSINESS_TIER_ORDER = {
    "DATA5": 1.0,
    "DATA10": 2.0,
    "DATA20": 3.0,
    "DATA30": 3.5,
    "DATA50": 4.0,
    "DATA100": 5.0,
}
