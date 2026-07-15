import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


class Config:
    SECRET_KEY = os.environ.get("SECRET_KEY", "churn-portal-secret-key-2024-change-in-prod")
    SQLALCHEMY_TRACK_MODIFICATIONS = False
    DATABASE_DIR = BASE_DIR / "database"
    MODEL_DIR = BASE_DIR / "models"
    DATA_DIR = BASE_DIR / "data"

    # Ensure directories exist
    DATABASE_DIR.mkdir(exist_ok=True)
    MODEL_DIR.mkdir(exist_ok=True)
    DATA_DIR.mkdir(exist_ok=True)

    SQLALCHEMY_DATABASE_URI = f"sqlite:///{DATABASE_DIR / 'churn.db'}"

    # Pagination
    PREDICTIONS_PER_PAGE = 15


class DevelopmentConfig(Config):
    DEBUG = True


class ProductionConfig(Config):
    DEBUG = False


config = {
    "development": DevelopmentConfig,
    "production": ProductionConfig,
    "default": DevelopmentConfig,
}
