import os
from pathlib import Path

# Base paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
LOGS_DIR = BASE_DIR / "logs"

# Create directories if they don't exist
os.makedirs(DATA_DIR / "raw", exist_ok=True)
os.makedirs(DATA_DIR / "processed", exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(LOGS_DIR, exist_ok=True)

# Model settings
MODEL_PATH = os.getenv("MODEL_PATH", str(MODELS_DIR / "sentiment_model"))
DEFAULT_MODEL = "distilbert-base-uncased"
MAX_SEQUENCE_LENGTH = 512

# API settings
API_TITLE = "Sentiment Analysis API"
API_DESCRIPTION = "API for sentiment analysis with adversarial defense"
API_VERSION = "1.0.0"
HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", 8000))

# Security settings
ADVERSARIAL_EPSILON = 0.01  # Perturbation size for adversarial examples

# Monitoring settings
CONFIDENCE_THRESHOLD = 0.7  # Alert threshold for low confidence predictions