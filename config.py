"""Central configuration and filesystem paths for HealthTrack AI."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
INSTANCE_DIR = BASE_DIR / "instance"

CONDITIONS_PATH = DATA_DIR / "conditions.json"
DATASET_PATH = DATA_DIR / "mock_symptom_dataset.csv"
MODEL_PATH = MODELS_DIR / "symptom_model.joblib"
METRICS_PATH = MODELS_DIR / "metrics.json"
DATABASE_PATH = INSTANCE_DIR / "healthtrack.sqlite3"

# Input limits (defence against oversized / abusive payloads)
MAX_SYMPTOMS = 20
MAX_SYMPTOM_LENGTH = 60
MAX_REQUEST_BYTES = 16 * 1024

# Number of conditions returned per prediction (requirement: at least 3)
TOP_K = 5

RANDOM_SEED = 42
