# config.py
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
# FIX: Changed from keras_models.h5 to keras_model.h5 to match your file name
MODEL_PATH = BASE_DIR / "models" / "keras_model.h5"
LABELS_PATH = BASE_DIR / "models" / "labels.txt"

APP_TITLE = "Magic Gesture Recognizer"
APP_ICON = "🖐️"
CAMERA_HELP = "Show one clear hand sign, then click Take Photo."
