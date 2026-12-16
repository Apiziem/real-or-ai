import os
from pathlib import Path
from dotenv import load_dotenv
load_dotenv()
ROOT = Path(__file__).parent
MODEL_ID = "aaronkantrowitz/ai-image-detection"
MODEL_REVISION = "a6661e07d38f1a097bba07ca9415538819278f09"
MODEL_DEVICE = os.getenv("MODEL_DEVICE", "auto")
MODEL_PATH = os.getenv("MODEL_PATH")
LOW, HIGH = float(os.getenv("LOW_THRESHOLD", ".3")), float(os.getenv("HIGH_THRESHOLD", ".7"))
FILE_LIMIT = int(os.getenv("FILE_LIMIT", 20 * 1024**2))
PIXEL_LIMIT = int(os.getenv("PIXEL_LIMIT", 40_000_000))
BATCH_LIMIT = int(os.getenv("BATCH_LIMIT", 150))
BATCH_BYTES = int(os.getenv("BATCH_BYTES", 250 * 1024**2))
DB = os.getenv("DATABASE", str(ROOT / "instance" / "realai.sqlite3"))
if not 0 <= LOW < HIGH <= 1:
    raise ValueError("Invalid thresholds")
