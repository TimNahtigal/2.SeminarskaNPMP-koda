"""Where the data is. The DREAM data is not part of this repository."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("GRN_DATA", ROOT / "data"))
DREAM4_DIR = DATA_DIR / "DREAM4"
DREAM3_DIR = DATA_DIR / "DREAM3"
