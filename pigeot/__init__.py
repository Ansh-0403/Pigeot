"""PIGEOT: fusing visual and text clues for global image geolocation."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# Override with PIGEOT_DATA / PIGEOT_OUTPUTS, e.g. to keep data on another drive.
DATA = Path(os.environ.get("PIGEOT_DATA", ROOT / "data"))
OUTPUTS = Path(os.environ.get("PIGEOT_OUTPUTS", ROOT / "outputs"))
