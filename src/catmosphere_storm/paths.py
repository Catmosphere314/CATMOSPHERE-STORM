import os
from pathlib import Path

# .../repository/src/catmosphere_storm/paths.py
CHECKOUT_ROOT = Path(__file__).resolve().parents[2]

# Defaults to the existing repository layout on the laptop.
DATA_ROOT = Path(
    os.environ.get("CATMOSPHERE_DATA_ROOT", CHECKOUT_ROOT)
).expanduser().resolve()

INPUT_FILE = CHECKOUT_ROOT / "input.dat"
GEOGRAPHY_DIR = DATA_ROOT / "geography"
PARAMETERS_DIR = DATA_ROOT / "DATA" / "parameters"
FORECAST_DATA_DIR = DATA_ROOT / "forecast_data"