"""
Central config for the CMAPSS predictive-maintenance project.

Keeping paths, column names, and constants in one place means every
other module (loader, preprocessing, models, eval) imports from here
instead of re-defining the schema — one source of truth.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

# ---------------------------------------------------------------------------
# CMAPSS schema
# ---------------------------------------------------------------------------
# The raw .txt files are space-separated with NO header row. Column order
# is fixed by NASA's format spec: unit id, time cycle, 3 op settings,
# 21 sensor measurements.

N_SETTINGS = 3
N_SENSORS = 21

INDEX_COLUMNS = ["unit_number", "time_cycles"]
SETTING_COLUMNS = [f"setting_{i}" for i in range(1, N_SETTINGS + 1)]
SENSOR_COLUMNS = [f"sensor_{i}" for i in range(1, N_SENSORS + 1)]

ALL_COLUMNS = INDEX_COLUMNS + SETTING_COLUMNS + SENSOR_COLUMNS

# Valid dataset subsets. They differ in operating conditions / fault modes:
#   FD001: 1 operating condition,  1 fault mode   (easiest, start here)
#   FD002: 6 operating conditions, 1 fault mode
#   FD003: 1 operating condition,  2 fault modes
#   FD004: 6 operating conditions, 2 fault modes  (hardest)
VALID_SUBSETS = ["FD001", "FD002", "FD003", "FD004"]

# CMAPSS convention (Heimes 2008 and most published work): cap RUL at a
# fixed ceiling rather than letting it grow unbounded early in an engine's
# life. Degradation is roughly negligible early on and only becomes
# informative near failure, so beyond RUL_CAP cycles-to-failure the label
# is just clipped to RUL_CAP. Makes the regression target far easier to
# learn without losing the signal that actually matters (the run-up to
# failure).
RUL_CAP = 125

# Tabular feature engineering (Phase 2)
ROLLING_WINDOW = 10        # trailing cycles used for rolling mean/std/slope
FAILURE_HORIZON = 30       # RUL <= this -> "failure imminent" = 1 (classification target)


# Fraction of TRAIN units (not rows!) held out as a validation set. Split
# by unit_number so no engine's cycles leak across train/val.
VAL_UNIT_FRACTION = 0.2

RANDOM_SEED = 42