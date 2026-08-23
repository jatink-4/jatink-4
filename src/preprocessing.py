"""
Shared, model-agnostic preprocessing steps used before feature
engineering. Read top to bottom - order matters:

  1. drop_low_variance_sensors  - some CMAPSS sensors are ~constant for a
     given subset and carry no signal; they just add noise/dimensionality
     if kept.
  2. apply_rul_cap               - clip RUL at a fixed ceiling (see
     config.py for why).
  3. split_units_train_val       - split by unit_number, not by row.
     Splitting by row would put cycles from the same engine in both
     train and val, which massively inflates validation performance
     (the model "cheats" via near-duplicate neighboring cycles).
  4. fit_scaler / apply_scaler   - StandardScaler fit ONLY on train data.
     Fitting on test (or train+test combined) leaks information about
     the test distribution into preprocessing - a classic and easy
     mistake.
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.config import RANDOM_SEED, RUL_CAP, SENSOR_COLUMNS, SETTING_COLUMNS, VAL_UNIT_FRACTION

FEATURE_COLUMNS = SETTING_COLUMNS + SENSOR_COLUMNS


def drop_low_variance_sensors(
    train_df: pd.DataFrame, threshold: float = 1e-5
) -> list[str]:
    """
    Return sensor columns whose variance (computed on TRAIN data) is
    below `threshold` - i.e. sensors that are effectively constant for
    this subset and should be dropped from all splits.
    """
    variances = train_df[SENSOR_COLUMNS].var()
    low_var = variances[variances < threshold].index.tolist()
    return low_var


def get_feature_columns(dropped_sensors: list[str]) -> list[str]:
    """Feature columns to actually use, after dropping low-variance sensors."""
    return [c for c in FEATURE_COLUMNS if c not in dropped_sensors]


def apply_rul_cap(df: pd.DataFrame, cap: int = RUL_CAP) -> pd.DataFrame:
    """Clip the RUL column at `cap` (see config.py for why)."""
    out = df.copy()
    out["RUL"] = out["RUL"].clip(upper=cap)
    return out


def split_units_train_val(
    train_df: pd.DataFrame,
    val_fraction: float = VAL_UNIT_FRACTION,
    seed: int = RANDOM_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split TRAIN data into train/val by unit_number, so entire engines
    (all their cycles) go to one side or the other.
    """
    units = train_df["unit_number"].unique()
    train_units, val_units = train_test_split(
        units, test_size=val_fraction, random_state=seed
    )
    train_split = train_df[train_df["unit_number"].isin(train_units)].reset_index(drop=True)
    val_split = train_df[train_df["unit_number"].isin(val_units)].reset_index(drop=True)
    return train_split, val_split


def fit_scaler(train_df: pd.DataFrame, feature_columns: list[str]) -> StandardScaler:
    """Fit a StandardScaler on TRAIN rows only."""
    scaler = StandardScaler()
    scaler.fit(train_df[feature_columns].values)
    return scaler


def apply_scaler(
    df: pd.DataFrame, feature_columns: list[str], scaler: StandardScaler
) -> pd.DataFrame:
    """Apply an already-fit scaler to any split (train, val, or test)."""
    out = df.copy()
    out[feature_columns] = scaler.transform(out[feature_columns].values)
    return out