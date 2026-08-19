"""
Loads and labels the raw CMAPSS text files.

CMAPSS quirk worth understanding before you use this:

"""

from pathlib import Path
from typing import Literal

import pandas as pd

from src.config import ALL_COLUMNS, DATA_RAW_DIR, VALID_SUBSETS

Split = Literal["train", "test"]


def _check_subset(subset: str) -> None:
    if subset not in VALID_SUBSETS:
        raise ValueError(f"subset must be one of {VALID_SUBSETS}, got {subset!r}")


def load_subset(subset: str, split: Split, data_dir: Path = DATA_RAW_DIR) -> pd.DataFrame:
    """
    Load a single raw CMAPSS file (train or test) into a named DataFrame.

    Parameters
    ----------
    subset: one of "FD001".."FD004"
    split: "train" or "test"
    data_dir: directory containing the raw .txt files

    Returns
    -------
    DataFrame with columns: unit_number, time_cycles, setting_1..3,
    sensor_1..21
    """
    _check_subset(subset)
    if split not in ("train", "test"):
        raise ValueError(f"split must be 'train' or 'test', got {split!r}")

    file_path = Path(data_dir) / f"{split}_{subset}.txt"
    if not file_path.exists():
        raise FileNotFoundError(
            f"Couldn't find {file_path}. Did you download the CMAPSS dataset "
            f"and place the raw .txt files in {data_dir}? See README.md."
        )

    # Files are whitespace-separated, no header, and have two trailing
    # columns of NaNs from a trailing separator in NASA's original export.
    df = pd.read_csv(file_path, sep=r"\s+", header=None)
    df = df.iloc[:, : len(ALL_COLUMNS)]  # drop the trailing NaN columns
    df.columns = ALL_COLUMNS

    df["unit_number"] = df["unit_number"].astype(int)
    df["time_cycles"] = df["time_cycles"].astype(int)

    return df


def add_rul_labels(train_df: pd.DataFrame) -> pd.DataFrame:
    """
    Add a RUL column to a TRAIN split DataFrame.

    Since train engines run to failure, RUL at each row is:
        (max cycle observed for that unit) - (current cycle)
    which counts down to 0 at the failure point.
    """
    df = train_df.copy()
    max_cycles = df.groupby("unit_number")["time_cycles"].transform("max")
    df["RUL"] = max_cycles - df["time_cycles"]
    return df


def load_test_rul(subset: str, data_dir: Path = DATA_RAW_DIR) -> pd.DataFrame:
    """
    Load the true RUL-at-cutoff values for the test split.

    RUL_FD00x.txt has one integer per line, in the same unit order as
    the test file (units are 1-indexed and sequential).
    """
    _check_subset(subset)
    file_path = Path(data_dir) / f"RUL_{subset}.txt"
    if not file_path.exists():
        raise FileNotFoundError(
            f"Couldn't find {file_path}. See README.md for dataset setup."
        )

    rul = pd.read_csv(file_path, sep=r"\s+", header=None, names=["RUL"])
    rul["unit_number"] = rul.index + 1  # 1-indexed, matches test file's unit ids
    return rul[["unit_number", "RUL"]]


def load_cmapss(
    subset: str, data_dir: Path = DATA_RAW_DIR
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Convenience wrapper: load train (with RUL), test, and test RUL labels
    for a given CMAPSS subset in one call.

    Returns
    -------
    (train_df, test_df, test_rul_df)
    """
    train_df = add_rul_labels(load_subset(subset, "train", data_dir))
    test_df = load_subset(subset, "test", data_dir)
    test_rul_df = load_test_rul(subset, data_dir)
    return train_df, test_df, test_rul_df


if __name__ == "__main__":
    # Quick manual smoke test: python -m src.data_loader
    train_df, test_df, test_rul_df = load_cmapss("FD001")
    print("train:", train_df.shape)
    print("test:", test_df.shape)
    print("test_rul:", test_rul_df.shape)
    print(train_df.head())
    print(train_df.groupby("unit_number")["RUL"].max().describe())