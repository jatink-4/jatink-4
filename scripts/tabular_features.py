"""
Runs the Phase 2 tabular feature engineering pipeline and saves the
resulting feature tables to data/processed/<subset>/tabular/, ready for
Phase 3 (XGBoost/LightGBM).

Usage:
    python -m scripts.build_tabular_features --subset FD001
"""

import argparse

import joblib

from src.config import DATA_PROCESSED_DIR
from src.data_loader import load_cmapss
from src.feature_engineering import build_tabular_dataset, last_cycle_per_unit


def main(subset: str) -> None:
    train_df, test_df, test_rul_df = load_cmapss(subset)
    result = build_tabular_dataset(train_df, test_df)

    out_dir = DATA_PROCESSED_DIR / subset / "tabular"
    out_dir.mkdir(parents=True, exist_ok=True)

    result["train_df"].to_parquet(out_dir / "train.parquet", index=False)
    result["val_df"].to_parquet(out_dir / "val.parquet", index=False)
    result["test_df"].to_parquet(out_dir / "test.parquet", index=False)

    # Convenience: the exact rows to evaluate against, joined with the
    # ground-truth RUL - saves every downstream script from having to
    # redo this join.
    test_last = last_cycle_per_unit(result["test_df"])
    test_eval = test_last.merge(test_rul_df, on="unit_number", how="left")
    test_eval.to_parquet(out_dir / "test_eval.parquet", index=False)

    joblib.dump(result["scaler"], out_dir / "scaler.pkl")
    joblib.dump(
        {"dropped_sensors": result["dropped_sensors"], "feature_columns": result["feature_columns"]},
        out_dir / "feature_meta.pkl",
    )

    print(f"Saved tabular features for {subset} to {out_dir}")
    print(f"  train: {result['train_df'].shape}  val: {result['val_df'].shape}  test: {result['test_df'].shape}")
    print(f"  test_eval (one row per test unit + true RUL): {test_eval.shape}")
    print(f"  {len(result['feature_columns'])} feature columns, dropped sensors: {result['dropped_sensors']}")
    print(f"  failure_imminent balance (train): {result['train_df']['failure_imminent'].value_counts().to_dict()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--subset", required=True, choices=["FD001", "FD002", "FD003", "FD004"])
    args = parser.parse_args()
    main(args.subset)