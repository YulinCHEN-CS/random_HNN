#!/usr/bin/env python3
"""
Optimizer ablation for oracle rewire sweep (Adam/SGD/LBFGS by default).
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import pandas as pd

from run_oracle_rewire_sweep import BASE_SETTINGS, run_pipeline


def _parse_list(arg: str, cast=float) -> list:
    return [cast(x.strip()) for x in arg.split(",") if x.strip()]


def _parse_optimizers(arg: str) -> List[str]:
    return [opt.strip() for opt in arg.split(",") if opt.strip()]


def _save_df(df: pd.DataFrame, out_dir: Path, name: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_pickle(out_dir / f"{name}.pkl")


def _attach_optimizer(df: pd.DataFrame, optimizer: str) -> pd.DataFrame:
    if df.empty:
        return df
    df = df.copy()
    df["optimizer"] = optimizer
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Optimizer ablation for oracle rewire sweep.")
    parser.add_argument(
        "--output-dir",
        type=str,
        default="run_optimizer_ablation_oracle_rewire",
        help="Base output directory (timestamp suffix added).",
    )
    parser.add_argument(
        "--optimizers",
        type=str,
        default="SGD,Adagrad,RMSprop,LGFBS",
        help="Comma-separated optimizer names.",
    )
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--seeds", type=str, default=None, help="Comma-separated seed list")
    parser.add_argument("--tpr-grid", type=str, default=None, help="Comma-separated TPR grid values")
    parser.add_argument(
        "--overparam-fpr-grid",
        type=str,
        default=None,
        help="Comma-separated FPR grid values for overparam baselines",
    )
    parser.add_argument("--no-predictions", action="store_true", help="Skip storing per-sample predictions")
    args = parser.parse_args()

    settings: Dict[str, object] = dict(BASE_SETTINGS)
    if args.device is not None:
        settings["DEVICE"] = args.device
    if args.seeds:
        settings["SEEDS"] = _parse_list(args.seeds, cast=int)
    if args.tpr_grid:
        settings["TPR_GRID"] = _parse_list(args.tpr_grid, cast=float)
    if args.overparam_fpr_grid:
        settings["OVERPARAM_FPR_GRID"] = _parse_list(args.overparam_fpr_grid, cast=float)

    optimizers = _parse_optimizers(args.optimizers)

    output_dir = Path(args.output_dir).resolve()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = output_dir.parent / f"{output_dir.name}_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)

    for optimizer in optimizers:
        optimizer_settings = dict(settings, OPTIMIZER=optimizer)
        optimizer_dir = output_dir / f"optimizer_{optimizer.lower()}"
        optimizer_dir.mkdir(parents=True, exist_ok=True)

        results_df, learning_df, structure_df, preds_df = run_pipeline(
            optimizer_settings,
            output_dir=optimizer_dir,
            collect_predictions=not args.no_predictions,
        )

        results_df = _attach_optimizer(results_df, optimizer)
        learning_df = _attach_optimizer(learning_df, optimizer)
        structure_df = _attach_optimizer(structure_df, optimizer)
        preds_df = _attach_optimizer(preds_df, optimizer)

        _save_df(results_df, optimizer_dir, "results_df")
        _save_df(learning_df, optimizer_dir, "learning_df")
        _save_df(structure_df, optimizer_dir, "structure_df")
        if not preds_df.empty:
            preds_df.to_csv(optimizer_dir / "predictions.csv.gz", index=False, compression="gzip")

        results_df.to_csv(optimizer_dir / "results_df.csv", index=False)
        structure_df.to_csv(optimizer_dir / "structure_df.csv", index=False)
        (optimizer_dir / "settings.json").write_text(json.dumps(optimizer_settings, indent=2))

    print(f"Saved optimizer ablation results to: {output_dir}")


if __name__ == "__main__":
    main()
