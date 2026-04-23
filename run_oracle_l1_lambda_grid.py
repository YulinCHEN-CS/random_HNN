#!/usr/bin/env python3
"""Sweep MLP_L1_LAMBDA for Oracle + L1-MLP models only."""
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
from typing import List

import pandas as pd
import torch

from run_oracle_rewire_sweep import BASE_SETTINGS, run_pipeline


def _parse_list(arg: str, cast=float) -> list:
    return [cast(x.strip()) for x in arg.split(",") if x.strip()]


def _format_lambda(value: float) -> str:
    s = f"{float(value):.12g}".replace("+", "")
    return s.replace("-", "m").replace(".", "p")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Oracle + L1-MLP lambda grid sweep. "
            "Runs only oracle and L1 MLP variants while sweeping MLP_L1_LAMBDA."
        )
    )
    parser.add_argument("--output-dir", type=str, default="run_oracle_l1_lambda_grid")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--seeds", type=str, default=None, help="Comma-separated seed list")
    parser.add_argument(
        "--mlp-l1-grid",
        type=str,
        default="0.0,1e-5,1e-4,1e-3,1e-2,0.1,1",
        help="Comma-separated L1 lambda values",
    )
    parser.add_argument(
        "--exclude-plain-mlp-l1",
        action="store_true",
        help="Exclude matched_plain_mlp_l1 (keep only matched_mlp_l1 + oracle)",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Override EPOCHS for all models")
    parser.add_argument("--patience", type=int, default=None, help="Override PATIENCE")
    parser.add_argument("--no-predictions", action="store_true", help="Skip storing per-sample predictions")
    return parser


def main() -> None:
    args = _build_parser().parse_args()

    lambda_grid: List[float] = _parse_list(args.mlp_l1_grid, cast=float)
    if not lambda_grid:
        raise ValueError("--mlp-l1-grid is empty after parsing.")

    settings_base = dict(BASE_SETTINGS)
    if args.device is not None:
        settings_base["DEVICE"] = args.device
    if args.seeds:
        settings_base["SEEDS"] = _parse_list(args.seeds, cast=int)
    if args.epochs is not None:
        settings_base["EPOCHS"] = int(args.epochs)
    if args.patience is not None:
        settings_base["PATIENCE"] = int(args.patience)

    models = ["oracle", "matched_mlp_l1"]
    if not args.exclude_plain_mlp_l1:
        models.append("matched_plain_mlp_l1")
    settings_base["MODELS"] = models

    output_dir = Path(args.output_dir).resolve()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_root = output_dir.parent / f"{output_dir.name}_{timestamp}"
    output_root.mkdir(parents=True, exist_ok=True)

    all_frames = []
    for l1_lambda in lambda_grid:
        run_settings = dict(settings_base)
        run_settings["MLP_L1_LAMBDA"] = float(l1_lambda)

        subdir = output_root / f"mlp_l1_lambda_{_format_lambda(l1_lambda)}"
        subdir.mkdir(parents=True, exist_ok=True)
        print(f"[L1={l1_lambda:.6g}] Running -> {subdir}")

        results_df, _, _, _ = run_pipeline(
            run_settings,
            output_dir=subdir,
            collect_predictions=not args.no_predictions,
        )

        if not results_df.empty:
            tagged = results_df.copy()
            tagged["mlp_l1_lambda"] = float(l1_lambda)
            tagged.to_csv(subdir / "results_with_lambda.csv", index=False)
            all_frames.append(tagged)

    if all_frames:
        all_results = pd.concat(all_frames, ignore_index=True)
        all_results.to_csv(output_root / "results_grid_all.csv", index=False)

        summary = (
            all_results.groupby(["mlp_l1_lambda", "model_type"], dropna=False)["test_r2"]
            .agg(count="count", mean="mean", std="std", min="min", max="max")
            .reset_index()
            .sort_values(["mlp_l1_lambda", "model_type"])
        )
        summary.to_csv(output_root / "results_grid_summary.csv", index=False)

    print(f"Saved L1-grid sweep to: {output_root}")


if __name__ == "__main__":
    if not torch.cuda.is_available() and BASE_SETTINGS.get("DEVICE") == "cuda":
        print("Warning: CUDA not available. Consider passing --device cpu.")
    main()
