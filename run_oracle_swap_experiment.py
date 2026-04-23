#!/usr/bin/env python3
"""
Oracle swap experiment: train OracleHNN built from graph seed i on data seed j.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

from HNN_new.data_generation import (
    generate_dataset,
)
from HNN_new.simple_hnn_builder import build_simple_hnn_from_cliques
from run_oracle_rewire_sweep import BASE_SETTINGS
from utils.utils_data import _split_data, set_seed
from utils.utils_training import _train_models, count_trainable_params_torch, evaluate_regression


def _prepare_device(settings: Dict[str, Any]) -> Dict[str, Any]:
    settings = dict(settings)
    if settings.get("DEVICE") == "cuda" and not torch.cuda.is_available():
        settings["DEVICE"] = "cpu"
    return settings


def _jaccard(a: set[Tuple[int, ...]], b: set[Tuple[int, ...]]) -> float:
    if not a and not b:
        return float("nan")
    union = a | b
    if not union:
        return float("nan")
    return float(len(a & b) / len(union))


def _torch_seed_context(seed: int):
    class _SeedCtx:
        def __enter__(self_inner):
            self_inner.cpu_state = torch.random.get_rng_state()
            self_inner.cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
            return self_inner

        def __exit__(self_inner, exc_type, exc, tb):
            torch.random.set_rng_state(self_inner.cpu_state)
            if self_inner.cuda_state is not None and torch.cuda.is_available():
                torch.cuda.set_rng_state_all(self_inner.cuda_state)
            return False

    return _SeedCtx()


def _normalize_clique(clique: Sequence[int]) -> Tuple[int, ...]:
    return tuple(sorted(int(v) for v in clique))


def _extract_cliques(data: Dict[str, Any], n_inputs: int) -> Dict[int, List[Tuple[int, ...]]]:
    cliques = data["gt"]["selected_simplices"]
    normalized: Dict[int, List[Tuple[int, ...]]] = {}
    for order, shapes in cliques.items():
        normalized[int(order)] = [_normalize_clique(s) for s in shapes]
    normalized[1] = [(i,) for i in range(int(n_inputs))]
    return normalized


def _serialize_cliques(cliques_by_seed: Dict[int, Dict[int, List[Tuple[int, ...]]]]) -> Dict[str, Any]:
    payload: Dict[str, Any] = {}
    for seed, cliques in cliques_by_seed.items():
        payload[str(seed)] = {str(order): [list(c) for c in shapes] for order, shapes in cliques.items()}
    return payload


def _clique_sets(cliques: Dict[int, List[Tuple[int, ...]]]) -> Dict[str, set[Tuple[int, ...]]]:
    edge_set = {tuple(c) for c in cliques.get(2, [])}
    triangle_set = {tuple(c) for c in cliques.get(3, [])}
    all_cliques: set[Tuple[int, ...]] = set()
    for order, shapes in cliques.items():
        if int(order) >= 2:
            all_cliques.update(tuple(c) for c in shapes)
    return {"edges": edge_set, "triangles": triangle_set, "all": all_cliques}


def _build_oracle_hnn(
    cliques: Dict[int, List[Tuple[int, ...]]],
    settings: Dict[str, Any],
    readout_mode: str,
):
    model, meta = build_simple_hnn_from_cliques(
        cliques,
        activation=settings["ACTIVATION"],
        readout_mode=readout_mode,
        out_dim=1,
        use_sparse_mm=settings["HNN_USE_SPARSE_MM"],
        dropout=settings["HNN_INTERNAL_DROPOUT"],
        layer_norm=settings["HNN_LAYER_NORM"],
        device=settings["DEVICE"],
    )
    return model, meta


def _compute_learning_metrics(val_curve: Sequence[float], final_window: int) -> Dict[str, Any]:
    if not val_curve:
        return {"best_val_loss": float("nan"), "final_val_loss": float("nan"), "aulc_val": float("nan")}
    best_val = float(np.min(val_curve))
    window = int(max(1, final_window))
    tail = val_curve[-window:] if len(val_curve) >= window else val_curve
    final_val = float(np.mean(tail))
    epochs = np.arange(1, len(val_curve) + 1, dtype=float)
    aulc_val = float(np.trapz(val_curve, x=epochs))
    return {"best_val_loss": best_val, "final_val_loss": final_val, "aulc_val": aulc_val}


def _time_to_threshold(val_curve: Sequence[float], threshold: float) -> float:
    if not val_curve or not np.isfinite(threshold):
        return float("nan")
    for idx, val in enumerate(val_curve, start=1):
        if float(val) <= float(threshold):
            return float(idx)
    return float("nan")


def run_oracle_swap_experiment(
    base_settings: Dict[str, Any],
    output_dir: Path,
    final_val_window: int,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    settings = _prepare_device(base_settings)
    seeds = [int(s) for s in settings["SEEDS"]]
    readout_mode = str(settings.get("HNN_READOUT_SELECTION", "all")).lower()
    init_seed = int(settings.get("INIT_SEED", 0))

    output_dir.mkdir(parents=True, exist_ok=True)

    data_by_seed: Dict[int, Dict[str, np.ndarray]] = {}
    cliques_by_seed: Dict[int, Dict[int, List[Tuple[int, ...]]]] = {}
    clique_sets_by_seed: Dict[int, Dict[str, set[Tuple[int, ...]]]] = {}

    for seed in seeds:
        set_seed(seed)
        data = generate_dataset(
            n=settings["NUM_VARS"],
            n_samples=settings["NUM_SAMPLES"],
            subset_ratio=settings["SUBSET_RATIO"],
            sparsity=settings["SPARSITY"],
            max_cluster_size=settings["MAX_CLUSTER_SIZE"],
            data_seed=seed,
            precision_seed=seed,
            f_type=settings["F_TYPE"],
            graph_type=settings["GRAPH_TYPE"],
            edge_prob=settings["EDGE_PROB"],
        )
        X = np.asarray(data["X"])
        y = np.asarray(data["y"])
        gt_block = data.get("gt", {})
        phi_gt = gt_block.get("gt_feature_matrix", None)
        phi_gt_by_order = gt_block.get("gt_feature_matrix_by_order", None)
        gt_feature_keys = gt_block.get("gt_feature_keys", [])

        cliques = _extract_cliques(data, X.shape[1])
        cliques_by_seed[seed] = cliques
        clique_sets_by_seed[seed] = _clique_sets(cliques)

        X_tr, X_val, X_te, y_tr, y_val, y_te, idx_tr, idx_val, idx_te = _split_data(
            X,
            y,
            seed,
            val_size=settings["VAL_SIZE"],
            test_size=settings["TEST_SIZE"],
            return_idx=True,
        )
        if phi_gt is not None:
            phi_gt = np.asarray(phi_gt)
            if phi_gt.ndim == 1:
                phi_gt = phi_gt.reshape(-1, 1)
            phi_gt_tr = phi_gt[idx_tr]
            phi_gt_val = phi_gt[idx_val]
            phi_gt_te = phi_gt[idx_te]
        else:
            phi_gt_tr = None
            phi_gt_val = None
            phi_gt_te = None

        if phi_gt_by_order is None and phi_gt is not None and gt_feature_keys:
            idx_by_order: Dict[int, List[int]] = {}
            for col_idx, key in enumerate(gt_feature_keys):
                idx_by_order.setdefault(len(key), []).append(col_idx)
            phi_gt_by_order = {
                order: phi_gt[:, idxs] for order, idxs in idx_by_order.items()
            }
        if phi_gt_by_order:
            phi_gt_by_order_tr = {order: mat[idx_tr] for order, mat in phi_gt_by_order.items()}
            phi_gt_by_order_val = {order: mat[idx_val] for order, mat in phi_gt_by_order.items()}
            phi_gt_by_order_te = {order: mat[idx_te] for order, mat in phi_gt_by_order.items()}
        else:
            phi_gt_by_order_tr = None
            phi_gt_by_order_val = None
            phi_gt_by_order_te = None
        data_by_seed[seed] = {
            "X_tr": X_tr,
            "X_val": X_val,
            "X_te": X_te,
            "y_tr": y_tr,
            "y_val": y_val,
            "y_te": y_te,
            "phi_gt_tr": phi_gt_tr,
            "phi_gt_val": phi_gt_val,
            "phi_gt_te": phi_gt_te,
            "phi_gt_by_order_tr": phi_gt_by_order_tr,
            "phi_gt_by_order_val": phi_gt_by_order_val,
            "phi_gt_by_order_te": phi_gt_by_order_te,
        }

    (output_dir / "oracle_cliques.json").write_text(json.dumps(_serialize_cliques(cliques_by_seed), indent=2))

    results_rows: List[Dict[str, Any]] = []
    learning_rows: List[Dict[str, Any]] = []
    curves_by_pair: Dict[Tuple[int, int], List[float]] = {}

    for data_seed in seeds:
        batch = data_by_seed[data_seed]
        X_tr = batch["X_tr"]
        X_val = batch["X_val"]
        X_te = batch["X_te"]
        y_tr = batch["y_tr"]
        y_val = batch["y_val"]
        y_te = batch["y_te"]
        phi_gt_tr = batch.get("phi_gt_tr")
        phi_gt_val = batch.get("phi_gt_val")
        phi_gt_te = batch.get("phi_gt_te")
        phi_gt_by_order_tr = batch.get("phi_gt_by_order_tr")
        phi_gt_by_order_val = batch.get("phi_gt_by_order_val")
        phi_gt_by_order_te = batch.get("phi_gt_by_order_te")

        for graph_seed in seeds:
            set_seed(data_seed)
            with _torch_seed_context(init_seed):
                model, meta = _build_oracle_hnn(cliques_by_seed[graph_seed], settings, readout_mode)
            label = f"oracle_graph_{graph_seed}_data_{data_seed}"

            trained = _train_models(
                [(label, model, meta)],
                X_tr,
                y_tr,
                X_val,
                y_val,
                settings,
                X_te=X_te,
                y_te=y_te,
                gt_phi=phi_gt_tr,
                gt_phi_val=phi_gt_val,
                gt_phi_te=phi_gt_te,
                gt_phi_by_order=phi_gt_by_order_tr,
                gt_phi_val_by_order=phi_gt_by_order_val,
                gt_phi_te_by_order=phi_gt_by_order_te,
            )
            _, model_trained, history, train_time = trained[0]

            val_curve = [float(v) for v in history.get("val_loss", [])]
            train_curve = [float(v) for v in history.get("train_loss", [])]
            test_curve = [float(v) for v in history.get("test_loss", [])]
            test_r2_curve = [float(v) for v in history.get("test_r2", [])]
            grad_curve = [float(v) for v in history.get("grad_norm", [])]
            grad_instability = [float(v) for v in history.get("grad_instability", [])]
            update_ratio = [float(v) for v in history.get("update_ratio", [])]
            grad_cos = [float(v) for v in history.get("grad_cos", [])]
            stable_rank = [float(v) for v in history.get("stable_rank", [])]
            cka_gt = [float(v) for v in history.get("cka_gt", [])]
            val_cka = [float(v) for v in history.get("val_cka", [])]
            test_cka = [float(v) for v in history.get("test_cka", [])]
            cka_by_order = history.get("cka_by_order", {})
            val_cka_by_order = history.get("val_cka_by_order", {})
            test_cka_by_order = history.get("test_cka_by_order", {})
            curves_by_pair[(graph_seed, data_seed)] = val_curve

            if val_curve:
                epochs_tracked = min(
                    len(train_curve),
                    len(val_curve),
                    len(test_curve) if test_curve else len(train_curve),
                    len(test_r2_curve) if test_r2_curve else len(train_curve),
                    len(grad_curve),
                    len(grad_instability),
                    len(update_ratio),
                    len(grad_cos),
                    len(stable_rank),
                    len(cka_gt),
                    len(val_cka),
                    len(test_cka),
                )
                for epoch_idx in range(epochs_tracked):
                    per_order = sorted(
                        set(cka_by_order) | set(val_cka_by_order) | set(test_cka_by_order)
                    )
                    learning_rows.append(
                        {
                            "i_graph_seed": graph_seed,
                            "j_data_seed": data_seed,
                            "epoch": epoch_idx + 1,
                            "train_loss": train_curve[epoch_idx],
                            "val_loss": val_curve[epoch_idx],
                            "test_loss": test_curve[epoch_idx] if test_curve else np.nan,
                            "test_r2": test_r2_curve[epoch_idx] if test_r2_curve else np.nan,
                            "grad_norm": grad_curve[epoch_idx],
                            "grad_instability": grad_instability[epoch_idx],
                            "update_ratio": update_ratio[epoch_idx],
                            "grad_cos": grad_cos[epoch_idx],
                            "stable_rank": stable_rank[epoch_idx],
                            "cka_gt": cka_gt[epoch_idx],
                            "val_cka": val_cka[epoch_idx],
                            "test_cka": test_cka[epoch_idx],
                            **{
                                f"cka_order{order}": (
                                    cka_by_order.get(order, [np.nan] * epochs_tracked)[epoch_idx]
                                    if epoch_idx < len(cka_by_order.get(order, []))
                                    else np.nan
                                )
                                for order in per_order
                            },
                            **{
                                f"val_cka_order{order}": (
                                    val_cka_by_order.get(order, [np.nan] * epochs_tracked)[epoch_idx]
                                    if epoch_idx < len(val_cka_by_order.get(order, []))
                                    else np.nan
                                )
                                for order in per_order
                            },
                            **{
                                f"test_cka_order{order}": (
                                    test_cka_by_order.get(order, [np.nan] * epochs_tracked)[epoch_idx]
                                    if epoch_idx < len(test_cka_by_order.get(order, []))
                                    else np.nan
                                )
                                for order in per_order
                            },
                        }
                    )

            model_trained.eval()
            device = settings["DEVICE"]
            with torch.no_grad():
                val_pred = model_trained(torch.tensor(X_val).float().to(device)).view(-1).cpu().numpy()
                test_pred = model_trained(torch.tensor(X_te).float().to(device)).view(-1).cpu().numpy()

            val_metrics = evaluate_regression(y_val, val_pred)
            test_metrics = evaluate_regression(y_te, test_pred)
            learning_metrics = _compute_learning_metrics(val_curve, final_val_window)

            graph_sets = clique_sets_by_seed[graph_seed]
            data_sets = clique_sets_by_seed[data_seed]

            results_rows.append(
                {
                    "i_graph_seed": graph_seed,
                    "j_data_seed": data_seed,
                    "model": "OracleHNN",
                    "similarity_edge_jaccard": _jaccard(graph_sets["edges"], data_sets["edges"]),
                    "similarity_triangle_jaccard": _jaccard(
                        graph_sets["triangles"], data_sets["triangles"]
                    ),
                    "similarity_clique_jaccard": _jaccard(graph_sets["all"], data_sets["all"]),
                    "best_val_loss": learning_metrics["best_val_loss"],
                    "final_val_loss": learning_metrics["final_val_loss"],
                    "aulc_val": learning_metrics["aulc_val"],
                    "val_mse": val_metrics.get("mse"),
                    "val_r2": val_metrics.get("r2"),
                    "test_mse": test_metrics.get("mse"),
                    "test_r2": test_metrics.get("r2"),
                    "train_time": float(train_time),
                    "n_params": count_trainable_params_torch(model_trained),
                    "epochs_ran": len(val_curve),
                }
            )

    results_df = pd.DataFrame(results_rows)
    learning_df = pd.DataFrame(learning_rows)

    matched_best = (
        results_df[results_df["i_graph_seed"] == results_df["j_data_seed"]]
        .set_index("j_data_seed")["best_val_loss"]
        .to_dict()
    )
    matched_test_r2 = (
        results_df[results_df["i_graph_seed"] == results_df["j_data_seed"]]
        .set_index("j_data_seed")["test_r2"]
        .to_dict()
    )

    penalty_best = []
    penalty_r2 = []
    time_to_thresh = []
    for row in results_df.itertuples(index=False):
        matched_val = matched_best.get(int(row.j_data_seed), float("nan"))
        matched_r2 = matched_test_r2.get(int(row.j_data_seed), float("nan"))
        penalty_best.append(float(row.best_val_loss) - float(matched_val))
        penalty_r2.append(float(matched_r2) - float(row.test_r2))
        curve = curves_by_pair.get((int(row.i_graph_seed), int(row.j_data_seed)), [])
        time_to_thresh.append(_time_to_threshold(curve, matched_val))

    results_df["penalty_best_val_loss"] = penalty_best
    results_df["penalty_test_r2"] = penalty_r2
    results_df["time_to_matched_best"] = time_to_thresh
    results_df["penalty_vs_matched_oracle"] = results_df["penalty_best_val_loss"]

    (output_dir / "settings.json").write_text(json.dumps(settings, indent=2))
    results_df.to_csv(output_dir / "results_df.csv", index=False)
    results_df.to_pickle(output_dir / "results_df.pkl")
    if not learning_df.empty:
        learning_df.to_pickle(output_dir / "learning_df.pkl")

    return results_df, learning_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Oracle swap experiment (oracle-only grid).")
    parser.add_argument("--output-dir", type=str, default="run_oracle_swap_experiment")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--final-val-window", type=int, default=10)
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=None,
        help="Explicit list of seeds to use, e.g. --seeds 1 2 3 4.",
    )
    args = parser.parse_args()

    settings = dict(BASE_SETTINGS)
    if args.device is not None:
        settings["DEVICE"] = args.device
    if args.seeds is not None:
        seeds = [int(s) for s in args.seeds]
        if not seeds:
            raise ValueError("--seeds must contain at least one seed.")
        settings["SEEDS"] = seeds

    output_dir = Path(args.output_dir).resolve()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = output_dir.parent / f"{output_dir.name}_{timestamp}"

    run_oracle_swap_experiment(
        settings,
        output_dir=output_dir,
        final_val_window=args.final_val_window,
    )

    print(f"Saved oracle swap results to: {output_dir}")


if __name__ == "__main__":
    main()
