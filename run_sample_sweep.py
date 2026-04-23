#!/usr/bin/env python3
"""
Run the syn_data_new_hnn_newdata pipeline as a script while sweeping over
different sample counts. The number of variables is fixed at 100; only the
number of samples changes to probe when HNNs still fit while a matched MLP
begins to overfit. Predictions are stored so you can plot later.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import networkx as nx
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

from HNN_new.data_generation import generate_dataset
from HNN_new.fast_fast_mfcf import MFCF
from HNN_new.simple_hnn_builder import (
    SimpleHNN,
    build_simple_hnn_from_adjacency,
    build_simple_hnn_from_cliques,
)
from utils.utils_data import _split_data, build_similarity_matrix, set_seed
from utils.utils_training import (
    _train_models,
    count_trainable_params_torch,
    evaluate_regression,
)

THIS_DIR = Path(__file__).resolve().parent
RESULTS_ROOT = THIS_DIR / "results_sample_sweep"
DEFAULT_SAMPLE_SIZES = (5000, 2500, 1000, 500, 200, 100)

BASE_SETTINGS: Dict[str, Any] = {
    "SEEDS": list(range(1, 6)),
    # data generation
    "NUM_VARS": 100,
    "NUM_SAMPLES": 5000,
    "SUBSET_RATIO": 1.0,
    "SPARSITY": 0.15,
    "MAX_CLUSTER_SIZE": 8,
    "F_TYPE": "pairwise",
    "EDGE_PROB": 0.15,
    "GRAPH_TYPE": "erdos_renyi",
    # MFCF
    "SIMILARITY": "spearman",
    "KEEP_SIGN": True,
    "MFCF_THRESHOLD": 0.0,
    "MIN_CLIQUE_SIZE": 1,
    "MAX_CLIQUE_SIZE": 4,
    "COORDINATION_NUMBER": np.inf,
    # HNN
    "MAX_ORDER": 4,
    "ACTIVATION": "tanh",
    "DROPOUT": 0.0,
    "DEVICE": "cuda",
    "HNN_USE_SPARSE_MM": True,
    "HNN_LAYER_NORM": True,
    "HNN_INTERNAL_DROPOUT": 0.0,
    "HNN_READOUT_SELECTION": "all",
    # Training
    "VAL_SIZE": 0.2,
    "TEST_SIZE": 0.2,
    "PATIENCE": 500,
    "EPOCHS": 500,
    "LR": 1e-3,
    "BATCH_SIZE": 2048,
}


# ---------------------- Clique discovery helpers ----------------------
def _run_simple_mfcf(
    sim_matrix: np.ndarray, cov_matrix: np.ndarray, settings: Dict[str, Any]
) -> List[Tuple[int, ...]]:
    mfcf = MFCF(
        threshold=settings["MFCF_THRESHOLD"],
        min_clique_size=settings["MIN_CLIQUE_SIZE"],
        max_clique_size=settings["MAX_CLIQUE_SIZE"],
        coordination_number=settings["COORDINATION_NUMBER"],
        gain_function_type="sumsquares",
    )
    cliques, *_ = mfcf.run(sim_matrix, cov_matrix)
    return [tuple(sorted(map(int, clique))) for clique in cliques]


def _collect_mfcf_cliques(sim_matrix, cov_matrix, settings):
    if isinstance(sim_matrix, tuple):
        aggregated: set[Tuple[int, ...]] = set()
        for mat, cov in zip(sim_matrix, cov_matrix):
            aggregated.update(_run_simple_mfcf(mat, cov, settings))
        return sorted(aggregated)
    return _run_simple_mfcf(sim_matrix, cov_matrix, settings)


def _edge_triangle_stats(meta: Dict[str, Any]) -> Tuple[int, float]:
    layer_sizes = meta.get("layer_sizes", [])
    connections = meta.get("connections", [])
    if len(layer_sizes) < 2:
        return 0, 0.0
    num_edges = layer_sizes[1]
    if num_edges == 0:
        return 0, 0.0
    if len(layer_sizes) < 3 or layer_sizes[2] == 0 or len(connections) < 2:
        return num_edges, 1.0
    edge_tri = connections[1]
    if not edge_tri:
        return num_edges, 1.0
    edges_with_tri = {src for src, _ in edge_tri}
    num_without_tri = num_edges - len(edges_with_tri)
    frac_without = num_without_tri / num_edges
    return num_without_tri, frac_without


def _structure_entry(seed: int, label: str, meta: Dict[str, Any], num_samples: int):
    edges_wo, frac = _edge_triangle_stats(meta)
    return {
        "num_samples": num_samples,
        "seed": seed,
        "model": label,
        "layer_sizes": meta.get("layer_sizes"),
        "connection_counts": [len(conn) for conn in meta.get("connections")],
        "edges_wo_triangles": edges_wo,
        "edges_wo_triangles_frac": frac,
    }


# ---------------------- Model builders ----------------------
def _build_hnn(
    cliques: Sequence[Sequence[int]],
    settings: Dict[str, Any],
    device: str | torch.device,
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
        device=device,
    )
    return model, meta


def _build_randomized_hnn(meta_data, readout_mode, setting):
    layer_sizes = meta_data["layer_sizes"]
    original_conns = meta_data["connections"]
    rng = np.random.default_rng(setting["SEED"])
    random_conns = []
    for i, layer_conn in enumerate(original_conns):
        n_links = len(layer_conn)
        src_dim = layer_sizes[i]
        dst_dim = layer_sizes[i + 1]
        rand_src = rng.integers(0, src_dim, size=n_links)
        rand_dst = rng.integers(0, dst_dim, size=n_links)
        random_conns.append(list(zip(rand_src, rand_dst)))
    model = SimpleHNN(
        layer_sizes=layer_sizes,
        connections=random_conns,
        activation=setting["ACTIVATION"],
        device=setting["DEVICE"],
        use_sparse_mm=setting["HNN_USE_SPARSE_MM"],
        dropout=setting["HNN_INTERNAL_DROPOUT"],
        layer_norm=setting["HNN_LAYER_NORM"],
        readout_mode=readout_mode,
        out_dim=1,
    )
    meta = {"layer_sizes": layer_sizes, "connections": random_conns, "cliques": None}
    return model, meta


def _build_input_shuffled_hnn(meta_data, readout_mode, setting):
    layer_sizes = meta_data["layer_sizes"]
    connections = meta_data["connections"]
    perm = np.random.default_rng(setting["SEED"]).permutation(layer_sizes[0])
    shuffled = []
    for layer_idx, layer_conn in enumerate(connections):
        if layer_idx == 0:
            shuffled.append([(int(perm[int(src_idx)]), int(dst_idx)) for src_idx, dst_idx in layer_conn])
        else:
            shuffled.append(list(layer_conn))
    model = SimpleHNN(
        layer_sizes=layer_sizes,
        connections=shuffled,
        activation=setting["ACTIVATION"],
        device=setting["DEVICE"],
        use_sparse_mm=setting["HNN_USE_SPARSE_MM"],
        dropout=setting["HNN_INTERNAL_DROPOUT"],
        layer_norm=setting["HNN_LAYER_NORM"],
        readout_mode=readout_mode,
        out_dim=1,
    )
    meta = {"layer_sizes": layer_sizes, "connections": shuffled, "cliques": None}
    return model, meta


class DenseMatchedMLP(nn.Module):
    """A dense MLP with widths matched to HNN layer sizes."""

    def __init__(self, layer_sizes, activation="tanh"):
        super().__init__()
        self.layers = nn.ModuleList()
        self.readouts = nn.ModuleList()
        self.act = getattr(torch, activation) if hasattr(torch, activation) else torch.tanh
        for i in range(len(layer_sizes) - 1):
            input_dim = layer_sizes[i]
            output_dim = layer_sizes[i + 1]
            self.layers.append(nn.Linear(input_dim, output_dim))
            self.readouts.append(nn.Linear(output_dim, 1))
        self.final_combine = nn.Linear(len(layer_sizes) - 1, 1)

    def forward(self, x):
        h = x
        readout_outputs = []
        for layer, readout in zip(self.layers, self.readouts):
            h = self.act(layer(h))
            readout_outputs.append(readout(h))
        cat = torch.cat(readout_outputs, dim=1)
        return self.final_combine(cat).view(-1)


def _build_dense_mlp(meta: Dict[str, Any], settings: Dict[str, Any]):
    widths = meta.get("layer_sizes")
    activation = settings["ACTIVATION"]
    return DenseMatchedMLP(widths, activation).to(settings["DEVICE"])


# ---------------------- Evaluation helpers ----------------------
def _pack_predictions(model_label, seed, num_samples, split, y_true, y_pred):
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)
    return [
        {
            "num_samples": int(num_samples),
            "seed": int(seed),
            "model": model_label,
            "split": split,
            "row_idx": int(i),
            "y_true": float(t),
            "y_pred": float(p),
        }
        for i, (t, p) in enumerate(zip(y_true, y_pred))
    ]


def _evaluate_trained_models(
    trained_entries,
    X_tr,
    y_tr,
    X_val,
    y_val,
    X_te,
    y_te,
    settings,
    seed,
    num_samples,
    collect_predictions=True,
):
    device = settings["DEVICE"]
    X_tr_t = torch.tensor(X_tr).float().to(device)
    X_val_t = torch.tensor(X_val).float().to(device)
    X_te_t = torch.tensor(X_te).float().to(device)

    y_tr_np = np.asarray(y_tr).reshape(-1)
    y_val_np = np.asarray(y_val).reshape(-1)
    y_te_np = np.asarray(y_te).reshape(-1)

    rows = []
    preds: list[dict] = []

    for label, model, history, train_time in trained_entries:
        model.eval()
        with torch.no_grad():
            train_pred = model(X_tr_t).view(-1).cpu().numpy()
            val_pred = model(X_val_t).view(-1).cpu().numpy()
            test_pred = model(X_te_t).view(-1).cpu().numpy()

        train_metrics = evaluate_regression(y_tr_np, train_pred)
        val_metrics = evaluate_regression(y_val_np, val_pred)
        test_metrics = evaluate_regression(y_te_np, test_pred)

        rows.append(
            {
                "num_samples": num_samples,
                "seed": seed,
                "model": label,
                "train_mse": train_metrics.get("mse"),
                "train_r2": train_metrics.get("r2"),
                "val_mse": val_metrics.get("mse"),
                "val_r2": val_metrics.get("r2"),
                "test_mse": test_metrics.get("mse"),
                "test_r2": test_metrics.get("r2"),
                "train_time": train_time,
                "n_params": count_trainable_params_torch(model),
            }
        )

        if collect_predictions:
            preds.extend(_pack_predictions(label, seed, num_samples, "train", y_tr_np, train_pred))
            preds.extend(_pack_predictions(label, seed, num_samples, "val", y_val_np, val_pred))
            preds.extend(_pack_predictions(label, seed, num_samples, "test", y_te_np, test_pred))

    return rows, preds


def _evaluate_random_forest_with_preds(
    X_tr, y_tr, X_val, y_val, X_te, y_te, seed, num_samples, collect_predictions=True
):
    y_tr = np.asarray(y_tr).ravel()
    y_val = np.asarray(y_val).ravel()
    y_te = np.asarray(y_te).ravel()
    rf = RandomForestRegressor(n_estimators=200, n_jobs=-1, random_state=seed)
    rf_start = time.time()
    rf.fit(X_tr, y_tr)
    rf_end = time.time()
    train_pred = rf.predict(X_tr)
    val_pred = rf.predict(X_val)
    test_pred = rf.predict(X_te)
    train_metrics = evaluate_regression(y_tr, train_pred)
    val_metrics = evaluate_regression(y_val, val_pred)
    test_metrics = evaluate_regression(y_te, test_pred)
    rows = [
        {
            "num_samples": num_samples,
            "seed": seed,
            "model": f"{seed}_RandomForest",
            "train_mse": train_metrics.get("mse"),
            "train_r2": train_metrics.get("r2"),
            "val_mse": val_metrics.get("mse"),
            "val_r2": val_metrics.get("r2"),
            "test_mse": test_metrics.get("mse"),
            "test_r2": test_metrics.get("r2"),
            "train_time": rf_end - rf_start,
            "n_params": None,
        }
    ]
    preds = []
    if collect_predictions:
        preds.extend(_pack_predictions(rows[0]["model"], seed, num_samples, "train", y_tr, train_pred))
        preds.extend(_pack_predictions(rows[0]["model"], seed, num_samples, "val", y_val, val_pred))
        preds.extend(_pack_predictions(rows[0]["model"], seed, num_samples, "test", y_te, test_pred))
    return rows, preds


def _evaluate_xgboost_with_preds(
    X_tr, y_tr, X_val, y_val, X_te, y_te, seed, num_samples, collect_predictions=True
):
    y_tr = np.asarray(y_tr).ravel()
    y_val = np.asarray(y_val).ravel()
    y_te = np.asarray(y_te).ravel()
    xgb = XGBRegressor(
        n_estimators=500,
        max_depth=10,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        n_jobs=-1,
        tree_method="hist",
    )
    xgb_start = time.time()
    xgb.fit(X_tr, y_tr)
    xgb_end = time.time()
    train_pred = xgb.predict(X_tr)
    val_pred = xgb.predict(X_val)
    test_pred = xgb.predict(X_te)
    train_metrics = evaluate_regression(y_tr, train_pred)
    val_metrics = evaluate_regression(y_val, val_pred)
    test_metrics = evaluate_regression(y_te, test_pred)
    rows = [
        {
            "num_samples": num_samples,
            "seed": seed,
            "model": f"{seed}_XGBoost",
            "train_mse": train_metrics.get("mse"),
            "train_r2": train_metrics.get("r2"),
            "val_mse": val_metrics.get("mse"),
            "val_r2": val_metrics.get("r2"),
            "test_mse": test_metrics.get("mse"),
            "test_r2": test_metrics.get("r2"),
            "train_time": xgb_end - xgb_start,
            "n_params": None,
        }
    ]
    preds = []
    if collect_predictions:
        preds.extend(_pack_predictions(rows[0]["model"], seed, num_samples, "train", y_tr, train_pred))
        preds.extend(_pack_predictions(rows[0]["model"], seed, num_samples, "val", y_val, val_pred))
        preds.extend(_pack_predictions(rows[0]["model"], seed, num_samples, "test", y_te, test_pred))
    return rows, preds


# ---------------------- Pipeline ----------------------
def _prepare_device(settings: Dict[str, Any]) -> Dict[str, Any]:
    settings = dict(settings)
    if settings.get("DEVICE") == "cuda" and not torch.cuda.is_available():
        settings["DEVICE"] = "cpu"
    return settings


def _run_sample_size(
    num_samples: int,
    base_settings: Dict[str, Any],
    results_root: Path,
    collect_learning: bool = True,
    collect_structures: bool = True,
    collect_predictions: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    size_dir = results_root / f"samples_{num_samples}"
    size_dir.mkdir(parents=True, exist_ok=True)

    seeds = [int(s) for s in base_settings["SEEDS"]]

    summary_frames = []
    learning_records = []
    structure_records = []
    prediction_records = []

    for seed in seeds:
        print(f"---- Training with {num_samples} samples | seed {seed} ----")
        seed_settings = dict(base_settings, SEED=seed, NUM_SAMPLES=num_samples)
        set_seed(seed)

        readout_choice = seed_settings.get("HNN_READOUT_SELECTION")
        valid_readouts = {"all", "last", "orphan"}
        if readout_choice is None:
            readout_filter = valid_readouts
        else:
            readout_choice = str(readout_choice).lower()
            if readout_choice not in valid_readouts:
                raise ValueError(
                    f"HNN_READOUT_SELECTION must be one of {sorted(valid_readouts)} or None; got {readout_choice!r}"
                )
            readout_filter = {readout_choice}

        data = generate_dataset(
            n=seed_settings["NUM_VARS"],
            n_samples=seed_settings["NUM_SAMPLES"],
            subset_ratio=seed_settings["SUBSET_RATIO"],
            sparsity=seed_settings["SPARSITY"],
            max_cluster_size=seed_settings["MAX_CLUSTER_SIZE"],
            data_seed=seed_settings["SEED"],
            precision_seed=seed_settings["SEED"],
            f_type=seed_settings["F_TYPE"],
            graph_type=seed_settings["GRAPH_TYPE"],
            edge_prob=seed_settings["EDGE_PROB"],
        )
        X = np.asarray(data["X"])
        y = np.asarray(data["y"])
        cliques = data["gt"]["selected_simplices"]
        cliques = {k: list(v) for k, v in cliques.items()}
        cliques[1] = [(i,) for i in range(X.shape[1])]
        G_true = data["gt"]["graph_obj"]
        adj_true = nx.to_numpy_array(G_true)

        X_tr, X_val, X_te, y_tr, y_val, y_te = _split_data(
            X, y, seed, val_size=seed_settings["VAL_SIZE"], test_size=seed_settings["TEST_SIZE"]
        )

        sim, cov = build_similarity_matrix(
            X_tr,
            method=seed_settings["SIMILARITY"],
            absolute=seed_settings["KEEP_SIGN"],
        )
        simple_cliques = _collect_mfcf_cliques(sim, cov, seed_settings)

        hnn_all_model, hnn_all_meta = _build_hnn(
            simple_cliques,
            seed_settings,
            device=seed_settings["DEVICE"],
            readout_mode="all",
        )
        hnn_last_model, hnn_last_meta = _build_hnn(
            simple_cliques,
            seed_settings,
            device=seed_settings["DEVICE"],
            readout_mode="last",
        )
        hnn_orphan_model, hnn_orphan_meta = _build_hnn(
            simple_cliques,
            seed_settings,
            device=seed_settings["DEVICE"],
            readout_mode="orphan",
        )
        random_hnn_all_model, random_hnn_all_meta = _build_randomized_hnn(
            meta_data=hnn_all_meta,
            readout_mode="all",
            setting=seed_settings,
        )
        random_hnn_last_model, random_hnn_last_meta = _build_randomized_hnn(
            meta_data=hnn_last_meta,
            readout_mode="last",
            setting=seed_settings,
        )
        random_hnn_orphan_model, random_hnn_orphan_meta = _build_randomized_hnn(
            meta_data=hnn_orphan_meta,
            readout_mode="orphan",
            setting=seed_settings,
        )
        shuffled_hnn_all_model, shuffled_hnn_all_meta = _build_input_shuffled_hnn(
            meta_data=hnn_all_meta,
            readout_mode="all",
            setting=seed_settings,
        )
        shuffled_hnn_last_model, shuffled_hnn_last_meta = _build_input_shuffled_hnn(
            meta_data=hnn_last_meta,
            readout_mode="last",
            setting=seed_settings,
        )
        shuffled_hnn_orphan_model, shuffled_hnn_orphan_meta = _build_input_shuffled_hnn(
            meta_data=hnn_orphan_meta,
            readout_mode="orphan",
            setting=seed_settings,
        )
        all_readout_oracle_hnn, all_readout_oracle_meta = build_simple_hnn_from_adjacency(
            J=adj_true,
            max_order=seed_settings["MAX_ORDER"],
            activation=seed_settings["ACTIVATION"],
            readout_mode="all",
            use_sparse_mm=seed_settings["HNN_USE_SPARSE_MM"],
            dropout=seed_settings["HNN_INTERNAL_DROPOUT"],
            layer_norm=seed_settings["HNN_LAYER_NORM"],
            device=seed_settings["DEVICE"],
        )
        orphan_readout_oracle_hnn, orphan_readout_oracle_meta = build_simple_hnn_from_adjacency(
            J=adj_true,
            max_order=seed_settings["MAX_ORDER"],
            activation=seed_settings["ACTIVATION"],
            readout_mode="orphan",
            use_sparse_mm=seed_settings["HNN_USE_SPARSE_MM"],
            dropout=seed_settings["HNN_INTERNAL_DROPOUT"],
            layer_norm=seed_settings["HNN_LAYER_NORM"],
            device=seed_settings["DEVICE"],
        )
        last_readout_oracle_hnn, last_readout_oracle_meta = build_simple_hnn_from_adjacency(
            J=adj_true,
            max_order=seed_settings["MAX_ORDER"],
            activation=seed_settings["ACTIVATION"],
            readout_mode="last",
            use_sparse_mm=seed_settings["HNN_USE_SPARSE_MM"],
            dropout=seed_settings["HNN_INTERNAL_DROPOUT"],
            layer_norm=seed_settings["HNN_LAYER_NORM"],
            device=seed_settings["DEVICE"],
        )
        random_oracle_all_model, random_oracle_all_meta = _build_randomized_hnn(
            meta_data=all_readout_oracle_meta,
            readout_mode="all",
            setting=seed_settings,
        )
        random_oracle_last_model, random_oracle_last_meta = _build_randomized_hnn(
            meta_data=last_readout_oracle_meta,
            readout_mode="last",
            setting=seed_settings,
        )
        random_oracle_orphan_model, random_oracle_orphan_meta = _build_randomized_hnn(
            meta_data=orphan_readout_oracle_meta,
            readout_mode="orphan",
            setting=seed_settings,
        )
        shuffled_oracle_all_model, shuffled_oracle_all_meta = _build_input_shuffled_hnn(
            meta_data=all_readout_oracle_meta,
            readout_mode="all",
            setting=seed_settings,
        )
        shuffled_oracle_last_model, shuffled_oracle_last_meta = _build_input_shuffled_hnn(
            meta_data=last_readout_oracle_meta,
            readout_mode="last",
            setting=seed_settings,
        )
        shuffled_oracle_orphan_model, shuffled_oracle_orphan_meta = _build_input_shuffled_hnn(
            meta_data=orphan_readout_oracle_meta,
            readout_mode="orphan",
            setting=seed_settings,
        )
        dense = _build_dense_mlp(hnn_all_meta, seed_settings)

        entries = [
            (f"{seed}_HNN_all_readout", hnn_all_model),
            (f"{seed}_HNN_last_readout", hnn_last_model),
            (f"{seed}_HNN_orphan_readout", hnn_orphan_model),
            (f"{seed}_RandomHNN_all_readout", random_hnn_all_model),
            (f"{seed}_RandomHNN_last_readout", random_hnn_last_model),
            (f"{seed}_RandomHNN_orphan_readout", random_hnn_orphan_model),
            (f"{seed}_ShuffledHNN_all_readout", shuffled_hnn_all_model),
            (f"{seed}_ShuffledHNN_last_readout", shuffled_hnn_last_model),
            (f"{seed}_ShuffledHNN_orphan_readout", shuffled_hnn_orphan_model),
            (f"{seed}_OracleHNN_all_readout", all_readout_oracle_hnn),
            (f"{seed}_OracleHNN_last_readout", last_readout_oracle_hnn),
            (f"{seed}_OracleHNN_orphan_readout", orphan_readout_oracle_hnn),
            (f"{seed}_RandomOracleHNN_all_readout", random_oracle_all_model),
            (f"{seed}_RandomOracleHNN_last_readout", random_oracle_last_model),
            (f"{seed}_RandomOracleHNN_orphan_readout", random_oracle_orphan_model),
            (f"{seed}_ShuffledOracleHNN_all_readout", shuffled_oracle_all_model),
            (f"{seed}_ShuffledOracleHNN_last_readout", shuffled_oracle_last_model),
            (f"{seed}_ShuffledOracleHNN_orphan_readout", shuffled_oracle_orphan_model),
            (f"{seed}_DenseMLP", dense),
        ]

        entries = [
            (label, model)
            for (label, model) in entries
            if (len(label.split("_")) >= 3 and label.split("_")[-2] in readout_filter)
            or ("DenseMLP" in label)
        ]

        trained = _train_models(entries, X_tr, y_tr, X_val, y_val, seed_settings)
        model_rows, preds = _evaluate_trained_models(
            trained,
            X_tr,
            y_tr,
            X_val,
            y_val,
            X_te,
            y_te,
            seed_settings,
            seed,
            num_samples,
            collect_predictions=collect_predictions,
        )
        rf_rows, rf_preds = _evaluate_random_forest_with_preds(
            X_tr, y_tr, X_val, y_val, X_te, y_te, seed, num_samples, collect_predictions
        )
        xgb_rows, xgb_preds = _evaluate_xgboost_with_preds(
            X_tr, y_tr, X_val, y_val, X_te, y_te, seed, num_samples, collect_predictions
        )

        model_rows.extend(rf_rows)
        model_rows.extend(xgb_rows)

        if collect_predictions:
            prediction_records.extend(preds)
            prediction_records.extend(rf_preds)
            prediction_records.extend(xgb_preds)

        if collect_learning:
            for label, _, history, _ in trained:
                train_curve = history.get("train_loss", [])
                val_curve = history.get("val_loss", [])
                grad_curve = history.get("grad_norm", [])
                epochs_tracked = min(len(train_curve), len(val_curve), len(grad_curve))
                for offset in range(epochs_tracked):
                    learning_records.append(
                        {
                            "num_samples": num_samples,
                            "seed": seed,
                            "model": label,
                            "epoch": offset + 1,
                            "train_loss": train_curve[offset],
                            "val_loss": val_curve[offset],
                            "grad_norm": grad_curve[offset],
                        }
                    )

        if collect_structures:
            structure_entries = [
                _structure_entry(seed, f"{seed}_HNN_all_readout", hnn_all_meta, num_samples),
                _structure_entry(seed, f"{seed}_HNN_last_readout", hnn_last_meta, num_samples),
                _structure_entry(seed, f"{seed}_HNN_orphan_readout", hnn_orphan_meta, num_samples),
                _structure_entry(seed, f"{seed}_RandomHNN_all_readout", random_hnn_all_meta, num_samples),
                _structure_entry(seed, f"{seed}_RandomHNN_last_readout", random_hnn_last_meta, num_samples),
                _structure_entry(seed, f"{seed}_RandomHNN_orphan_readout", random_hnn_orphan_meta, num_samples),
                _structure_entry(seed, f"{seed}_ShuffledHNN_all_readout", shuffled_hnn_all_meta, num_samples),
                _structure_entry(seed, f"{seed}_ShuffledHNN_last_readout", shuffled_hnn_last_meta, num_samples),
                _structure_entry(seed, f"{seed}_ShuffledHNN_orphan_readout", shuffled_hnn_orphan_meta, num_samples),
                _structure_entry(seed, f"{seed}_OracleHNN_all_readout", all_readout_oracle_meta, num_samples),
                _structure_entry(seed, f"{seed}_OracleHNN_last_readout", last_readout_oracle_meta, num_samples),
                _structure_entry(seed, f"{seed}_OracleHNN_orphan_readout", orphan_readout_oracle_meta, num_samples),
                _structure_entry(seed, f"{seed}_RandomOracleHNN_all_readout", random_oracle_all_meta, num_samples),
                _structure_entry(seed, f"{seed}_RandomOracleHNN_last_readout", random_oracle_last_meta, num_samples),
                _structure_entry(seed, f"{seed}_RandomOracleHNN_orphan_readout", random_oracle_orphan_meta, num_samples),
                _structure_entry(seed, f"{seed}_ShuffledOracleHNN_all_readout", shuffled_oracle_all_meta, num_samples),
                _structure_entry(seed, f"{seed}_ShuffledOracleHNN_last_readout", shuffled_oracle_last_meta, num_samples),
                _structure_entry(seed, f"{seed}_ShuffledOracleHNN_orphan_readout", shuffled_oracle_orphan_meta, num_samples),
            ]
            structure_entries = [
                row
                for row in structure_entries
                if len(row["model"].split("_")) >= 3 and row["model"].split("_")[-2] in readout_filter
            ]
            structure_records.extend(structure_entries)

        df = pd.DataFrame(model_rows)
        summary_frames.append(df)

        (size_dir / f"config_seed{seed}.json").write_text(json.dumps(seed_settings, indent=2))

    results_df = pd.concat(summary_frames, ignore_index=True)
    learning_df = pd.DataFrame(learning_records)
    structure_df = pd.DataFrame(structure_records)
    preds_df = pd.DataFrame(prediction_records)

    results_df.to_csv(size_dir / "metrics.csv", index=False)
    if collect_learning and not learning_df.empty:
        learning_df.to_csv(size_dir / "learning.csv", index=False)
    if collect_structures and not structure_df.empty:
        structure_df.to_csv(size_dir / "structures.csv", index=False)
    if collect_predictions and not preds_df.empty:
        preds_df.to_csv(size_dir / "predictions.csv.gz", index=False, compression="gzip")

    if not (size_dir / "base_config.json").exists():
        base_copy = dict(base_settings, NUM_SAMPLES=num_samples)
        (size_dir / "base_config.json").write_text(json.dumps(base_copy, indent=2))

    return results_df, learning_df, structure_df, preds_df


def run_sample_sweep(
    sample_sizes: Sequence[int] = DEFAULT_SAMPLE_SIZES,
    base_settings: Dict[str, Any] | None = None,
    results_root: Path = RESULTS_ROOT,
    collect_learning: bool = True,
    collect_structures: bool = True,
    collect_predictions: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    settings = _prepare_device(base_settings or BASE_SETTINGS)
    results_root.mkdir(parents=True, exist_ok=True)

    all_results = []
    all_learning = []
    all_structures = []
    all_predictions = []

    for n_samples in sample_sizes:
        res_df, learn_df, struct_df, preds_df = _run_sample_size(
            num_samples=int(n_samples),
            base_settings=settings,
            results_root=results_root,
            collect_learning=collect_learning,
            collect_structures=collect_structures,
            collect_predictions=collect_predictions,
        )
        all_results.append(res_df.assign(num_samples=int(n_samples)))
        if collect_learning and not learn_df.empty:
            all_learning.append(learn_df.assign(num_samples=int(n_samples)))
        if collect_structures and not struct_df.empty:
            all_structures.append(struct_df.assign(num_samples=int(n_samples)))
        if collect_predictions and not preds_df.empty:
            all_predictions.append(preds_df.assign(num_samples=int(n_samples)))

    results_df = pd.concat(all_results, ignore_index=True) if all_results else pd.DataFrame()
    learning_df = pd.concat(all_learning, ignore_index=True) if all_learning else pd.DataFrame()
    structure_df = pd.concat(all_structures, ignore_index=True) if all_structures else pd.DataFrame()
    preds_df = pd.concat(all_predictions, ignore_index=True) if all_predictions else pd.DataFrame()

    if not results_df.empty:
        results_df.to_csv(results_root / "metrics_all.csv", index=False)
    if collect_learning and not learning_df.empty:
        learning_df.to_csv(results_root / "learning_all.csv", index=False)
    if collect_structures and not structure_df.empty:
        structure_df.to_csv(results_root / "structures_all.csv", index=False)
    if collect_predictions and not preds_df.empty:
        preds_df.to_csv(results_root / "predictions_all.csv.gz", index=False, compression="gzip")

    return results_df, learning_df, structure_df, preds_df


def _parse_args():
    parser = argparse.ArgumentParser(description="Sample-count sweep for HNN synthetic benchmark.")
    parser.add_argument(
        "--samples",
        type=int,
        nargs="+",
        help="Override sample counts (default: 5000 2500 1000 500 200 100).",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        help="Seeds to run (default: 1 2 3 4 5).",
    )
    parser.add_argument(
        "--device",
        type=str,
        help='Device for torch models (e.g., "cuda" or "cpu"). Defaults to notebook setting.',
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        default=str(RESULTS_ROOT),
        help="Output directory to store metrics and predictions.",
    )
    parser.add_argument(
        "--no-learning",
        action="store_true",
        help="Skip collecting learning curves to save time/memory.",
    )
    parser.add_argument(
        "--no-structures",
        action="store_true",
        help="Skip collecting structure metadata.",
    )
    parser.add_argument(
        "--no-predictions",
        action="store_true",
        help="Skip storing per-sample predictions.",
    )
    return parser.parse_args()


def main():
    args = _parse_args()

    settings = dict(BASE_SETTINGS)
    if args.seeds:
        settings["SEEDS"] = args.seeds
    if args.samples:
        settings["NUM_SAMPLES"] = args.samples[0]
    if args.device:
        settings["DEVICE"] = args.device

    sample_sizes = tuple(args.samples) if args.samples else DEFAULT_SAMPLE_SIZES
    results_root = Path(args.results_dir).resolve()

    results_df, learning_df, structure_df, preds_df = run_sample_sweep(
        sample_sizes=sample_sizes,
        base_settings=settings,
        results_root=results_root,
        collect_learning=not args.no_learning,
        collect_structures=not args.no_structures,
        collect_predictions=not args.no_predictions,
    )

    print("\nSweep complete.")
    if not results_df.empty:
        grouped = results_df.groupby(["num_samples", "model"])["test_mse"].mean().sort_index()
        print("Mean test MSE by sample count and model:")
        print(grouped)
    else:
        print("No results collected.")


if __name__ == "__main__":
    main()
