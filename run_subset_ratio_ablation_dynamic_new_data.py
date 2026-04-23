#!/usr/bin/env python3
"""
Run the syn_new_hnn_dynamic_new_data pipeline as a script while sweeping subset ratio.
The number of variables is fixed at 200 to match the notebook defaults.
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

from HNN_new.data_generation import generate_dataset
from HNN_new.fast_fast_mfcf import MFCF
from HNN_new.simple_hnn_builder import SimpleHNN, build_simple_hnn_from_cliques
from utils.utils_data import _split_data, build_similarity_matrices, set_seed
from utils.utils_training import _evaluate_models, _train_models, evaluate_regression

THIS_DIR = Path(__file__).resolve().parent
DEFAULT_SUBSET_RATIOS = tuple(np.linspace(0.05, 1.0, 8).round(3).tolist())

BASE_SETTINGS: Dict[str, Any] = {
    "SEEDS": list(range(1, 31)),
    # data generation
    "NUM_VARS": 200,
    "NUM_SAMPLES": 10000,
    "SUBSET_RATIO": 1.0,
    "SPARSITY": 0.15,
    "MAX_CLUSTER_SIZE": 8,
    "F_TYPE": "pairwise",
    "EDGE_PROB": 0.10,
    "GRAPH_TYPE": "erdos_renyi",
    # MFCF / graph-building
    "SIMILARITY": "spearman",
    "GRAPH_STRATEGIES": ["single", "median_split"],
    "KEEP_SIGN": True,
    "MFCF_THRESHOLD": 0.0,
    "MIN_CLIQUE_SIZE": 1,
    "MAX_CLIQUE_SIZE": 4,
    "COORDINATION_NUMBER": np.inf,
    # HNN
    "ACTIVATION": "relu",
    "DROPOUT": 0.0,
    "DEVICE": "cuda",
    "HNN_USE_SPARSE_MM": True,
    "HNN_LAYER_NORM": True,
    "HNN_INTERNAL_DROPOUT": 0.0,
    "HNN_READOUT_SELECTION": "all",
    "OPTIMIZER": "Adam",
    # Training
    "VAL_SIZE": 0.2,
    "TEST_SIZE": 0.2,
    "PATIENCE": 500,
    "EPOCHS": 500,
    "LR": 1e-3,
    "BATCH_SIZE": 2048,
}

RANDOM_TPR_GRID = (0.0, 0.25, 0.5, 0.75)
SHUFFLED_TPR_GRID = (0.0, 0.25, 0.5, 0.75)
OVERPARAM_FPR_GRID = (0.25, 0.5, 0.75)
OVERPARAM_TPR = 1.0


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


def _extract_cliques_from_meta(meta: Dict[str, Any] | None):
    if not meta or not isinstance(meta, dict):
        return None
    return meta.get("cliques")


def _edge_triangle_stats(meta: Dict[str, Any]) -> Tuple[int, float]:
    """
    Return (num_edges_without_triangles, fraction_without_triangles).
    """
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


def _connection_set_from_meta(meta: Dict[str, Any]) -> set[Tuple[int, int, int]]:
    conn_set = set()
    for layer_idx, conns in enumerate(meta.get("connections", [])):
        for src, dst in conns:
            conn_set.add((int(layer_idx), int(src), int(dst)))
    return conn_set


def _total_possible_connections(layer_sizes: Sequence[int]) -> int:
    return int(sum(int(layer_sizes[i]) * int(layer_sizes[i + 1]) for i in range(len(layer_sizes) - 1)))


def _compute_connection_metrics(
    conn_set: set[Tuple[int, int, int]],
    oracle_conn_set: set[Tuple[int, int, int]],
    total_possible: int,
) -> Dict[str, Any]:
    total_true = int(len(oracle_conn_set))
    total_false = int(total_possible - total_true)

    tp = int(len(conn_set & oracle_conn_set))
    fp = int(len(conn_set - oracle_conn_set))
    fn = int(total_true - tp)
    tn = int(total_false - fp)

    tpr = tp / total_true if total_true > 0 else np.nan
    fpr = fp / total_false if total_false > 0 else np.nan
    denom = tp + fp + fn
    jaccard = tp / denom if denom > 0 else np.nan

    return {
        "structure_tpr": float(tpr) if np.isfinite(tpr) else np.nan,
        "structure_fpr": float(fpr) if np.isfinite(fpr) else np.nan,
        "structure_jaccard": float(jaccard) if np.isfinite(jaccard) else np.nan,
        "structure_tp": tp,
        "structure_fp": fp,
        "structure_fn": fn,
        "structure_tn": tn,
        "structure_total_true": total_true,
        "structure_total_false": total_false,
        "structure_total_possible": total_possible,
        "structure_connection_count": int(len(conn_set)),
    }


def _full_connection_metrics(
    oracle_conn_set: set[Tuple[int, int, int]],
    total_possible: int,
) -> Dict[str, Any]:
    total_true = int(len(oracle_conn_set))
    total_false = int(total_possible - total_true)
    tpr = 1.0 if total_true > 0 else np.nan
    fpr = 1.0 if total_false > 0 else np.nan
    jaccard = total_true / total_possible if total_possible > 0 else np.nan
    return {
        "structure_tpr": float(tpr) if np.isfinite(tpr) else np.nan,
        "structure_fpr": float(fpr) if np.isfinite(fpr) else np.nan,
        "structure_jaccard": float(jaccard) if np.isfinite(jaccard) else np.nan,
        "structure_tp": total_true,
        "structure_fp": total_false,
        "structure_fn": 0,
        "structure_tn": 0,
        "structure_total_true": total_true,
        "structure_total_false": total_false,
        "structure_total_possible": total_possible,
        "structure_connection_count": total_possible,
    }


def _structure_entry(
    seed: int,
    label: str,
    meta: Dict[str, Any],
    num_samples: int,
    num_vars: int,
    subset_ratio: float,
    oracle_conn_set: set[Tuple[int, int, int]] | None = None,
    total_possible: int | None = None,
) -> Dict[str, Any]:
    edges_wo, frac = _edge_triangle_stats(meta)
    entry = {
        "num_samples": num_samples,
        "num_vars": num_vars,
        "subset_ratio": subset_ratio,
        "seed": seed,
        "model": label,
        "layer_sizes": meta.get("layer_sizes"),
        "connection_counts": [len(conn) for conn in meta.get("connections")],
        "connections": meta.get("connections"),
        "edges_wo_triangles": edges_wo,
        "edges_wo_triangles_frac": frac,
    }
    if oracle_conn_set is not None and total_possible is not None:
        entry.update(
            _compute_connection_metrics(
                _connection_set_from_meta(meta),
                oracle_conn_set,
                total_possible,
            )
        )
    return entry


def _get_signal_nodes(gt_coeffs: Dict[Tuple[int, ...], float] | None) -> set[int]:
    if not gt_coeffs:
        return set()
    nodes: set[int] = set()
    for key in gt_coeffs.keys():
        nodes.update(map(int, key))
    return nodes


# ---------------------- Diagnostics ----------------------
def compute_input_saliency(model, X, device, batch_size: int = 256):
    if model is None:
        return None
    model.eval()
    X_arr = X
    if hasattr(X, "detach"):
        X_arr = X.detach().cpu().numpy()
    n = X_arr.shape[0]
    num_features = X_arr.shape[1]
    saliency = torch.zeros(num_features, device=device)
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        xb = torch.as_tensor(X_arr[start:end], dtype=torch.float32, device=device)
        xb.requires_grad_(True)
        model.zero_grad()
        out = model(xb)
        if out.ndim > 1:
            out = out.view(out.shape[0], -1).sum(dim=1)
        out.sum().backward()
        if xb.grad is None:
            continue
        saliency += xb.grad.abs().sum(dim=0).detach()
    denom = float(n) if n > 0 else 1.0
    return (saliency / denom).detach().cpu().numpy()


def compute_ablation_curve(model, X, y, device, percents, batch_size: int = 512):
    if model is None:
        return []
    X_arr = X.detach().cpu().numpy() if hasattr(X, "detach") else np.asarray(X)
    y_arr = y.detach().cpu().numpy() if hasattr(y, "detach") else np.asarray(y)
    y_arr = y_arr.reshape(-1)
    num_features = X_arr.shape[1]
    saliency = compute_input_saliency(model, X_arr, device, batch_size=batch_size)
    if saliency is None or not np.isfinite(saliency).any() or float(np.sum(np.abs(saliency))) == 0.0:
        saliency = np.var(X_arr, axis=0)
    order = np.argsort(-np.abs(saliency))
    results = []
    model.eval()
    for pct in percents:
        k = int(round((pct / 100.0) * num_features))
        X_mod = X_arr.copy()
        if k > 0:
            X_mod[:, order[:k]] = 0.0
        preds = []
        with torch.no_grad():
            for start in range(0, X_mod.shape[0], batch_size):
                end = min(start + batch_size, X_mod.shape[0])
                xb = torch.as_tensor(X_mod[start:end], dtype=torch.float32, device=device)
                out = model(xb)
                preds.append(out.detach().cpu().numpy().reshape(-1))
        y_pred = np.concatenate(preds, axis=0)
        mse = float(np.mean((y_pred - y_arr) ** 2))
        results.append((float(pct), mse))
    return results


def compute_contribution_by_order(model, X, device, meta=None, batch_size: int = 512):
    if model is None or not hasattr(model, "sparse_layers"):
        return []
    model.eval()
    X_arr = X.detach().cpu().numpy() if hasattr(X, "detach") else np.asarray(X)
    if X_arr.size == 0:
        return []

    def _activations(xb):
        activations = []
        h = xb
        for idx, layer in enumerate(model.sparse_layers):
            h = layer(h)
            if getattr(model, "_use_layer_norm", False):
                h = model.layer_norms[idx](h)
            h = model.act(h)
            if getattr(model, "_use_dropout", False):
                h = model.dropout(h)
            activations.append(h)
        return activations

    contributions = []
    n = X_arr.shape[0]
    layer_std_sum = None
    layer_count = 0
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        xb = torch.as_tensor(X_arr[start:end], dtype=torch.float32, device=device)
        with torch.no_grad():
            acts = _activations(xb)
            if model.readout_mode == "last":
                out = model.last_linear(acts[-1])
                stds = [float(out.std().item())]
            else:
                stds = []
                for i, feats in enumerate(acts):
                    if model.readout_mode == "all":
                        agg = model.layer_aggregators[model._agg_indices[i]]
                        agg_out = agg(feats)
                    else:
                        mask = model._orphan_masks[i]
                        if mask.sum() == 0:
                            agg_out = torch.zeros(
                                feats.shape[0], 1, device=feats.device, dtype=feats.dtype
                            )
                        else:
                            agg_idx = model._agg_indices[i]
                            agg = model.layer_aggregators[agg_idx]
                            sel = feats[:, torch.from_numpy(mask).to(feats.device)]
                            agg_out = agg(sel)
                    stds.append(float(agg_out.std().item()))
        if layer_std_sum is None:
            layer_std_sum = np.array(stds, dtype=float)
        else:
            layer_std_sum += np.array(stds, dtype=float)
        layer_count += 1

    if layer_std_sum is None or layer_count == 0:
        return []
    layer_stds = layer_std_sum / layer_count

    if model.readout_mode == "last":
        weights = [1.0]
        if meta and isinstance(meta, dict) and "cliques" in meta:
            last_order = max(int(k) for k in meta["cliques"].keys())
        else:
            last_order = len(model.sparse_layers) + 1
        orders = [int(last_order)]
    else:
        weights = model.final_linear.weight.detach().abs().cpu().numpy()[0]
        orders = None
        if meta and isinstance(meta, dict) and "cliques" in meta:
            keys = sorted([int(k) for k in meta["cliques"].keys() if int(k) >= 2])
            if len(keys) >= len(layer_stds):
                orders = keys[: len(layer_stds)]
        if orders is None:
            orders = [int(i + 2) for i in range(len(layer_stds))]

    for order, std_val, w in zip(orders, layer_stds, weights):
        contributions.append({
            "order": int(order),
            "contribution": float(abs(w) * std_val),
        })
    return contributions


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


def _reconstruct_random_cliques(layer_sizes, connections):
    cliques = {}
    n_inputs = layer_sizes[0]
    cliques[1] = [(i,) for i in range(n_inputs)]

    for layer_idx, conns in enumerate(connections):
        prev_order = layer_idx + 1
        curr_order = layer_idx + 2
        n_dst = layer_sizes[layer_idx + 1]
        neuron_inputs = [set() for _ in range(n_dst)]
        for src, dst in conns:
            src_clique = cliques[prev_order][src]
            neuron_inputs[dst].update(src_clique)
        cliques[curr_order] = [tuple(sorted(s)) for s in neuron_inputs]
    return cliques


def _build_hnn_from_connections(layer_sizes, connections, setting, readout_mode):
    model = SimpleHNN(
        layer_sizes=layer_sizes,
        connections=connections,
        activation=setting["ACTIVATION"],
        device=setting["DEVICE"],
        use_sparse_mm=setting["HNN_USE_SPARSE_MM"],
        dropout=setting["HNN_INTERNAL_DROPOUT"],
        layer_norm=setting["HNN_LAYER_NORM"],
        readout_mode=readout_mode,
        out_dim=1,
    )
    meta = {
        "layer_sizes": layer_sizes,
        "connections": connections,
        "cliques": _reconstruct_random_cliques(layer_sizes, connections),
    }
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
    random_cliques = _reconstruct_random_cliques(layer_sizes, random_conns)
    meta = {"layer_sizes": layer_sizes, "connections": random_conns, "cliques": random_cliques}
    return model, meta


def _deranged_permutation(indices: Sequence[int], rng: np.random.Generator) -> np.ndarray:
    if len(indices) < 2:
        return np.asarray(indices)
    for _ in range(1000):
        perm = rng.permutation(indices)
        if all(int(p) != int(i) for p, i in zip(perm, indices)):
            return perm
    return np.asarray(list(indices[1:]) + [indices[0]])


def _build_input_shuffled_hnn(
    meta_data,
    readout_mode,
    setting,
    keep_ratio: float,
    rng: np.random.Generator | None = None,
):
    layer_sizes = meta_data["layer_sizes"]
    connections = meta_data["connections"]
    rng = rng or np.random.default_rng(setting["SEED"])
    keep_ratio = float(np.clip(keep_ratio, 0.0, 1.0))
    n_inputs = layer_sizes[0]

    perm = np.arange(n_inputs)
    keep_n = int(round(keep_ratio * n_inputs))
    if keep_n < n_inputs:
        keep_idx = set(rng.choice(n_inputs, size=keep_n, replace=False))
        remaining = [idx for idx in range(n_inputs) if idx not in keep_idx]
        if len(remaining) == 1 and keep_idx:
            swap_idx = next(iter(keep_idx))
            only_idx = remaining[0]
            perm[only_idx] = swap_idx
            perm[swap_idx] = only_idx
        else:
            shuffled_remaining = _deranged_permutation(remaining, rng)
            for orig, new in zip(remaining, shuffled_remaining):
                perm[orig] = new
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
    shuffled_cliques = _reconstruct_random_cliques(layer_sizes, shuffled)
    meta = {"layer_sizes": layer_sizes, "connections": shuffled, "cliques": shuffled_cliques}
    return model, meta


# ---------------------- Random grid sampling ----------------------
def _make_grid_rng(seed: int, tpr: float, fpr: float | None, salt: int) -> np.random.Generator:
    t_key = int(round(tpr * 1_000_000))
    f_key = int(round((fpr or 0.0) * 1_000_000))
    return np.random.default_rng(np.random.SeedSequence([seed, t_key, f_key, salt]))


def _sample_false_connections(
    in_dim: int,
    out_dim: int,
    oracle_set: set[Tuple[int, int]],
    n_false: int,
    rng: np.random.Generator,
) -> set[Tuple[int, int]]:
    if n_false <= 0:
        return set()

    total_possible = int(in_dim * out_dim)
    total_true = int(len(oracle_set))
    total_false = int(total_possible - total_true)
    if n_false > total_false:
        raise ValueError("Requested more false connections than available.")

    oracle_idx = np.fromiter(
        (int(src) * out_dim + int(dst) for src, dst in oracle_set),
        dtype=np.int64,
        count=total_true,
    )

    use_mask = total_possible <= 5_000_000 or n_false > int(total_false * 0.3)
    if use_mask:
        all_idx = np.arange(total_possible, dtype=np.int64)
        mask = np.ones(total_possible, dtype=bool)
        if oracle_idx.size > 0:
            mask[oracle_idx] = False
        candidates = all_idx[mask]
        chosen = rng.choice(candidates, size=n_false, replace=False) if n_false > 0 else np.array([], dtype=np.int64)
    else:
        oracle_idx_set = set(int(x) for x in oracle_idx)
        chosen_set = set()
        while len(chosen_set) < n_false:
            idx = int(rng.integers(0, total_possible))
            if idx in oracle_idx_set or idx in chosen_set:
                continue
            chosen_set.add(idx)
        chosen = np.fromiter(chosen_set, dtype=np.int64)

    return {(int(idx // out_dim), int(idx % out_dim)) for idx in chosen}


def _sample_layer_connections_iso(
    oracle_conns: Sequence[Tuple[int, int]],
    in_dim: int,
    out_dim: int,
    tpr_target: float,
    rng: np.random.Generator,
) -> List[Tuple[int, int]]:
    oracle_list = [(int(s), int(t)) for s, t in oracle_conns]
    total_true = len(oracle_list)
    if total_true == 0:
        return []

    tpr_target = float(np.clip(tpr_target, 0.0, 1.0))
    tp_target = int(round(tpr_target * total_true))
    if tp_target > total_true:
        tp_target = total_true

    tp_set = set()
    if tp_target > 0:
        idx = rng.choice(total_true, size=tp_target, replace=False)
        tp_set = {oracle_list[i] for i in idx}

    fp_target = total_true - tp_target
    total_possible = int(in_dim * out_dim)
    total_false = int(total_possible - total_true)
    if fp_target > total_false:
        fp_target = total_false
        tp_target = total_true - fp_target
        if tp_target < total_true:
            tp_set = {oracle_list[i] for i in rng.choice(total_true, size=tp_target, replace=False)}
    false_set = _sample_false_connections(in_dim, out_dim, set(oracle_list), fp_target, rng)
    return list(tp_set | false_set)


def _sample_layer_connections_underparam(
    oracle_conns: Sequence[Tuple[int, int]],
    tpr_target: float,
    rng: np.random.Generator,
) -> List[Tuple[int, int]]:
    oracle_list = [(int(s), int(t)) for s, t in oracle_conns]
    total_true = len(oracle_list)
    if total_true == 0:
        return []

    tpr_target = float(np.clip(tpr_target, 0.0, 1.0))
    tp_target = int(round(tpr_target * total_true))
    if tp_target > total_true:
        tp_target = total_true

    if tp_target <= 0:
        return []

    idx = rng.choice(total_true, size=tp_target, replace=False)
    return [oracle_list[i] for i in idx]


def _sample_layer_connections_overparam(
    oracle_conns: Sequence[Tuple[int, int]],
    in_dim: int,
    out_dim: int,
    tpr_target: float,
    fpr_target: float,
    rng: np.random.Generator,
) -> List[Tuple[int, int]]:
    oracle_list = [(int(s), int(t)) for s, t in oracle_conns]
    total_true = len(oracle_list)
    total_possible = int(in_dim * out_dim)
    total_false = int(total_possible - total_true)
    if total_true == 0:
        return []

    tpr_target = float(np.clip(tpr_target, 0.0, 1.0))
    fpr_target = float(np.clip(fpr_target, 0.0, 1.0))

    tp_target = int(round(tpr_target * total_true))
    if tp_target > total_true:
        tp_target = total_true
    fp_target = int(round(fpr_target * total_false))
    if fp_target < total_true - tp_target:
        raise ValueError("Overparam target has fewer false connections than iso-param baseline.")
    if fp_target > total_false:
        fp_target = total_false

    tp_set = set()
    if tp_target > 0:
        idx = rng.choice(total_true, size=tp_target, replace=False)
        tp_set = {oracle_list[i] for i in idx}

    false_set = _sample_false_connections(in_dim, out_dim, set(oracle_list), fp_target, rng)
    return list(tp_set | false_set)


def _build_iso_random_connections(
    oracle_meta: Dict[str, Any],
    tpr_target: float,
    rng: np.random.Generator,
) -> List[List[Tuple[int, int]]]:
    layer_sizes = oracle_meta["layer_sizes"]
    new_connections = []
    for layer_idx, oracle_conns in enumerate(oracle_meta["connections"]):
        in_dim = layer_sizes[layer_idx]
        out_dim = layer_sizes[layer_idx + 1]
        layer_conns = _sample_layer_connections_iso(oracle_conns, in_dim, out_dim, tpr_target, rng)
        new_connections.append(layer_conns)
    return new_connections


def _build_underparam_connections(
    oracle_meta: Dict[str, Any],
    tpr_target: float,
    rng: np.random.Generator,
) -> List[List[Tuple[int, int]]]:
    new_connections = []
    for oracle_conns in oracle_meta["connections"]:
        layer_conns = _sample_layer_connections_underparam(oracle_conns, tpr_target, rng)
        new_connections.append(layer_conns)
    return new_connections


def _build_overparam_connections(
    oracle_meta: Dict[str, Any],
    tpr_target: float,
    fpr_target: float,
    rng: np.random.Generator,
) -> List[List[Tuple[int, int]]]:
    layer_sizes = oracle_meta["layer_sizes"]
    new_connections = []
    for layer_idx, oracle_conns in enumerate(oracle_meta["connections"]):
        in_dim = layer_sizes[layer_idx]
        out_dim = layer_sizes[layer_idx + 1]
        layer_conns = _sample_layer_connections_overparam(
            oracle_conns, in_dim, out_dim, tpr_target, fpr_target, rng
        )
        new_connections.append(layer_conns)
    return new_connections


def _min_fpr_for_tpr(oracle_meta: Dict[str, Any], tpr_target: float) -> float:
    total_true = int(sum(len(conns) for conns in oracle_meta.get("connections", [])))
    total_possible = _total_possible_connections(oracle_meta["layer_sizes"])
    total_false = int(total_possible - total_true)
    if total_true == 0 or total_false == 0:
        return float("nan")
    tp_target = int(round(float(tpr_target) * total_true))
    fp_iso = total_true - tp_target
    return float(fp_iso / total_false)


class FairDenseMLP(nn.Module):
    def __init__(self, layer_sizes, activation="relu", dropout=0.0):
        super().__init__()
        self.layers = nn.ModuleList()
        self.act = getattr(torch, activation) if hasattr(torch, activation) else torch.tanh
        self.dropout = nn.Dropout(dropout)
        self.hidden_dims = []
        for i in range(len(layer_sizes) - 1):
            input_dim = layer_sizes[i]
            output_dim = layer_sizes[i + 1]
            self.layers.append(nn.Linear(input_dim, output_dim))
            self.hidden_dims.append(output_dim)
        total_feature_dim = sum(self.hidden_dims)
        self.final_readout = nn.Linear(total_feature_dim, 1)

    def forward(self, x, return_features=False):
        h = x
        all_layer_features = []
        for layer in self.layers:
            h = layer(h)
            h = self.act(h)
            h = self.dropout(h)
            all_layer_features.append(h)
        cat_features = torch.cat(all_layer_features, dim=1)
        if return_features:
            return cat_features
        return self.final_readout(cat_features).view(-1)


def _build_dense_mlp(meta, settings):
    widths = meta.get("layer_sizes")
    return FairDenseMLP(
        widths,
        activation=settings.get("ACTIVATION", "tanh"),
        dropout=settings.get("DROPOUT", 0.0),
    ).to(settings["DEVICE"])


def _build_comparison_mlp(input_dim: int, settings: Dict[str, Any], hidden_dim: int = 128, depth: int = 2):
    widths = [input_dim]
    hidden_depth = max(1, depth)
    widths.extend([hidden_dim] * hidden_depth)
    return FairDenseMLP(
        widths,
        activation=settings.get("ACTIVATION", "tanh"),
        dropout=settings.get("DROPOUT", 0.0),
    ).to(settings["DEVICE"])


# ---------------------- Baselines ----------------------
def _evaluate_random_forest(X_tr, y_tr, X_val, y_val, X_te, y_te, seed):
    y_tr = np.asarray(y_tr).ravel()
    y_val = np.asarray(y_val).ravel()
    y_te = np.asarray(y_te).ravel()
    rf = RandomForestRegressor(n_estimators=200, n_jobs=-1, random_state=seed)
    rf_start = time.time()
    rf.fit(X_tr, y_tr)
    rf_end = time.time()
    val_pred = rf.predict(X_val)
    test_pred = rf.predict(X_te)
    val_metrics = evaluate_regression(y_val, val_pred)
    test_metrics = evaluate_regression(y_te, test_pred)
    return [{
        "model": f"{seed}_RandomForest",
        "val_mse": val_metrics.get("mse"),
        "val_rmse": val_metrics.get("rmse"),
        "val_r2": val_metrics.get("r2"),
        "test_mse": test_metrics.get("mse"),
        "test_rmse": test_metrics.get("rmse"),
        "test_r2": test_metrics.get("r2"),
        "train_time": rf_end - rf_start,
        "n_params": None,
    }]


def _evaluate_xgboost(X_tr, y_tr, X_val, y_val, X_te, y_te, seed):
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
    val_pred = xgb.predict(X_val)
    test_pred = xgb.predict(X_te)
    val_metrics = evaluate_regression(y_val, val_pred)
    test_metrics = evaluate_regression(y_te, test_pred)
    return [{
        "model": f"{seed}_XGBoost",
        "val_mse": val_metrics.get("mse"),
        "val_rmse": val_metrics.get("rmse"),
        "val_r2": val_metrics.get("r2"),
        "test_mse": test_metrics.get("mse"),
        "test_rmse": test_metrics.get("rmse"),
        "test_r2": test_metrics.get("r2"),
        "train_time": xgb_end - xgb_start,
        "n_params": None,
    }]


# ---------------------- Pipeline ----------------------
def run_pipeline(
    base_settings: Dict[str, Any],
    results_dir: Path,
    save_config: bool = True,
    collect_learning: bool = True,
    collect_structures: bool = True,
) -> Tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
]:
    seeds = [int(s) for s in base_settings["SEEDS"]]
    num_samples = int(base_settings["NUM_SAMPLES"])
    num_vars = int(base_settings["NUM_VARS"])
    subset_ratio = float(base_settings["SUBSET_RATIO"])
    summary_frames = []
    learning_records = []
    structure_records = []
    clique_records = []
    layer_records = []
    rank_records = []
    saliency_records = []
    ablation_records = []
    contribution_records = []

    for seed in seeds:
        print(f"------------Training on seed {seed}--------------")
        learning_start = len(learning_records)
        structure_start = len(structure_records)
        clique_start = len(clique_records)
        layer_start = len(layer_records)
        rank_start = len(rank_records)
        saliency_start = len(saliency_records)
        ablation_start = len(ablation_records)
        contribution_start = len(contribution_records)
        seed_dir = results_dir / f"synthetic_{seed}"
        if save_config:
            seed_dir.mkdir(parents=True, exist_ok=True)
        seed_settings = dict(base_settings, SEED=seed)
        set_seed(seed)

        readout_mode = str(seed_settings.get("HNN_READOUT_SELECTION", "all")).lower()
        graph_strategies = seed_settings.get("GRAPH_STRATEGIES", ["single", "median_split", "bagging"])
        if isinstance(graph_strategies, str):
            graph_strategies = [graph_strategies]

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

        gt_coeffs = data["gt"].get("gt_coeffs", None)
        sr_phi = data["gt"].get("gt_feature_stable_rank", None)

        cliques = data["gt"]["selected_simplices"]
        cliques = {k: list(v) for k, v in cliques.items()}
        cliques[1] = [(i,) for i in range(X.shape[1])]

        X_tr, X_val, X_te, y_tr, y_val, y_te = _split_data(
            X,
            y,
            seed,
            val_size=seed_settings["VAL_SIZE"],
            test_size=seed_settings["TEST_SIZE"],
        )

        entries = []
        collected_structures = []
        structure_meta = []
        mfcf_cliques_by_model = {}

        for strategy in graph_strategies:
            graph_settings = dict(seed_settings, GRAPH_STRATEGY=strategy)
            sim, cov = build_similarity_matrices(X_tr, y_tr, graph_settings)
            simple_cliques = _collect_mfcf_cliques(sim, cov, graph_settings)

            hnn_model, hnn_meta = _build_hnn(
                simple_cliques,
                seed_settings,
                device=seed_settings["DEVICE"],
                readout_mode=readout_mode,
            )

            label = f"{seed}_{strategy}_HNN"
            entries.append((label, hnn_model, hnn_meta))
            mfcf_cliques_by_model[label] = simple_cliques

            if collect_structures:
                structure_meta.append((label, hnn_meta))

        oracle_cliques = dict(cliques)
        oracle_hnn, oracle_meta = build_simple_hnn_from_cliques(
            oracle_cliques,
            activation=seed_settings["ACTIVATION"],
            readout_mode="all",
            out_dim=1,
            use_sparse_mm=seed_settings["HNN_USE_SPARSE_MM"],
            dropout=seed_settings["HNN_INTERNAL_DROPOUT"],
            layer_norm=seed_settings["HNN_LAYER_NORM"],
            device=seed_settings["DEVICE"],
        )
        oracle_conn_set = _connection_set_from_meta(oracle_meta)
        total_possible = _total_possible_connections(oracle_meta["layer_sizes"])

        dense = _build_dense_mlp(oracle_meta, seed_settings)
        mlp_128 = _build_comparison_mlp(X_tr.shape[1], seed_settings, hidden_dim=128, depth=2)

        entries.extend([
            (f"{seed}_OracleHNN", oracle_hnn, oracle_meta),
            (f"{seed}_DenseMLP", dense, None),
            (f"{seed}_MLP128x128", mlp_128, None),
        ])
        if collect_structures:
            structure_meta.append((f"{seed}_OracleHNN", oracle_meta))

        for tpr in RANDOM_TPR_GRID:
            rng = _make_grid_rng(seed, float(tpr), None, salt=11)
            iso_conns = _build_iso_random_connections(oracle_meta, float(tpr), rng)
            iso_model, iso_meta = _build_hnn_from_connections(
                oracle_meta["layer_sizes"],
                iso_conns,
                seed_settings,
                readout_mode,
            )
            label = f"{seed}_RandomOracleHNN_tpr{float(tpr):.2f}"
            entries.append((label, iso_model, iso_meta))
            mfcf_cliques_by_model[label] = _extract_cliques_from_meta(iso_meta)
            if collect_structures:
                structure_meta.append((label, iso_meta))

        for tpr in RANDOM_TPR_GRID:
            rng = _make_grid_rng(seed, float(tpr), None, salt=23)
            under_conns = _build_underparam_connections(oracle_meta, float(tpr), rng)
            under_model, under_meta = _build_hnn_from_connections(
                oracle_meta["layer_sizes"],
                under_conns,
                seed_settings,
                readout_mode,
            )
            label = f"{seed}_UnderparamRandomOracleHNN_tpr{float(tpr):.2f}"
            entries.append((label, under_model, under_meta))
            mfcf_cliques_by_model[label] = _extract_cliques_from_meta(under_meta)
            if collect_structures:
                structure_meta.append((label, under_meta))

        for tpr in SHUFFLED_TPR_GRID:
            rng = _make_grid_rng(seed, float(tpr), None, salt=19)
            shuffled_model, shuffled_meta = _build_input_shuffled_hnn(
                meta_data=oracle_meta,
                readout_mode=readout_mode,
                setting=seed_settings,
                keep_ratio=float(tpr),
                rng=rng,
            )
            label = f"{seed}_ShuffledOracleHNN_tpr{float(tpr):.2f}"
            entries.append((label, shuffled_model, shuffled_meta))
            mfcf_cliques_by_model[label] = _extract_cliques_from_meta(shuffled_meta)
            if collect_structures:
                structure_meta.append((label, shuffled_meta))

        min_fpr = _min_fpr_for_tpr(oracle_meta, OVERPARAM_TPR)
        for fpr in OVERPARAM_FPR_GRID:
            if np.isfinite(min_fpr) and float(fpr) + 1e-9 < min_fpr:
                continue
            rng = _make_grid_rng(seed, OVERPARAM_TPR, float(fpr), salt=31)
            try:
                over_conns = _build_overparam_connections(oracle_meta, OVERPARAM_TPR, float(fpr), rng)
            except ValueError:
                continue
            over_model, over_meta = _build_hnn_from_connections(
                oracle_meta["layer_sizes"],
                over_conns,
                seed_settings,
                readout_mode,
            )
            label = f"{seed}_OverparamRandomOracleHNN_tpr{OVERPARAM_TPR:.2f}_fpr{float(fpr):.2f}"
            entries.append((label, over_model, over_meta))
            mfcf_cliques_by_model[label] = _extract_cliques_from_meta(over_meta)
            if collect_structures:
                structure_meta.append((label, over_meta))

        signal_nodes = _get_signal_nodes(gt_coeffs)
        meta_by_label = {label: meta for label, _, meta in entries}
        metrics_by_label: Dict[str, Dict[str, Any]] = {}
        for label, meta in meta_by_label.items():
            if meta and isinstance(meta, dict):
                metrics_by_label[label] = _compute_connection_metrics(
                    _connection_set_from_meta(meta),
                    oracle_conn_set,
                    total_possible,
                )
        metrics_by_label[f"{seed}_DenseMLP"] = _full_connection_metrics(
            oracle_conn_set,
            total_possible,
        )

        if collect_structures:
            for label, meta in structure_meta:
                collected_structures.append(
                    _structure_entry(
                        seed,
                        label,
                        meta,
                        num_samples,
                        num_vars,
                        subset_ratio,
                        oracle_conn_set=oracle_conn_set,
                        total_possible=total_possible,
                    )
                )

        trained = _train_models(
            entries,
            X_tr,
            y_tr,
            X_val,
            y_val,
            seed_settings,
            X_te=X_te,
            y_te=y_te,
            gt_coeffs=gt_coeffs,
        )
        eval_entries = [(l, m, h, t) for l, m, h, t in trained]

        model_summary = _evaluate_models(eval_entries, X_val, y_val, X_te, y_te, seed_settings)
        rf_rows = _evaluate_random_forest(X_tr, y_tr, X_val, y_val, X_te, y_te, seed)
        xgb_rows = _evaluate_xgboost(X_tr, y_tr, X_val, y_val, X_te, y_te, seed)
        model_summary.extend(rf_rows)
        model_summary.extend(xgb_rows)

        for row in model_summary:
            row["sr_phi"] = sr_phi
            row["seed"] = seed
            row["num_samples"] = num_samples
            row["num_vars"] = num_vars
            row["subset_ratio"] = subset_ratio
            row["oracle_cliques"] = oracle_cliques
            row["mfcf_cliques"] = mfcf_cliques_by_model.get(row["model"])
            row.update(metrics_by_label.get(row["model"], {}))

        if collect_learning:
            for label, model, history, _ in trained:
                train_curve = history.get("train_loss", [])
                val_curve = history.get("val_loss", [])
                test_curve = history.get("test_loss", [])
                test_r2_curve = history.get("test_r2", [])
                grad_curve = history.get("grad_norm", [])
                instab_curve = history.get("grad_instability", [])
                upd_curve = history.get("update_ratio", [])
                cos_curve = history.get("grad_cos", [])
                hess_curve = history.get("hessian_trace", [])
                rank_curve = history.get("stable_rank", [])

                epochs_tracked = min(
                    len(train_curve),
                    len(val_curve),
                    len(test_curve) if test_curve else len(train_curve),
                    len(test_r2_curve) if test_r2_curve else len(train_curve),
                    len(grad_curve),
                    len(instab_curve) if instab_curve else len(train_curve),
                    len(upd_curve) if upd_curve else len(train_curve),
                    len(cos_curve) if cos_curve else len(train_curve),
                    len(hess_curve) if hess_curve else len(train_curve),
                    len(rank_curve) if rank_curve else len(train_curve),
                )

                for offset in range(epochs_tracked):
                    learning_records.append({
                        "num_samples": num_samples,
                        "num_vars": num_vars,
                        "subset_ratio": subset_ratio,
                        "seed": seed,
                        "model": label,
                        "epoch": offset + 1,
                        "train_loss": train_curve[offset],
                        "val_loss": val_curve[offset],
                        "test_loss": test_curve[offset] if test_curve else np.nan,
                        "test_r2": test_r2_curve[offset] if test_r2_curve else np.nan,
                        "grad_norm": grad_curve[offset],
                        "grad_instability": instab_curve[offset] if instab_curve else np.nan,
                        "update_ratio": upd_curve[offset] if upd_curve else np.nan,
                        "grad_cos": cos_curve[offset] if cos_curve else np.nan,
                        "hessian_trace": hess_curve[offset] if hess_curve else np.nan,
                        "stable_rank": rank_curve[offset] if rank_curve else np.nan,
                    })

                clique_hist = history.get("clique_history", {})
                if clique_hist:
                    for _, data_dict in clique_hist.items():
                        c_name = data_dict["name"]
                        c_alpha = data_dict["true_alpha"]
                        weight_curve = data_dict["history"]

                        for i, w in enumerate(weight_curve):
                            clique_records.append({
                                "num_samples": num_samples,
                                "num_vars": num_vars,
                                "subset_ratio": subset_ratio,
                                "seed": seed,
                                "model": label,
                                "clique_name": c_name,
                                "true_alpha": c_alpha,
                                "epoch": i + 1,
                                "weight_mag": abs(w),
                            })

                layer_hist = history.get("layer_weight_stats", {})
                if layer_hist:
                    for order, stats in layer_hist.items():
                        correct_curve = stats.get("correct", [])
                        false_curve = stats.get("false", [])
                        max_len = max(len(correct_curve), len(false_curve))
                        for i in range(max_len):
                            layer_records.append({
                                "num_samples": num_samples,
                                "num_vars": num_vars,
                                "subset_ratio": subset_ratio,
                                "seed": seed,
                                "model": label,
                                "layer_order": order,
                                "epoch": i + 1,
                                "correct_mean_abs": correct_curve[i] if i < len(correct_curve) else np.nan,
                                "false_mean_abs": false_curve[i] if i < len(false_curve) else np.nan,
                            })

                rank_hist = history.get("rank_corr", {})
                if rank_hist:
                    for order, corr_curve in rank_hist.items():
                        for i, corr in enumerate(corr_curve):
                            rank_records.append({
                                "num_samples": num_samples,
                                "num_vars": num_vars,
                                "subset_ratio": subset_ratio,
                                "seed": seed,
                                "model": label,
                                "order": str(order),
                                "epoch": i + 1,
                                "spearman": corr,
                            })

                saliency = compute_input_saliency(model, X_te, seed_settings["DEVICE"])
                if saliency is not None:
                    norm = float(np.sum(saliency))
                    if norm > 0:
                        saliency = saliency / norm
                    for feat_idx, s in enumerate(saliency):
                        saliency_records.append({
                            "num_samples": num_samples,
                            "num_vars": num_vars,
                            "subset_ratio": subset_ratio,
                            "seed": seed,
                            "model": label,
                            "feature": int(feat_idx),
                            "saliency": float(s),
                            "is_signal": int(feat_idx in signal_nodes),
                        })

                percents = list(np.linspace(0, 100, 21))
                ablation = compute_ablation_curve(model, X_te, y_te, seed_settings["DEVICE"], percents)
                for pct, mse in ablation:
                    ablation_records.append({
                        "num_samples": num_samples,
                        "num_vars": num_vars,
                        "subset_ratio": subset_ratio,
                        "seed": seed,
                        "model": label,
                        "pct_pruned": float(pct),
                        "mse": float(mse),
                    })

        for label, model, _, _ in trained:
            meta = meta_by_label.get(label)
            contrib = compute_contribution_by_order(model, X_te, seed_settings["DEVICE"], meta=meta)
            for row in contrib:
                contribution_records.append({
                    "num_samples": num_samples,
                    "num_vars": num_vars,
                    "subset_ratio": subset_ratio,
                    "seed": seed,
                    "model": label,
                    **row,
                })

        if collect_structures:
            structure_records.extend(collected_structures)

        df = pd.DataFrame(model_summary)
        summary_frames.append(df)

        if save_config:
            df.to_csv(seed_dir / "results.csv", index=False)
            (seed_dir / "config.json").write_text(json.dumps(seed_settings, indent=2))
            _save_df(df, seed_dir, "results_df")
            seed_learning_df = pd.DataFrame(learning_records[learning_start:])
            seed_structure_df = pd.DataFrame(structure_records[structure_start:])
            seed_clique_df = pd.DataFrame(clique_records[clique_start:])
            seed_layer_df = pd.DataFrame(layer_records[layer_start:])
            seed_rank_df = pd.DataFrame(rank_records[rank_start:])
            seed_saliency_df = pd.DataFrame(saliency_records[saliency_start:])
            seed_ablation_df = pd.DataFrame(ablation_records[ablation_start:])
            seed_contribution_df = pd.DataFrame(
                contribution_records[contribution_start:],
                columns=["num_samples", "num_vars", "subset_ratio", "seed", "model", "order", "contribution"],
            )
            _save_df(seed_learning_df, seed_dir, "learning_df")
            _save_df(seed_structure_df, seed_dir, "structure_df")
            _save_df(seed_clique_df, seed_dir, "clique_df")
            _save_df(seed_layer_df, seed_dir, "layer_df")
            _save_df(seed_rank_df, seed_dir, "rank_df")
            _save_df(seed_saliency_df, seed_dir, "saliency_df")
            _save_df(seed_ablation_df, seed_dir, "ablation_df")
            _save_df(seed_contribution_df, seed_dir, "contribution_df")

    last_results_df = pd.concat(summary_frames, ignore_index=True)
    last_learning_df = pd.DataFrame(learning_records)
    last_structure_df = pd.DataFrame(structure_records)
    last_clique_df = pd.DataFrame(clique_records)
    last_layer_df = pd.DataFrame(layer_records)
    last_rank_df = pd.DataFrame(rank_records)
    last_saliency_df = pd.DataFrame(saliency_records)
    last_ablation_df = pd.DataFrame(ablation_records)
    last_contribution_df = pd.DataFrame(
        contribution_records,
        columns=["num_samples", "num_vars", "subset_ratio", "seed", "model", "order", "contribution"],
    )

    return (
        last_results_df,
        last_learning_df,
        last_structure_df,
        last_clique_df,
        last_layer_df,
        last_rank_df,
        last_saliency_df,
        last_ablation_df,
        last_contribution_df,
    )


def _save_df(df: pd.DataFrame, out_dir: Path, name: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_pickle(out_dir / f"{name}.pkl")


def main() -> int:
    parser = argparse.ArgumentParser(description="Subset ratio sweep for syn_new_hnn_dynamic_new_data.")
    parser.add_argument(
        "--subset-ratios",
        type=float,
        nargs="+",
        default=list(DEFAULT_SUBSET_RATIOS),
        help="List of subset ratios to sweep.",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=None,
        help="Override seeds (e.g., --seeds 9 10).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Override device (e.g., cpu or cuda).",
    )
    args = parser.parse_args()

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_root = THIS_DIR / f"{Path(__file__).stem}_{timestamp}"
    output_root.mkdir(parents=True, exist_ok=True)

    for subset_ratio in args.subset_ratios:
        settings = dict(BASE_SETTINGS)
        settings["SUBSET_RATIO"] = float(subset_ratio)
        settings["NUM_VARS"] = 200
        if args.seeds is not None:
            settings["SEEDS"] = list(args.seeds)
        if args.device is not None:
            settings["DEVICE"] = args.device

        ratio_tag = f"{float(subset_ratio):.3f}"
        ratio_dir = output_root / f"subset_ratio_{ratio_tag}"
        ratio_dir.mkdir(parents=True, exist_ok=True)

        (
            results_df,
            learning_df,
            structure_df,
            clique_df,
            layer_df,
            rank_df,
            saliency_df,
            ablation_df,
            contribution_df,
        ) = run_pipeline(settings, results_dir=ratio_dir)

        _save_df(results_df, ratio_dir, "results_df")
        _save_df(learning_df, ratio_dir, "learning_df")
        _save_df(structure_df, ratio_dir, "structure_df")
        _save_df(clique_df, ratio_dir, "clique_df")
        _save_df(layer_df, ratio_dir, "layer_df")
        _save_df(rank_df, ratio_dir, "rank_df")
        _save_df(saliency_df, ratio_dir, "saliency_df")
        _save_df(ablation_df, ratio_dir, "ablation_df")
        _save_df(contribution_df, ratio_dir, "contribution_df")

    print(f"Saved outputs to {output_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
