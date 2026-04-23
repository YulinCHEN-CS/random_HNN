#!/usr/bin/env python3
"""
Run the syn_new_hnn_dynamic_new_data pipeline as a script while sweeping sample size.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from HNN_new.data_generation import generate_dataset
from HNN_new.fast_fast_mfcf import MFCF
from HNN_new.simple_hnn_builder import SimpleHNN, build_simple_hnn_from_cliques
from utils.utils_data import _split_data, set_seed
from utils.utils_training import _evaluate_models, _train_models, evaluate_regression
from tabpfn import TabPFNRegressor

THIS_DIR = Path(__file__).resolve().parent
# ADDED: make the vendored RTDL package importable from this script.
RTDL_ROOT = THIS_DIR / "rtdl"
if RTDL_ROOT.exists() and str(RTDL_ROOT) not in sys.path:
    sys.path.insert(0, str(RTDL_ROOT))
try:
    # ADDED: local RTDL FT-Transformer implementation used by FT baselines.
    import rtdl
except ImportError:
    rtdl = None


DEFAULT_SAMPLE_SIZES = (50, 500, 1000, 5000, 10000, 25000, 50000)
DEFAULT_MLP_L1_LAMBDA_GRID = (0.0, 1e-5, 1e-4, 1e-3, 1e-2, 0.1, 1.0)

BASE_SETTINGS: Dict[str, Any] = {
    "SEEDS": list(range(1, 31)),
    # data generation
    "NUM_VARS": 50,
    "NUM_SAMPLES": 800,
    "SUBSET_RATIO": 1.0,
    "SPARSITY": 0.15,
    "MAX_CLUSTER_SIZE": 8,
    "F_TYPE": "pairwise",
    "EDGE_PROB": 0.10,
    "GRAPH_TYPE": "erdos_renyi",
    "INDEPENDENT_X": False,
    # MFCF / graph-building
    "SIMILARITY": "spearman",
    "GRAPH_STRATEGIES": ["median_split"],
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
    "MLP_L1_LAMBDA_GRID": list(DEFAULT_MLP_L1_LAMBDA_GRID),
    # Training
    "VAL_SIZE": 0.2,
    "TEST_SIZE": 0.2,
    "PATIENCE": 500,
    "EPOCHS": 500,
    "LR": 1e-3,
    "BATCH_SIZE": 2048,
}

RANDOM_TPR_GRID = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
OVERPARAM_FPR_GRID = (2.0, 5.0, 10.0, 30.0, 50.0, 100.0, 200.0, 500.0, 1000.0, 5000.0, 10000.0)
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


# ADDED: oracle sparse FT-Transformer mask helpers.
def simplices_to_adjacency(selected_simplices, n_features: int) -> torch.Tensor:
    adjacency = torch.zeros((int(n_features), int(n_features)), dtype=torch.bool)
    if not selected_simplices:
        adjacency.fill_diagonal_(True)
        return adjacency

    for order, simplices in selected_simplices.items():
        if int(order) < 2:
            continue
        for simplex in simplices:
            simplex = [int(idx) for idx in simplex]
            for i in range(len(simplex)):
                for j in range(i + 1, len(simplex)):
                    u = simplex[i]
                    v = simplex[j]
                    adjacency[u, v] = True
                    adjacency[v, u] = True

    adjacency.fill_diagonal_(True)
    return adjacency


# ADDED: convert pairwise feature adjacency into an additive FT-Transformer token mask.
def adjacency_to_token_mask(adjacency: torch.Tensor, mask_value: float = -1e9) -> torch.Tensor:
    num_features = int(adjacency.shape[0])
    mask = torch.zeros((num_features + 1, num_features + 1), dtype=torch.float32)
    feature_mask = torch.full((num_features, num_features), float(mask_value), dtype=torch.float32)
    feature_mask = torch.where(adjacency, torch.zeros_like(feature_mask), feature_mask)
    mask[:num_features, :num_features] = feature_mask
    # ADDED: keep the CLS token fully connected.
    mask[num_features, :] = 0.0
    mask[:, num_features] = 0.0
    return mask


# ADDED: one-shot helper used when constructing the OracleFTT baseline.
def build_oracle_attn_mask(selected_simplices, n_features: int) -> torch.Tensor:
    adjacency = simplices_to_adjacency(selected_simplices, n_features)
    return adjacency_to_token_mask(adjacency)


def sample_random_iso_adjacency(
    oracle_adjacency: torch.Tensor,
    tpr_target: float,
    rng: np.random.Generator,
) -> torch.Tensor:
    oracle_adjacency = oracle_adjacency.bool()
    n = int(oracle_adjacency.shape[0])

    true_edges = []
    false_edges = []

    for i in range(n):
        for j in range(i + 1, n):
            if oracle_adjacency[i, j]:
                true_edges.append((i, j))
            else:
                false_edges.append((i, j))

    n_true = len(true_edges)
    n_keep_true = int(round(tpr_target * n_true))
    n_add_false = n_true - n_keep_true

    keep_idx = rng.choice(n_true, size=n_keep_true, replace=False)
    kept_true = [true_edges[int(i)] for i in keep_idx]

    false_idx = rng.choice(len(false_edges), size=n_add_false, replace=False)
    added_false = [false_edges[int(i)] for i in false_idx]

    adj = torch.zeros((n, n), dtype=torch.bool)

    for i, j in kept_true:
        adj[i, j] = True
        adj[j, i] = True

    for i, j in added_false:
        adj[i, j] = True
        adj[j, i] = True

    adj.fill_diagonal_(True)
    return adj


def build_random_iso_attn_mask(
    oracle_adjacency: torch.Tensor,
    tpr_target: float,
    rng: np.random.Generator,
):
    rand_adj = sample_random_iso_adjacency(
        oracle_adjacency,
        tpr_target,
        rng,
    )
    return adjacency_to_token_mask(rand_adj)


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
    oracle_conn_set: set[Tuple[int, int, int]] | None = None,
    total_possible: int | None = None,
) -> Dict[str, Any]:
    edges_wo, frac = _edge_triangle_stats(meta)
    entry = {
        "num_samples": num_samples,
        "num_vars": num_vars,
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


def _sample_false_connections_global(
    layer_sizes: Sequence[int],
    oracle_set: set[Tuple[int, int, int]],
    n_false: int,
    rng: np.random.Generator,
) -> set[Tuple[int, int, int]]:
    if n_false <= 0 or len(layer_sizes) < 2:
        return set()

    layer_spans = [int(layer_sizes[i]) * int(layer_sizes[i + 1]) for i in range(len(layer_sizes) - 1)]
    if not layer_spans:
        return set()
    layer_ends = np.cumsum(np.asarray(layer_spans, dtype=np.int64))
    total_possible = int(layer_ends[-1])
    total_true = int(len(oracle_set))
    total_false = int(total_possible - total_true)
    if total_false <= 0:
        return set()
    n_false = min(int(n_false), total_false)

    oracle_idx = np.fromiter(
        (
            int(layer_ends[layer_idx - 1] if layer_idx > 0 else 0)
            + int(src) * int(layer_sizes[layer_idx + 1])
            + int(dst)
            for layer_idx, src, dst in oracle_set
        ),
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

    sampled: set[Tuple[int, int, int]] = set()
    for idx in chosen:
        idx_int = int(idx)
        layer_idx = int(np.searchsorted(layer_ends, idx_int, side="right"))
        layer_start = int(layer_ends[layer_idx - 1]) if layer_idx > 0 else 0
        local_idx = idx_int - layer_start
        out_dim = int(layer_sizes[layer_idx + 1])
        sampled.add((layer_idx, int(local_idx // out_dim), int(local_idx % out_dim)))
    return sampled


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
    fpr_target: float,
    rng: np.random.Generator,
) -> List[List[Tuple[int, int]]]:
    layer_sizes = oracle_meta["layer_sizes"]
    n_layers = len(layer_sizes) - 1
    oracle_conn_set = _connection_set_from_meta(oracle_meta)
    total_true = int(len(oracle_conn_set))
    if total_true == 0:
        return [[] for _ in range(n_layers)]

    n_added = int(round(max(float(fpr_target), 0.0) * total_true))
    sampled_false = _sample_false_connections_global(layer_sizes, oracle_conn_set, n_added, rng)
    combined = set(oracle_conn_set)
    combined.update(sampled_false)

    new_connections: List[List[Tuple[int, int]]] = [[] for _ in range(n_layers)]
    for layer_idx, src, dst in combined:
        new_connections[int(layer_idx)].append((int(src), int(dst)))
    for layer_idx in range(n_layers):
        new_connections[layer_idx].sort()
    return new_connections


class DenseMatchedMLP(nn.Module):
    """Dense MLP with widths matched to the HNN layer sizes and per-layer readouts."""

    def __init__(self, layer_sizes, activation="relu", dropout=0.0):
        super().__init__()
        self.layers = nn.ModuleList()
        self.readouts = nn.ModuleList()
        self.act = getattr(torch, activation) if hasattr(torch, activation) else torch.tanh
        self.dropout = nn.Dropout(dropout)
        for i in range(len(layer_sizes) - 1):
            input_dim = layer_sizes[i]
            output_dim = layer_sizes[i + 1]
            self.layers.append(nn.Linear(input_dim, output_dim))
            self.readouts.append(nn.Linear(output_dim, 1))
        self.final_combine = nn.Linear(len(layer_sizes) - 1, 1)

    def forward(self, x, return_features=False):
        h = x
        readout_outputs = []
        activations = []
        for layer, readout in zip(self.layers, self.readouts):
            h = self.act(layer(h))
            h = self.dropout(h)
            activations.append(h)
            readout_outputs.append(readout(h))
        if return_features:
            return torch.cat(activations, dim=1) if activations else h
        cat = torch.cat(readout_outputs, dim=1)
        return self.final_combine(cat).view(-1)


class DenseMatchedPlainMLP(nn.Module):
    """Dense MLP with matched widths and a single terminal predictor."""

    def __init__(self, layer_sizes, activation="relu", dropout=0.0):
        super().__init__()
        self.layers = nn.ModuleList()
        self.act = getattr(torch, activation) if hasattr(torch, activation) else torch.tanh
        self.dropout = nn.Dropout(dropout)
        for i in range(len(layer_sizes) - 1):
            input_dim = layer_sizes[i]
            output_dim = layer_sizes[i + 1]
            self.layers.append(nn.Linear(input_dim, output_dim))
        self.final_head = nn.Linear(layer_sizes[-1], 1)

    def forward(self, x, return_features=False):
        h = x
        for layer in self.layers:
            h = self.act(layer(h))
            h = self.dropout(h)
        if return_features:
            return h
        return self.final_head(h).view(-1)


class Dense128x128PlainMLP(nn.Module):
    """Two-hidden-layer (128x128) dense MLP with a single terminal predictor."""

    def __init__(self, input_dim: int, activation="relu", dropout=0.0):
        super().__init__()
        self.layers = nn.ModuleList([
            nn.Linear(int(input_dim), 128),
            nn.Linear(128, 128),
        ])
        self.act = getattr(torch, activation) if hasattr(torch, activation) else torch.tanh
        self.dropout = nn.Dropout(dropout)
        self.final_head = nn.Linear(128, 1)

    def forward(self, x, return_features=False):
        h = x
        for layer in self.layers:
            h = self.act(layer(h))
            h = self.dropout(h)
        if return_features:
            return h
        return self.final_head(h).view(-1)


class FTTransformerBaseline(nn.Module):
    """Adapter around RTDL FT-Transformer for the existing regression trainer."""

    # MODIFIED: allow passing an optional oracle attention mask into RTDL FT-Transformer.
    def __init__(self, input_dim: int, attn_mask: torch.Tensor | None = None):
        super().__init__()
        if rtdl is None:
            raise ImportError(
                "FT-Transformer baselines require the vendored `rtdl/` package, "
                "which is not included in this public export."
            )
        self.backbone = rtdl.FTTransformer.make_default(
            n_num_features=int(input_dim),
            cat_cardinalities=None,
            d_out=1,
            attn_mask=attn_mask,
        )

    def _forward_backbone(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.backbone.feature_tokenizer(x, None)
        tokens = self.backbone.cls_token(tokens)
        transformer = self.backbone.transformer

        for layer_idx, layer in enumerate(transformer.blocks):
            query_idx = (
                transformer.last_layer_query_idx
                if layer_idx + 1 == len(transformer.blocks)
                else None
            )
            # ADDED: mirror RTDL's oracle sparse attention mask handling in the wrapper path.
            attn_mask = transformer.attn_mask
            if attn_mask is not None and query_idx is not None:
                attn_mask = attn_mask[query_idx, :]
            residual = transformer._start_residual(layer, "attention", tokens)
            residual, _ = layer["attention"](
                residual if query_idx is None else residual[:, query_idx],
                residual,
                *transformer._get_kv_compressions(layer),
                attn_mask=attn_mask,
            )
            if query_idx is not None:
                tokens = tokens[:, query_idx]
            tokens = transformer._end_residual(layer, "attention", tokens, residual)

            residual = transformer._start_residual(layer, "ffn", tokens)
            residual = layer["ffn"](residual)
            tokens = transformer._end_residual(layer, "ffn", tokens, residual)
            tokens = layer["output"](tokens)

        features = tokens[:, -1]
        features = transformer.head.normalization(features)
        features = transformer.head.activation(features)
        return features

    def forward(self, x, return_features=False):
        if return_features == "per_layer":
            raise TypeError("Per-layer features are not exposed for FTTransformerBaseline.")
        features = self._forward_backbone(x)
        if return_features:
            return features
        return self.backbone.transformer.head.linear(features).view(-1)


def _build_dense_mlp(meta, settings):
    widths = meta.get("layer_sizes")
    return DenseMatchedMLP(
        widths,
        activation=settings.get("ACTIVATION", "tanh"),
        dropout=settings.get("DROPOUT", 0.0),
    ).to(settings["DEVICE"])


def _build_dense_plain_mlp(meta, settings):
    widths = meta.get("layer_sizes")
    return DenseMatchedPlainMLP(
        widths,
        activation=settings.get("ACTIVATION", "tanh"),
        dropout=settings.get("DROPOUT", 0.0),
    ).to(settings["DEVICE"])


def _build_dense_128x128_plain_mlp(input_dim: int, settings: Dict[str, Any]):
    return Dense128x128PlainMLP(
        input_dim=input_dim,
        activation=settings.get("ACTIVATION", "tanh"),
        dropout=settings.get("DROPOUT", 0.0),
    ).to(settings["DEVICE"])


def _build_ft_transformer(input_dim: int, settings: Dict[str, Any]):
    return FTTransformerBaseline(input_dim=int(input_dim)).to(settings["DEVICE"])


# ADDED: OracleFTT uses the true simplices to sparsify FT-Transformer attention.
def _build_oracle_ft_transformer(selected_simplices, input_dim: int, settings: Dict[str, Any]):
    oracle_attn_mask = build_oracle_attn_mask(selected_simplices, int(input_dim))
    return FTTransformerBaseline(
        input_dim=int(input_dim),
        attn_mask=oracle_attn_mask,
    ).to(settings["DEVICE"])


def _build_random_iso_ft_transformer(
    oracle_adjacency,
    input_dim,
    tpr_target,
    rng,
    settings,
):
    attn_mask = build_random_iso_attn_mask(
        oracle_adjacency,
        tpr_target,
        rng,
    )

    return FTTransformerBaseline(
        input_dim=int(input_dim),
        attn_mask=attn_mask,
    ).to(settings["DEVICE"])


def _mlp_l1_settings(settings: Dict[str, Any], l1_lambda: float) -> Dict[str, Any]:
    cfg = dict(settings)
    cfg["L1_LAMBDA"] = float(l1_lambda)
    cfg["L1_SCOPE"] = "pre_activation"
    cfg["L1_INCLUDE_BIAS"] = False
    return cfg


def _format_lambda(value: float) -> str:
    s = f"{float(value):.12g}".replace("+", "")
    return s.replace("-", "m").replace(".", "p")


def _clone_state_dict(model: nn.Module) -> Dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def _iter_pre_activation_weights(model: nn.Module):
    if hasattr(model, "layers") and isinstance(getattr(model, "layers"), nn.ModuleList):
        for idx, layer in enumerate(model.layers):
            weight = getattr(layer, "weight", None)
            if isinstance(weight, torch.Tensor):
                yield int(idx), f"layers.{idx}.weight", weight
        return

    if hasattr(model, "sparse_layers") and isinstance(getattr(model, "sparse_layers"), nn.ModuleList):
        for idx, layer in enumerate(model.sparse_layers):
            weight = getattr(layer, "weight", None)
            if isinstance(weight, torch.Tensor):
                yield int(idx), f"sparse_layers.{idx}.weight", weight


def _collect_pre_activation_weight_rows(
    seed: int,
    model_label: str,
    model: nn.Module,
    model_info: Dict[str, Any] | None = None,
) -> List[Dict[str, Any]]:
    base = {"seed": int(seed), "model": model_label}
    if model_info:
        base.update(model_info)

    rows: List[Dict[str, Any]] = []
    for layer_idx, layer_name, weight in _iter_pre_activation_weights(model):
        flat = weight.detach().cpu().to(torch.float32).reshape(-1)
        values = flat.numpy().copy()
        abs_values = np.abs(values)
        rows.append(
            {
                **base,
                "layer_index": int(layer_idx),
                "layer_name": layer_name,
                "weight_shape": list(weight.shape),
                "num_weights": int(values.size),
                "num_nonzero": int(np.count_nonzero(values)),
                "weight_mean": float(values.mean()) if values.size else np.nan,
                "weight_std": float(values.std()) if values.size else np.nan,
                "weight_abs_mean": float(abs_values.mean()) if values.size else np.nan,
                "weight_abs_std": float(abs_values.std()) if values.size else np.nan,
                "weight_values": values,
            }
        )
    return rows


def _pack_predictions(model_label, seed, split, y_true, y_pred):
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)
    return [
        {
            "seed": int(seed),
            "model": model_label,
            "split": split,
            "row_idx": int(i),
            "y_true": float(t),
            "y_pred": float(p),
        }
        for i, (t, p) in enumerate(zip(y_true, y_pred))
    ]


def _parse_models(arg: str) -> List[str]:
    return [x.strip().lower() for x in arg.split(",") if x.strip()]


def _run_tabpfn_inference(
    label: str,
    seed: int,
    settings: Dict[str, Any],
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    collect_predictions: bool = True,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    if TabPFNRegressor is None:
        raise ImportError(f"tabpfn import failed")

    use_cuda_metrics = bool(torch.cuda.is_available() and str(settings.get("DEVICE", "cpu")).startswith("cuda"))
    tabpfn_device = "cuda" if use_cuda_metrics else "cpu"

    X_tr_np = np.asarray(X_tr)
    X_val_np = np.asarray(X_val)
    X_te_np = np.asarray(X_te)
    y_tr_np = np.asarray(y_tr).reshape(-1)
    y_val_np = np.asarray(y_val).reshape(-1)
    y_te_np = np.asarray(y_te).reshape(-1)

    if use_cuda_metrics:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        mem_alloc_start_mb = float(torch.cuda.memory_allocated() / (1024 ** 2))
        mem_reserved_start_mb = float(torch.cuda.memory_reserved() / (1024 ** 2))
    else:
        mem_alloc_start_mb = float("nan")
        mem_reserved_start_mb = float("nan")

    start_time = time.perf_counter()
    model = TabPFNRegressor(
        device=tabpfn_device,
        random_state=int(seed),
        n_preprocessing_jobs=1,
    )
    # Uses pretrained weights; fit prepares dataset-specific inference context.
    model.fit(X_tr_np, y_tr_np)
    val_pred = np.asarray(model.predict(X_val_np)).reshape(-1)
    test_pred = np.asarray(model.predict(X_te_np)).reshape(-1)
    if collect_predictions:
        train_pred = np.asarray(model.predict(X_tr_np)).reshape(-1)
    if use_cuda_metrics:
        torch.cuda.synchronize()
    infer_time = time.perf_counter() - start_time

    if use_cuda_metrics:
        mem_alloc_end_mb = float(torch.cuda.memory_allocated() / (1024 ** 2))
        mem_reserved_end_mb = float(torch.cuda.memory_reserved() / (1024 ** 2))
        mem_peak_alloc_mb = float(torch.cuda.max_memory_allocated() / (1024 ** 2))
        mem_peak_reserved_mb = float(torch.cuda.max_memory_reserved() / (1024 ** 2))
    else:
        mem_alloc_end_mb = float("nan")
        mem_reserved_end_mb = float("nan")
        mem_peak_alloc_mb = float("nan")
        mem_peak_reserved_mb = float("nan")

    val_metrics = evaluate_regression(y_val_np, val_pred)
    test_metrics = evaluate_regression(y_te_np, test_pred)
    row = {
        "model": label,
        "val_mse": val_metrics.get("mse"),
        "val_rmse": val_metrics.get("rmse"),
        "val_r2": val_metrics.get("r2"),
        "test_mse": test_metrics.get("mse"),
        "test_rmse": test_metrics.get("rmse"),
        "test_r2": test_metrics.get("r2"),
        "train_time": float(infer_time),
        "gpu_mem_alloc_start_mb": mem_alloc_start_mb,
        "gpu_mem_reserved_start_mb": mem_reserved_start_mb,
        "gpu_mem_alloc_end_mb": mem_alloc_end_mb,
        "gpu_mem_reserved_end_mb": mem_reserved_end_mb,
        "gpu_mem_peak_alloc_mb": mem_peak_alloc_mb,
        "gpu_mem_peak_reserved_mb": mem_peak_reserved_mb,
        "n_params": np.nan,
    }

    preds: List[Dict[str, Any]] = []
    if collect_predictions:
        preds.extend(_pack_predictions(label, seed, "train", y_tr_np, train_pred))
        preds.extend(_pack_predictions(label, seed, "val", y_val_np, val_pred))
        preds.extend(_pack_predictions(label, seed, "test", y_te_np, test_pred))

    return row, preds


def _is_probable_oom(exc: Exception) -> bool:
    name = exc.__class__.__name__.lower()
    msg = str(exc).lower()
    return (
        "outofmemory" in name
        or "cudaoutofmemory" in name
        or "out of memory" in msg
        or "cuda oom" in msg
    )


# ---------------------- Pipeline ----------------------
def run_pipeline(
    base_settings: Dict[str, Any],
    results_dir: Path,
    save_config: bool = True,
    collect_learning: bool = True,
    collect_structures: bool = True,
    collect_predictions: bool = True,
    collect_weights: bool = True,
) -> Tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    bool,
]:
    requested_models = base_settings.get("MODELS")
    if requested_models is None:
        requested_model_types = None
    else:
        requested_model_types = {str(m).strip().lower() for m in requested_models if str(m).strip()}
        if not requested_model_types:
            requested_model_types = None

    valid_model_types = {
        "oracle",
        "matched_mlp",
        "matched_plain_mlp",
        "mlp_128x128_no_readout",
        "ft_transformer",
        "oracle_ftt",  # ADDED: Oracle-sparse FT-Transformer baseline.
        "random_iso_ftt",
        "random_iso",
        "underparam_random",
        "overparam_random",
        "matched_mlp_l1",
        "matched_plain_mlp_l1",
        "tabpfn",
    }
    unavailable_by_default = {"ft_transformer", "oracle_ftt", "random_iso_ftt"} if rtdl is None else set()
    if requested_model_types is None and unavailable_by_default:
        requested_model_types = valid_model_types - unavailable_by_default
    if requested_model_types is not None:
        invalid = sorted(requested_model_types - valid_model_types)
        if invalid:
            raise ValueError(
                "Unknown model type(s) in MODELS: "
                f"{invalid}. Valid options: {sorted(valid_model_types)}"
            )

    tabpfn_enabled = bool(base_settings.get("TABPFN_ENABLED", True))
    tabpfn_oom_triggered = False

    def _include(model_type: str) -> bool:
        if model_type == "tabpfn" and not tabpfn_enabled:
            return False
        return requested_model_types is None or model_type in requested_model_types

    seeds = [int(s) for s in base_settings["SEEDS"]]
    num_samples = int(base_settings["NUM_SAMPLES"])
    num_vars = int(base_settings["NUM_VARS"])
    summary_frames = []
    learning_records = []
    structure_records = []
    prediction_records = []
    weight_records = []

    for seed in seeds:
        print(f"------------Training on seed {seed}--------------")
        learning_start = len(learning_records)
        structure_start = len(structure_records)
        prediction_start = len(prediction_records)
        weight_start = len(weight_records)
        seed_dir = results_dir / f"synthetic_{seed}"
        if save_config:
            seed_dir.mkdir(parents=True, exist_ok=True)
        seed_settings = dict(base_settings, SEED=seed)
        set_seed(seed)

        readout_mode = str(seed_settings.get("HNN_READOUT_SELECTION", "all")).lower()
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
            independent_x=seed_settings["INDEPENDENT_X"],
        )
        X = np.asarray(data["X"])
        y = np.asarray(data["y"])
        gt_block = data.get("gt", {})
        phi_gt = gt_block.get("gt_feature_matrix", None)
        phi_gt_by_order = gt_block.get("gt_feature_matrix_by_order", None)
        gt_feature_keys = gt_block.get("gt_feature_keys", [])

        gt_coeffs = data["gt"].get("gt_coeffs", None)
        sr_phi = data["gt"].get("gt_feature_stable_rank", None)

        # ADDED: preserve the raw oracle simplices for OracleFTT attention masking.
        selected_simplices = data["gt"]["selected_simplices"]
        cliques = selected_simplices
        cliques = {k: list(v) for k, v in cliques.items()}
        cliques[1] = [(i,) for i in range(X.shape[1])]

        X_tr, X_val, X_te, y_tr, y_val, y_te, idx_tr, idx_val, idx_te = _split_data(
            X,
            y,
            seed,
            val_size=seed_settings["VAL_SIZE"],
            test_size=seed_settings["TEST_SIZE"],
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

        entries = []
        collected_structures = []
        structure_meta = []
        mfcf_cliques_by_model = {}
        info_by_label: Dict[str, Dict[str, Any]] = {}
        tabpfn_rows: List[Dict[str, Any]] = []
        tabpfn_preds: List[Dict[str, Any]] = []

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
        oracle_adj = simplices_to_adjacency(
            selected_simplices,
            int(oracle_meta["layer_sizes"][0]),
        )

        dense = _build_dense_mlp(oracle_meta, seed_settings) if _include("matched_mlp") else None
        dense_plain = _build_dense_plain_mlp(oracle_meta, seed_settings) if _include("matched_plain_mlp") else None
        dense_128_plain = (
            _build_dense_128x128_plain_mlp(
                int(oracle_meta["layer_sizes"][0]),
                seed_settings,
            )
            if _include("mlp_128x128_no_readout")
            else None
        )
        ft_transformer = (
            _build_ft_transformer(
                int(oracle_meta["layer_sizes"][0]),
                seed_settings,
            )
            if _include("ft_transformer")
            else None
        )
        # ADDED: construct OracleFTT from the ground-truth simplices for this dataset draw.
        oracle_ft_transformer = (
            _build_oracle_ft_transformer(
                selected_simplices=selected_simplices,
                input_dim=int(oracle_meta["layer_sizes"][0]),
                settings=seed_settings,
            )
            if _include("oracle_ftt")
            else None
        )
        rng_random_iso_ftt = _make_grid_rng(seed, 0.5, None, salt=41)
        random_iso_ftt_50 = (
            _build_random_iso_ft_transformer(
                oracle_adjacency=oracle_adj,
                input_dim=int(oracle_meta["layer_sizes"][0]),
                tpr_target=0.5,
                rng=rng_random_iso_ftt,
                settings=seed_settings,
            )
            if _include("random_iso_ftt")
            else None
        )

        if _include("oracle"):
            entries.append((f"{seed}_OracleHNN", oracle_hnn, oracle_meta))
            info_by_label[f"{seed}_OracleHNN"] = {"model_type": "oracle"}
            if collect_structures:
                structure_meta.append((f"{seed}_OracleHNN", oracle_meta))
        if _include("matched_mlp"):
            entries.append((f"{seed}_MatchedMLP", dense, None))
            info_by_label[f"{seed}_MatchedMLP"] = {"model_type": "matched_mlp"}
        if _include("matched_plain_mlp"):
            entries.append((f"{seed}_MatchedPlainMLP", dense_plain, None))
            info_by_label[f"{seed}_MatchedPlainMLP"] = {"model_type": "matched_plain_mlp"}
        if _include("mlp_128x128_no_readout"):
            entries.append((f"{seed}_MLP128x128_NoReadout", dense_128_plain, None))
            info_by_label[f"{seed}_MLP128x128_NoReadout"] = {"model_type": "mlp_128x128_no_readout"}
        if _include("ft_transformer"):
            entries.append((f"{seed}_FTTransformer", ft_transformer, None))
            info_by_label[f"{seed}_FTTransformer"] = {"model_type": "ft_transformer"}
        if _include("oracle_ftt"):
            entries.append((f"{seed}_OracleFTT", oracle_ft_transformer, None))
            info_by_label[f"{seed}_OracleFTT"] = {"model_type": "oracle_ftt"}
        if _include("random_iso_ftt"):
            entries.append((f"{seed}_RandomIsoFTT_tpr0.50", random_iso_ftt_50, None))
            info_by_label[f"{seed}_RandomIsoFTT_tpr0.50"] = {
                "model_type": "random_iso_ftt",
                "target_tpr": 0.5,
            }

        if _include("random_iso"):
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
                info_by_label[label] = {
                    "model_type": "random_iso",
                    "target_tpr": float(tpr),
                }
                if collect_structures:
                    structure_meta.append((label, iso_meta))

        if _include("underparam_random"):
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
                info_by_label[label] = {
                    "model_type": "underparam_random",
                    "target_tpr": float(tpr),
                }
                if collect_structures:
                    structure_meta.append((label, under_meta))

        if _include("overparam_random"):
            for fpr in OVERPARAM_FPR_GRID:
                rng = _make_grid_rng(seed, OVERPARAM_TPR, float(fpr), salt=31)
                over_conns = _build_overparam_connections(oracle_meta, float(fpr), rng)
                over_model, over_meta = _build_hnn_from_connections(
                    oracle_meta["layer_sizes"],
                    over_conns,
                    seed_settings,
                    readout_mode,
                )
                label = f"{seed}_OverparamRandomOracleHNN_tpr{OVERPARAM_TPR:.2f}_fpr{float(fpr):.2f}"
                entries.append((label, over_model, over_meta))
                mfcf_cliques_by_model[label] = _extract_cliques_from_meta(over_meta)
                info_by_label[label] = {
                    "model_type": "overparam_random",
                    "target_tpr": float(OVERPARAM_TPR),
                    "target_fpr": float(fpr),
                }
                if collect_structures:
                    structure_meta.append((label, over_meta))

        meta_by_label = {label: meta for label, _, meta in entries}
        metrics_by_label: Dict[str, Dict[str, Any]] = {}
        for label, meta in meta_by_label.items():
            if meta and isinstance(meta, dict):
                metrics_by_label[label] = _compute_connection_metrics(
                    _connection_set_from_meta(meta),
                    oracle_conn_set,
                    total_possible,
                )
        if _include("matched_mlp"):
            metrics_by_label[f"{seed}_MatchedMLP"] = _full_connection_metrics(
                oracle_conn_set,
                total_possible,
            )
        if _include("matched_plain_mlp"):
            metrics_by_label[f"{seed}_MatchedPlainMLP"] = _full_connection_metrics(
                oracle_conn_set,
                total_possible,
            )
        if _include("mlp_128x128_no_readout"):
            metrics_by_label[f"{seed}_MLP128x128_NoReadout"] = _full_connection_metrics(
                oracle_conn_set,
                total_possible,
            )
        if _include("ft_transformer"):
            metrics_by_label[f"{seed}_FTTransformer"] = _full_connection_metrics(
                oracle_conn_set,
                total_possible,
            )
        if _include("oracle_ftt"):
            metrics_by_label[f"{seed}_OracleFTT"] = _full_connection_metrics(
                oracle_conn_set,
                total_possible,
            )
        if _include("random_iso_ftt"):
            metrics_by_label[f"{seed}_RandomIsoFTT_tpr0.50"] = _full_connection_metrics(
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
                        oracle_conn_set=oracle_conn_set,
                        total_possible=total_possible,
                    )
                )

        trained = []
        if entries:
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
                gt_phi=phi_gt_tr,
                gt_phi_val=phi_gt_val,
                gt_phi_te=phi_gt_te,
                gt_phi_by_order=phi_gt_by_order_tr,
                gt_phi_val_by_order=phi_gt_by_order_val,
                gt_phi_te_by_order=phi_gt_by_order_te,
            )

        lambda_grid = [float(v) for v in seed_settings.get("MLP_L1_LAMBDA_GRID", DEFAULT_MLP_L1_LAMBDA_GRID)]
        for l1_lambda in lambda_grid:
            lambda_tag = _format_lambda(l1_lambda)

            if _include("matched_mlp_l1"):
                matched_label = f"{seed}_MatchedMLP_L1_lambda{lambda_tag}"
                info_by_label[matched_label] = {
                    "model_type": "matched_mlp_l1",
                    "l1_lambda": float(l1_lambda),
                }
                metrics_by_label[matched_label] = _full_connection_metrics(oracle_conn_set, total_possible)
                matched_model = _build_dense_mlp(oracle_meta, seed_settings)
                trained.extend(
                    _train_models(
                        [(matched_label, matched_model, None)],
                        X_tr,
                        y_tr,
                        X_val,
                        y_val,
                        _mlp_l1_settings(seed_settings, l1_lambda),
                        X_te=X_te,
                        y_te=y_te,
                        gt_coeffs=gt_coeffs,
                        gt_phi=phi_gt_tr,
                        gt_phi_val=phi_gt_val,
                        gt_phi_te=phi_gt_te,
                        gt_phi_by_order=phi_gt_by_order_tr,
                        gt_phi_val_by_order=phi_gt_by_order_val,
                        gt_phi_te_by_order=phi_gt_by_order_te,
                    )
                )

            if _include("matched_plain_mlp_l1"):
                plain_label = f"{seed}_MatchedPlainMLP_L1_lambda{lambda_tag}"
                info_by_label[plain_label] = {
                    "model_type": "matched_plain_mlp_l1",
                    "l1_lambda": float(l1_lambda),
                }
                metrics_by_label[plain_label] = _full_connection_metrics(oracle_conn_set, total_possible)
                plain_model = _build_dense_plain_mlp(oracle_meta, seed_settings)
                trained.extend(
                    _train_models(
                        [(plain_label, plain_model, None)],
                        X_tr,
                        y_tr,
                        X_val,
                        y_val,
                        _mlp_l1_settings(seed_settings, l1_lambda),
                        X_te=X_te,
                        y_te=y_te,
                        gt_coeffs=gt_coeffs,
                        gt_phi=phi_gt_tr,
                        gt_phi_val=phi_gt_val,
                        gt_phi_te=phi_gt_te,
                        gt_phi_by_order=phi_gt_by_order_tr,
                        gt_phi_val_by_order=phi_gt_by_order_val,
                        gt_phi_te_by_order=phi_gt_by_order_te,
                    )
                )

        if _include("tabpfn"):
            tabpfn_label = f"{seed}_TabPFN"
            try:
                tabpfn_row, seed_tabpfn_preds = _run_tabpfn_inference(
                    label=tabpfn_label,
                    seed=seed,
                    settings=seed_settings,
                    X_tr=X_tr,
                    y_tr=y_tr,
                    X_val=X_val,
                    y_val=y_val,
                    X_te=X_te,
                    y_te=y_te,
                    collect_predictions=collect_predictions,
                )
            except Exception as exc:
                if _is_probable_oom(exc):
                    tabpfn_enabled = False
                    tabpfn_oom_triggered = True
                    print(
                        f"[seed {seed}] TabPFN OOM detected; skipping TabPFN for the rest of this sample size."
                    )
                else:
                    raise RuntimeError(
                        "TabPFN baseline failed. Ensure tabpfn is installed and pretrained "
                        "weights are accessible (for v2.5 this may require Hugging Face auth)."
                    ) from exc
                # Keep running other models for this seed/sample size.
                pass
            else:
                tabpfn_rows.append(tabpfn_row)
                tabpfn_preds.extend(seed_tabpfn_preds)
                info_by_label[tabpfn_label] = {"model_type": "tabpfn"}
                mfcf_cliques_by_model[tabpfn_label] = None

        if not trained and not tabpfn_rows:
            print(f"[seed {seed}] No runnable models after filtering/skips; skipping seed.")
            continue
        eval_entries = [(l, m, h, t) for l, m, h, t in trained]

        model_summary = _evaluate_models(eval_entries, X_val, y_val, X_te, y_te, seed_settings)
        if tabpfn_rows:
            model_summary.extend(tabpfn_rows)

        for row in model_summary:
            row["sr_phi"] = sr_phi
            row["seed"] = seed
            row["num_samples"] = num_samples
            row["num_vars"] = num_vars
            row["oracle_cliques"] = oracle_cliques
            row["mfcf_cliques"] = mfcf_cliques_by_model.get(row["model"])
            row.update(info_by_label.get(row["model"], {}))
            row.update(metrics_by_label.get(row["model"], {}))

        if collect_predictions:
            X_tr_t = torch.tensor(X_tr).float().to(seed_settings["DEVICE"])
            X_val_t = torch.tensor(X_val).float().to(seed_settings["DEVICE"])
            X_te_t = torch.tensor(X_te).float().to(seed_settings["DEVICE"])
            y_tr_np = np.asarray(y_tr).reshape(-1)
            y_val_np = np.asarray(y_val).reshape(-1)
            y_te_np = np.asarray(y_te).reshape(-1)
            for label, model, _, _ in trained:
                model.eval()
                with torch.no_grad():
                    train_pred = model(X_tr_t).view(-1).cpu().numpy()
                    val_pred = model(X_val_t).view(-1).cpu().numpy()
                    test_pred = model(X_te_t).view(-1).cpu().numpy()
                prediction_records.extend(_pack_predictions(label, seed, "train", y_tr_np, train_pred))
                prediction_records.extend(_pack_predictions(label, seed, "val", y_val_np, val_pred))
                prediction_records.extend(_pack_predictions(label, seed, "test", y_te_np, test_pred))
            prediction_records.extend(tabpfn_preds)

        final_weights_by_model: Dict[str, Dict[str, torch.Tensor]] = {}
        if collect_weights:
            for label, model, _, _ in trained:
                final_weights_by_model[label] = _clone_state_dict(model)
                weight_records.extend(
                    _collect_pre_activation_weight_rows(
                        seed=seed,
                        model_label=label,
                        model=model,
                        model_info=info_by_label.get(label, {}),
                    )
                )

        if collect_learning:
            for label, _, history, _ in trained:
                train_curve = history.get("train_loss", [])
                val_curve = history.get("val_loss", [])
                val_r2_curve = history.get("val_r2", [])
                grad_curve = history.get("grad_norm", [])
                instab_curve = history.get("grad_instability", [])
                upd_curve = history.get("update_ratio", [])
                cos_curve = history.get("grad_cos", [])
                hess_curve = history.get("hessian_trace", [])
                rank_curve = history.get("stable_rank", [])
                cka_gt = history.get("cka_gt", [])
                val_cka = history.get("val_cka", [])
                test_cka = history.get("test_cka", [])
                cka_by_order = history.get("cka_by_order", {})
                val_cka_by_order = history.get("val_cka_by_order", {})
                test_cka_by_order = history.get("test_cka_by_order", {})
                test_curve = history.get("test_loss", [])
                test_r2_curve = history.get("test_r2", [])

                epochs_tracked = min(
                    len(train_curve),
                    len(val_curve),
                    len(val_r2_curve) if val_r2_curve else len(train_curve),
                    len(grad_curve),
                    len(instab_curve) if instab_curve else len(train_curve),
                    len(upd_curve) if upd_curve else len(train_curve),
                    len(cos_curve) if cos_curve else len(train_curve),
                    len(hess_curve) if hess_curve else len(train_curve),
                    len(rank_curve) if rank_curve else len(train_curve),
                    len(cka_gt) if cka_gt else len(train_curve),
                    len(val_cka) if val_cka else len(train_curve),
                    len(test_cka) if test_cka else len(train_curve),
                    len(test_curve) if test_curve else len(train_curve),
                    len(test_r2_curve) if test_r2_curve else len(train_curve),
                )

                for offset in range(epochs_tracked):
                    per_order = sorted(set(cka_by_order) | set(val_cka_by_order) | set(test_cka_by_order))
                    learning_records.append({
                        "num_samples": num_samples,
                        "num_vars": num_vars,
                        "seed": seed,
                        "model": label,
                        "epoch": offset + 1,
                        "train_loss": train_curve[offset],
                        "val_loss": val_curve[offset],
                        "test_loss": test_curve[offset] if test_curve else np.nan,
                        "val_r2": val_r2_curve[offset] if val_r2_curve else np.nan,
                        "test_r2": test_r2_curve[offset] if test_r2_curve else np.nan,
                        "grad_norm": grad_curve[offset],
                        "grad_instability": instab_curve[offset] if instab_curve else np.nan,
                        "update_ratio": upd_curve[offset] if upd_curve else np.nan,
                        "grad_cos": cos_curve[offset] if cos_curve else np.nan,
                        "hessian_trace": hess_curve[offset] if hess_curve else np.nan,
                        "stable_rank": rank_curve[offset] if rank_curve else np.nan,
                        "cka_gt": cka_gt[offset] if cka_gt else np.nan,
                        "val_cka": val_cka[offset] if val_cka else np.nan,
                        "test_cka": test_cka[offset] if test_cka else np.nan,
                        **{
                            f"cka_order{order}": (
                                cka_by_order.get(order, [np.nan] * epochs_tracked)[offset]
                                if offset < len(cka_by_order.get(order, []))
                                else np.nan
                            )
                            for order in per_order
                        },
                        **{
                            f"val_cka_order{order}": (
                                val_cka_by_order.get(order, [np.nan] * epochs_tracked)[offset]
                                if offset < len(val_cka_by_order.get(order, []))
                                else np.nan
                            )
                            for order in per_order
                        },
                        **{
                            f"test_cka_order{order}": (
                                test_cka_by_order.get(order, [np.nan] * epochs_tracked)[offset]
                                if offset < len(test_cka_by_order.get(order, []))
                                else np.nan
                            )
                            for order in per_order
                        },
                        **info_by_label.get(label, {}),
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
            _save_df(seed_learning_df, seed_dir, "learning_df")
            _save_df(seed_structure_df, seed_dir, "structure_df")
            if collect_predictions:
                seed_preds_df = pd.DataFrame(prediction_records[prediction_start:])
                if not seed_preds_df.empty:
                    seed_preds_df.to_csv(
                        seed_dir / "predictions.csv.gz",
                        index=False,
                        compression="gzip",
                    )
            if collect_weights:
                seed_weights_df = pd.DataFrame(weight_records[weight_start:])
                _save_df(seed_weights_df, seed_dir, "weights_df")
                torch.save(final_weights_by_model, seed_dir / "final_weights.pt")

    last_results_df = pd.concat(summary_frames, ignore_index=True) if summary_frames else pd.DataFrame()
    last_learning_df = pd.DataFrame(learning_records)
    last_structure_df = pd.DataFrame(structure_records)
    preds_df = pd.DataFrame(prediction_records)

    return (
        last_results_df,
        last_learning_df,
        last_structure_df,
        preds_df,
        tabpfn_oom_triggered,
    )


def _save_df(df: pd.DataFrame, out_dir: Path, name: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_pickle(out_dir / f"{name}.pkl")


def main() -> int:
    parser = argparse.ArgumentParser(description="Sample size sweep for syn_new_hnn_dynamic_new_data.")
    parser.add_argument(
        "--sample-sizes",
        type=int,
        nargs="+",
        default=list(DEFAULT_SAMPLE_SIZES),
        help="List of sample sizes to sweep.",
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
    parser.add_argument(
        "--models",
        type=str,
        default=None,
        help=(
            # ADDED: OracleFTT is exposed as a runnable model tag.
            "Comma-separated model types to run. "
            "Options: oracle,matched_mlp,matched_plain_mlp,mlp_128x128_no_readout,"
            "ft_transformer,oracle_ftt,random_iso_ftt,random_iso,underparam_random,overparam_random,matched_mlp_l1,"
            "matched_plain_mlp_l1,tabpfn"
        ),
    )
    parser.add_argument(
        "--no-predictions",
        action="store_true",
        help="Skip storing per-sample predictions.",
    )
    parser.add_argument(
        "--no-weights",
        action="store_true",
        help="Skip storing final model weights and weights_df.",
    )
    parser.add_argument(
        "--independent-x",
        action="store_true",
        help="Sample X as independent Gaussian noise while keeping graph-based target generation.",
    )
    args = parser.parse_args()

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_tag = "_independent_x" if args.independent_x else ""
    output_root = THIS_DIR / f"{Path(__file__).stem}_{timestamp}{run_tag}"
    output_root.mkdir(parents=True, exist_ok=True)
    tabpfn_disable_from_samples: int | None = None

    for num_samples in args.sample_sizes:
        settings = dict(BASE_SETTINGS)
        settings["NUM_SAMPLES"] = int(num_samples)
        if args.seeds is not None:
            settings["SEEDS"] = list(args.seeds)
        if args.device is not None:
            settings["DEVICE"] = args.device
        if args.models is not None:
            settings["MODELS"] = _parse_models(args.models)
        if args.independent_x:
            settings["INDEPENDENT_X"] = True

        if tabpfn_disable_from_samples is not None and int(num_samples) >= int(tabpfn_disable_from_samples):
            settings["TABPFN_ENABLED"] = False
            if "MODELS" in settings:
                kept = [m for m in settings["MODELS"] if str(m).strip().lower() != "tabpfn"]
                if not kept:
                    print(
                        f"[samples {num_samples}] TabPFN disabled after OOM threshold "
                        f"{tabpfn_disable_from_samples}; no models left, skipping."
                    )
                    continue
                settings["MODELS"] = kept
            else:
                # ADDED: keep OracleFTT in the default non-TabPFN model bundle.
                settings["MODELS"] = [
                    "oracle",
                    "matched_mlp",
                    "matched_plain_mlp",
                    "mlp_128x128_no_readout",
                    "ft_transformer",
                    "oracle_ftt",
                    "random_iso_ftt",
                    "random_iso",
                    "underparam_random",
                    "overparam_random",
                    "matched_mlp_l1",
                    "matched_plain_mlp_l1",
                ]
            print(
                f"[samples {num_samples}] TabPFN disabled (OOM seen at sample size {tabpfn_disable_from_samples})."
            )

        sample_dir = output_root / f"samples_{num_samples}"
        sample_dir.mkdir(parents=True, exist_ok=True)

        _, _, _, _, tabpfn_oom = run_pipeline(
            settings,
            results_dir=sample_dir,
            collect_predictions=not args.no_predictions,
            collect_weights=not args.no_weights,
        )
        if tabpfn_oom and (
            tabpfn_disable_from_samples is None or int(num_samples) < int(tabpfn_disable_from_samples)
        ):
            tabpfn_disable_from_samples = int(num_samples)
            print(
                f"[samples {num_samples}] TabPFN OOM threshold recorded; will skip TabPFN for this and larger sample sizes."
            )

    print(f"Saved outputs to {output_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
