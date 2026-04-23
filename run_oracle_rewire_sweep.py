#!/usr/bin/env python3
"""
Benchmark structural recovery vs. predictive performance across seeds.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from tqdm import tqdm

from HNN_new.data_generation import generate_dataset
from HNN_new.fast_fast_mfcf import MFCF
from HNN_new.simple_hnn_builder import SimpleHNN, build_simple_hnn_from_cliques
from utils.utils_data import set_seed, _split_data, build_similarity_matrices
from utils.utils_training import _train_models, count_trainable_params_torch, evaluate_regression, train_torch_model

try:
    from tabpfn import TabPFNRegressor
except Exception as exc:  # pragma: no cover - optional dependency
    TabPFNRegressor = None
    _TABPFN_IMPORT_ERROR = exc
else:
    _TABPFN_IMPORT_ERROR = None

THIS_DIR = Path(__file__).resolve().parent
RTDL_ROOT = THIS_DIR / "rtdl"
if RTDL_ROOT.exists() and str(RTDL_ROOT) not in sys.path:
    sys.path.insert(0, str(RTDL_ROOT))
try:
    import rtdl
except ImportError:
    rtdl = None


BASE_SETTINGS: Dict[str, Any] = {
    "SEEDS": list(range(1, 31)),
    "INIT_SEED": 0,
    # data generation
    "NUM_VARS": 1000,
    "NUM_SAMPLES": 15625,
    "SUBSET_RATIO": 1.0,
    "SPARSITY": 0.15,
    "MAX_CLUSTER_SIZE": 8,
    "F_TYPE": "pairwise",
    "EDGE_PROB": 0.006,
    "GRAPH_TYPE": "erdos_renyi",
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
    # Random grid (structure-performance landscape)
    "TPR_GRID": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
    # "TPR_GRID": [0.2, 0.4, 0.6, 0.8, 1.0],
    "OVERPARAM_FPR_GRID": [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
    # "OVERPARAM_FPR_GRID": [0.0, 0.2, 0.4, 0.6, 0.8],
    # Training
    "VAL_SIZE": 0.2,
    "TEST_SIZE": 0.2,
    "PATIENCE": 500,
    "EPOCHS": 500,
    "LR": 1e-3,
    "BATCH_SIZE": 2048,
    "PROBE_BATCH": 512,
    # Regularization (off globally by default; enabled for *_l1 model variants)
    "L1_LAMBDA": 0.0,
    "L1_SCOPE": "all",
    "L1_INCLUDE_BIAS": False,
    "MLP_L1_LAMBDA": 1e-5,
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
    return [tuple(sorted(map(int, clique))) for clique in cliques if len(clique) >= 2]


def _collect_mfcf_cliques(sim_matrix, cov_matrix, settings):
    if isinstance(sim_matrix, tuple):
        aggregated: set[Tuple[int, ...]] = set()
        for mat, cov in zip(sim_matrix, cov_matrix):
            aggregated.update(_run_simple_mfcf(mat, cov, settings))
        return sorted(aggregated)
    return _run_simple_mfcf(sim_matrix, cov_matrix, settings)


# ---------------------- Structure metrics (connection-level) ----------------------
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


# ---------------------- Model builders ----------------------
def _build_hnn(
    cliques: Sequence[Sequence[int]] | Dict[int, List[Tuple[int, ...]]],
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


class DenseMatchedMLP(nn.Module):
    """Dense MLP with widths matched to the HNN layer sizes."""

    def __init__(self, layer_sizes, activation="tanh", dropout: float = 0.0):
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

    def forward(self, x, return_features: bool = False):
        h = x
        readout_outputs = []
        activations = []
        for layer, readout in zip(self.layers, self.readouts):
            h = self.act(layer(h))
            h = self.dropout(h)
            activations.append(h)
            readout_outputs.append(readout(h))
        if return_features == "per_layer":
            return activations
        if return_features:
            return torch.cat(activations, dim=1) if activations else h
        cat = torch.cat(readout_outputs, dim=1)
        return self.final_combine(cat).view(-1)


class PrunableDenseMatchedMLP(DenseMatchedMLP):
    """DenseMatchedMLP with fixed binary masks on internal layer weights."""

    def __init__(self, layer_sizes, activation="tanh", dropout: float = 0.0):
        super().__init__(layer_sizes=layer_sizes, activation=activation, dropout=dropout)
        self._mask_handles = []
        self._internal_mask_names: List[str] = []
        for idx, layer in enumerate(self.layers):
            mask = torch.ones_like(layer.weight, dtype=layer.weight.dtype)
            name = f"_internal_mask_{idx}"
            self.register_buffer(name, mask)
            self._internal_mask_names.append(name)
        self._register_mask_hooks()

    def _iter_masks(self):
        for name in self._internal_mask_names:
            yield getattr(self, name)

    def _register_mask_hooks(self) -> None:
        for handle in self._mask_handles:
            handle.remove()
        self._mask_handles = []
        for idx, layer in enumerate(self.layers):
            mask_name = self._internal_mask_names[idx]
            self._mask_handles.append(
                layer.weight.register_hook(
                    lambda grad, n=mask_name: grad * getattr(self, n).to(device=grad.device, dtype=grad.dtype)
                )
            )

    def set_internal_masks(self, masks: Sequence[torch.Tensor]) -> None:
        if len(masks) != len(self._internal_mask_names):
            raise ValueError("Mask count does not match number of internal layers.")
        for idx, mask in enumerate(masks):
            tgt = getattr(self, self._internal_mask_names[idx])
            mask_dev = mask.to(device=tgt.device, dtype=tgt.dtype)
            if mask_dev.shape != tgt.shape:
                raise ValueError(f"Mask shape mismatch at layer {idx}: {mask_dev.shape} vs {tgt.shape}")
            tgt.copy_(mask_dev)
        self.apply_internal_masks()
        self._register_mask_hooks()

    def get_internal_masks(self) -> List[torch.Tensor]:
        return [m.detach().clone() for m in self._iter_masks()]

    def apply_internal_masks(self) -> None:
        with torch.no_grad():
            for layer, mask in zip(self.layers, self._iter_masks()):
                layer.weight.mul_(mask)


class DenseMatchedPlainMLP(nn.Module):
    """Dense MLP with matched widths and a single terminal predictor."""

    def __init__(self, layer_sizes, activation="tanh", dropout: float = 0.0):
        super().__init__()
        self.layers = nn.ModuleList()
        self.act = getattr(torch, activation) if hasattr(torch, activation) else torch.tanh
        self.dropout = nn.Dropout(dropout)
        for i in range(len(layer_sizes) - 1):
            input_dim = layer_sizes[i]
            output_dim = layer_sizes[i + 1]
            self.layers.append(nn.Linear(input_dim, output_dim))
        self.final_head = nn.Linear(layer_sizes[-1], 1)

    def forward(self, x, return_features: bool = False):
        h = x
        for layer in self.layers:
            h = self.act(layer(h))
            h = self.dropout(h)
        # Keep CKA on the final hidden representation for this baseline.
        if return_features:
            return h
        return self.final_head(h).view(-1)


class FTTransformerBaseline(nn.Module):
    """Adapter around RTDL FT-Transformer for the existing regression trainer."""

    def __init__(self, input_dim: int):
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
            residual = transformer._start_residual(layer, "attention", tokens)
            residual, _ = layer["attention"](
                residual if query_idx is None else residual[:, query_idx],
                residual,
                *transformer._get_kv_compressions(layer),
                attn_mask=transformer.attn_mask,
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

    def forward(self, x, return_features: bool = False):
        if return_features == "per_layer":
            raise TypeError("Per-layer features are not exposed for FTTransformerBaseline.")
        features = self._forward_backbone(x)
        if return_features:
            return features
        return self.backbone.transformer.head.linear(features).view(-1)


def _build_dense_mlp(meta: Dict[str, Any], settings: Dict[str, Any]):
    widths = meta.get("layer_sizes")
    activation = settings.get("ACTIVATION", "tanh")
    dropout = settings.get("DROPOUT", 0.0)
    return DenseMatchedMLP(widths, activation=activation, dropout=dropout).to(settings["DEVICE"])


def _build_prunable_dense_mlp(meta: Dict[str, Any], settings: Dict[str, Any]):
    widths = meta.get("layer_sizes")
    activation = settings.get("ACTIVATION", "tanh")
    dropout = settings.get("DROPOUT", 0.0)
    model = PrunableDenseMatchedMLP(widths, activation=activation, dropout=dropout).to(settings["DEVICE"])
    # Hooks are first installed in __init__ (CPU). Re-register after device move to avoid stale captures.
    model._register_mask_hooks()
    return model


def _build_dense_plain_mlp(meta: Dict[str, Any], settings: Dict[str, Any]):
    widths = meta.get("layer_sizes")
    activation = settings.get("ACTIVATION", "tanh")
    dropout = settings.get("DROPOUT", 0.0)
    return DenseMatchedPlainMLP(widths, activation=activation, dropout=dropout).to(settings["DEVICE"])


def _build_ft_transformer(input_dim: int, settings: Dict[str, Any]):
    return FTTransformerBaseline(input_dim=int(input_dim)).to(settings["DEVICE"])


def _mlp_l1_settings(settings: Dict[str, Any], l1_lambda: float) -> Dict[str, Any]:
    cfg = dict(settings)
    cfg["L1_LAMBDA"] = float(l1_lambda)
    cfg["L1_SCOPE"] = "pre_activation"
    cfg["L1_INCLUDE_BIAS"] = False
    return cfg


def _cfg_for_phase(settings: Dict[str, Any], epochs: int) -> Dict[str, Any]:
    cfg = dict(settings)
    epochs = max(1, int(epochs))
    cfg["EPOCHS"] = epochs
    cfg["PATIENCE"] = min(int(cfg.get("PATIENCE", epochs)), epochs)
    return cfg


def _clone_state_dict(model: nn.Module) -> Dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def _load_state_dict(model: nn.Module, state_dict: Dict[str, torch.Tensor]) -> None:
    model.load_state_dict(state_dict)


def _merge_history_dict(base: Dict[str, Any], new: Dict[str, Any]) -> Dict[str, Any]:
    merged = dict(base)
    for key, val in new.items():
        if isinstance(val, list):
            merged.setdefault(key, [])
            merged[key].extend(val)
        elif isinstance(val, dict):
            tgt = merged.setdefault(key, {})
            for sub_key, sub_val in val.items():
                if isinstance(sub_val, list):
                    tgt.setdefault(sub_key, [])
                    tgt[sub_key].extend(sub_val)
                elif isinstance(sub_val, dict):
                    sub_tgt = tgt.setdefault(sub_key, {})
                    for k2, v2 in sub_val.items():
                        if isinstance(v2, list):
                            sub_tgt.setdefault(k2, [])
                            sub_tgt[k2].extend(v2)
                        else:
                            sub_tgt[k2] = v2
                else:
                    tgt[sub_key] = sub_val
        else:
            merged[key] = val
    return merged


def _train_single_model(
    label: str,
    model: nn.Module,
    X_tr,
    y_tr,
    X_val,
    y_val,
    settings: Dict[str, Any],
    X_te=None,
    y_te=None,
    gt_phi=None,
    gt_phi_val=None,
    gt_phi_te=None,
    gt_phi_by_order=None,
    gt_phi_val_by_order=None,
    gt_phi_te_by_order=None,
    epochs: int | None = None,
):
    cfg = _cfg_for_phase(settings, epochs if epochs is not None else int(settings["EPOCHS"]))
    use_cuda_metrics = bool(torch.cuda.is_available() and str(cfg.get("DEVICE", "cpu")).startswith("cuda"))
    if use_cuda_metrics:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        mem_alloc_start_mb = float(torch.cuda.memory_allocated() / (1024 ** 2))
        mem_reserved_start_mb = float(torch.cuda.memory_reserved() / (1024 ** 2))
    else:
        mem_alloc_start_mb = float("nan")
        mem_reserved_start_mb = float("nan")

    start_time = time.perf_counter()
    history = train_torch_model(
        model,
        X_tr,
        y_tr,
        X_val,
        y_val,
        Xte=X_te,
        yte=y_te,
        cfg=cfg,
        meta_data=None,
        gt_phi=gt_phi,
        gt_phi_val=gt_phi_val,
        gt_phi_te=gt_phi_te,
        gt_phi_by_order=gt_phi_by_order,
        gt_phi_val_by_order=gt_phi_val_by_order,
        gt_phi_te_by_order=gt_phi_te_by_order,
    )
    if use_cuda_metrics:
        torch.cuda.synchronize()
    train_time = time.perf_counter() - start_time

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

    history["train_time_sec"] = float(train_time)
    history["gpu_mem_alloc_start_mb"] = mem_alloc_start_mb
    history["gpu_mem_reserved_start_mb"] = mem_reserved_start_mb
    history["gpu_mem_alloc_end_mb"] = mem_alloc_end_mb
    history["gpu_mem_reserved_end_mb"] = mem_reserved_end_mb
    history["gpu_mem_peak_alloc_mb"] = mem_peak_alloc_mb
    history["gpu_mem_peak_reserved_mb"] = mem_peak_reserved_mb
    return label, model, history, train_time


def _oracle_layer_nonzero_counts(oracle_meta: Dict[str, Any]) -> List[int]:
    return [int(len(layer_conn)) for layer_conn in oracle_meta.get("connections", [])]


def _dense_layer_weight_counts(model: PrunableDenseMatchedMLP) -> List[int]:
    return [int(layer.weight.numel()) for layer in model.layers]


def _initial_full_masks(model: PrunableDenseMatchedMLP) -> List[torch.Tensor]:
    return [torch.ones_like(layer.weight, dtype=layer.weight.dtype, device=layer.weight.device) for layer in model.layers]


def _mask_total_nonzero(masks: Sequence[torch.Tensor]) -> int:
    return int(sum(int(mask.sum().item()) for mask in masks))


def _kth_threshold_mask(abs_values: torch.Tensor, k: int) -> torch.Tensor:
    n = int(abs_values.numel())
    if k <= 0:
        return torch.zeros_like(abs_values)
    if k >= n:
        return torch.ones_like(abs_values)
    topk_vals = torch.topk(abs_values, k=k, sorted=False).values
    threshold = float(topk_vals.min().item())
    mask = (abs_values > threshold).to(abs_values.dtype)
    needed = k - int(mask.sum().item())
    if needed > 0:
        tied = (abs_values == threshold).nonzero(as_tuple=False).view(-1)
        if tied.numel() > 0:
            choose = tied[:needed]
            mask[choose] = 1.0
    return mask


def _build_global_topk_masks(model: PrunableDenseMatchedMLP, target_total: int) -> List[torch.Tensor]:
    flat_parts = [layer.weight.detach().abs().reshape(-1) for layer in model.layers]
    if not flat_parts:
        return []
    global_abs = torch.cat(flat_parts, dim=0)
    target_total = int(np.clip(target_total, 0, global_abs.numel()))
    global_mask = _kth_threshold_mask(global_abs, target_total)
    masks: List[torch.Tensor] = []
    start = 0
    for layer in model.layers:
        size = int(layer.weight.numel())
        layer_mask = global_mask[start : start + size].view_as(layer.weight).to(dtype=layer.weight.dtype)
        masks.append(layer_mask.to(layer.weight.device))
        start += size
    return masks


def _build_layerwise_topk_masks(
    model: PrunableDenseMatchedMLP,
    target_by_layer: Sequence[int],
) -> List[torch.Tensor]:
    masks: List[torch.Tensor] = []
    for layer, target in zip(model.layers, target_by_layer):
        abs_vals = layer.weight.detach().abs().reshape(-1)
        target = int(np.clip(int(target), 0, abs_vals.numel()))
        layer_mask = _kth_threshold_mask(abs_vals, target).view_as(layer.weight).to(dtype=layer.weight.dtype)
        masks.append(layer_mask.to(layer.weight.device))
    return masks


def _prune_smallest_global(
    model: PrunableDenseMatchedMLP,
    masks: Sequence[torch.Tensor],
    n_to_prune: int,
) -> List[torch.Tensor]:
    alive_vals = []
    for layer, mask in zip(model.layers, masks):
        alive = (mask > 0).reshape(-1)
        if alive.any():
            alive_vals.append(layer.weight.detach().abs().reshape(-1)[alive])
    if not alive_vals or n_to_prune <= 0:
        return [m.clone() for m in masks]

    alive_cat = torch.cat(alive_vals, dim=0)
    n_to_prune = int(np.clip(n_to_prune, 0, alive_cat.numel()))
    if n_to_prune <= 0:
        return [m.clone() for m in masks]
    prune_vals = torch.topk(alive_cat, k=n_to_prune, largest=False, sorted=False).values
    threshold = float(prune_vals.max().item())

    updated = [m.clone() for m in masks]
    remaining = n_to_prune
    for idx, (layer, mask) in enumerate(zip(model.layers, masks)):
        abs_w = layer.weight.detach().abs()
        alive = mask > 0
        prune_now = alive & (abs_w < threshold)
        updated[idx][prune_now] = 0.0
        removed = int(prune_now.sum().item())
        remaining -= removed

    if remaining > 0:
        for idx, (layer, mask) in enumerate(zip(model.layers, updated)):
            if remaining <= 0:
                break
            abs_w = layer.weight.detach().abs()
            tied = (mask > 0) & (abs_w == threshold)
            tied_idx = tied.nonzero(as_tuple=False)
            if tied_idx.numel() == 0:
                continue
            take = min(remaining, tied_idx.shape[0])
            sel = tied_idx[:take]
            updated[idx][sel[:, 0], sel[:, 1]] = 0.0
            remaining -= take

    return updated


def _prune_smallest_layerwise(
    model: PrunableDenseMatchedMLP,
    masks: Sequence[torch.Tensor],
    targets: Sequence[int],
    prune_fraction: float,
) -> List[torch.Tensor]:
    updated = [m.clone() for m in masks]
    for idx, (layer, mask, target) in enumerate(zip(model.layers, masks, targets)):
        alive = int((mask > 0).sum().item())
        target = int(max(0, min(int(target), layer.weight.numel())))
        if alive <= target:
            continue
        n_to_prune = max(1, int(np.ceil(alive * prune_fraction)))
        n_to_prune = min(n_to_prune, alive - target)

        abs_w = layer.weight.detach().abs()
        alive_vals = abs_w[mask > 0].reshape(-1)
        prune_vals = torch.topk(alive_vals, k=n_to_prune, largest=False, sorted=False).values
        threshold = float(prune_vals.max().item())
        prune_now = (updated[idx] > 0) & (abs_w < threshold)
        updated[idx][prune_now] = 0.0
        remaining = n_to_prune - int(prune_now.sum().item())
        if remaining > 0:
            tied = ((updated[idx] > 0) & (abs_w == threshold)).nonzero(as_tuple=False)
            if tied.numel() > 0:
                sel = tied[:remaining]
                updated[idx][sel[:, 0], sel[:, 1]] = 0.0
    return updated


def _connections_from_masks(masks: Sequence[torch.Tensor]) -> List[List[Tuple[int, int]]]:
    connections: List[List[Tuple[int, int]]] = []
    for mask in masks:
        layer_conn: List[Tuple[int, int]] = []
        nz = (mask > 0).nonzero(as_tuple=False).detach().cpu().numpy()
        for dst_idx, src_idx in nz:
            layer_conn.append((int(src_idx), int(dst_idx)))
        connections.append(layer_conn)
    return connections


def _meta_from_masks(oracle_meta: Dict[str, Any], masks: Sequence[torch.Tensor]) -> Dict[str, Any]:
    layer_sizes = list(oracle_meta["layer_sizes"])
    connections = _connections_from_masks(masks)
    return {
        "layer_sizes": layer_sizes,
        "connections": connections,
        "cliques": _reconstruct_random_cliques(layer_sizes, connections),
    }


def _train_pruned_oneshot(
    label: str,
    oracle_meta: Dict[str, Any],
    settings: Dict[str, Any],
    X_tr,
    y_tr,
    X_val,
    y_val,
    X_te=None,
    y_te=None,
    gt_phi=None,
    gt_phi_val=None,
    gt_phi_te=None,
    gt_phi_by_order=None,
    gt_phi_val_by_order=None,
    gt_phi_te_by_order=None,
    layerwise: bool = False,
):
    model = _build_prunable_dense_mlp(oracle_meta, settings)
    pretrain_epochs = int(settings.get("PRUNE_ONESHOT_PRETRAIN_EPOCHS", settings["EPOCHS"]))
    finetune_epochs = int(settings.get("PRUNE_ONESHOT_FINETUNE_EPOCHS", max(1, int(settings["EPOCHS"]) // 2)))

    _, model, history_pre, time_pre = _train_single_model(
        label=label,
        model=model,
        X_tr=X_tr,
        y_tr=y_tr,
        X_val=X_val,
        y_val=y_val,
        settings=settings,
        X_te=X_te,
        y_te=y_te,
        gt_phi=gt_phi,
        gt_phi_val=gt_phi_val,
        gt_phi_te=gt_phi_te,
        gt_phi_by_order=gt_phi_by_order,
        gt_phi_val_by_order=gt_phi_val_by_order,
        gt_phi_te_by_order=gt_phi_te_by_order,
        epochs=pretrain_epochs,
    )

    oracle_layer_nnz = _oracle_layer_nonzero_counts(oracle_meta)
    if layerwise:
        masks = _build_layerwise_topk_masks(model, oracle_layer_nnz)
    else:
        masks = _build_global_topk_masks(model, target_total=sum(oracle_layer_nnz))
    model.set_internal_masks(masks)

    _, model, history_ft, time_ft = _train_single_model(
        label=label,
        model=model,
        X_tr=X_tr,
        y_tr=y_tr,
        X_val=X_val,
        y_val=y_val,
        settings=settings,
        X_te=X_te,
        y_te=y_te,
        gt_phi=gt_phi,
        gt_phi_val=gt_phi_val,
        gt_phi_te=gt_phi_te,
        gt_phi_by_order=gt_phi_by_order,
        gt_phi_val_by_order=gt_phi_val_by_order,
        gt_phi_te_by_order=gt_phi_te_by_order,
        epochs=finetune_epochs,
    )
    model.apply_internal_masks()

    history = _merge_history_dict(history_pre, history_ft)
    history["train_time_sec"] = float(time_pre + time_ft)
    return label, model, history, float(time_pre + time_ft), model.get_internal_masks()


def _train_pruned_imp(
    label: str,
    oracle_meta: Dict[str, Any],
    settings: Dict[str, Any],
    X_tr,
    y_tr,
    X_val,
    y_val,
    X_te=None,
    y_te=None,
    gt_phi=None,
    gt_phi_val=None,
    gt_phi_te=None,
    gt_phi_by_order=None,
    gt_phi_val_by_order=None,
    gt_phi_te_by_order=None,
    layerwise: bool = False,
):
    model = _build_prunable_dense_mlp(oracle_meta, settings)
    model.set_internal_masks(_initial_full_masks(model))

    imp_dense_epochs = int(settings.get("PRUNE_IMP_DENSE_EPOCHS", settings["EPOCHS"]))
    imp_rewind_epochs = int(settings.get("PRUNE_IMP_REWIND_EPOCHS", max(1, int(settings["EPOCHS"]) // 10)))
    imp_round_epochs = int(settings.get("PRUNE_IMP_ROUND_EPOCHS", max(1, int(settings["EPOCHS"]) // 4)))
    imp_final_ft_epochs = int(settings.get("PRUNE_IMP_FINAL_FINETUNE_EPOCHS", max(1, int(settings["EPOCHS"]) // 2)))
    imp_prune_fraction = float(settings.get("PRUNE_IMP_PRUNE_FRACTION", 0.10))
    imp_max_rounds = int(settings.get("PRUNE_IMP_MAX_ROUNDS", 100))

    total_time = 0.0
    merged_history: Dict[str, Any] = {}

    init_state = _clone_state_dict(model)
    rewind_state = init_state
    if imp_rewind_epochs > 0:
        _, model, hist_rewind, t_rewind = _train_single_model(
            label=label,
            model=model,
            X_tr=X_tr,
            y_tr=y_tr,
            X_val=X_val,
            y_val=y_val,
            settings=settings,
            X_te=X_te,
            y_te=y_te,
            gt_phi=gt_phi,
            gt_phi_val=gt_phi_val,
            gt_phi_te=gt_phi_te,
            gt_phi_by_order=gt_phi_by_order,
            gt_phi_val_by_order=gt_phi_val_by_order,
            gt_phi_te_by_order=gt_phi_te_by_order,
            epochs=imp_rewind_epochs,
        )
        total_time += t_rewind
        merged_history = _merge_history_dict(merged_history, hist_rewind)
        rewind_state = _clone_state_dict(model)

    dense_extra = max(0, imp_dense_epochs - imp_rewind_epochs)
    if dense_extra > 0:
        _, model, hist_dense, t_dense = _train_single_model(
            label=label,
            model=model,
            X_tr=X_tr,
            y_tr=y_tr,
            X_val=X_val,
            y_val=y_val,
            settings=settings,
            X_te=X_te,
            y_te=y_te,
            gt_phi=gt_phi,
            gt_phi_val=gt_phi_val,
            gt_phi_te=gt_phi_te,
            gt_phi_by_order=gt_phi_by_order,
            gt_phi_val_by_order=gt_phi_val_by_order,
            gt_phi_te_by_order=gt_phi_te_by_order,
            epochs=dense_extra,
        )
        total_time += t_dense
        merged_history = _merge_history_dict(merged_history, hist_dense)

    oracle_layer_targets = _oracle_layer_nonzero_counts(oracle_meta)
    dense_caps = _dense_layer_weight_counts(model)
    oracle_layer_targets = [int(np.clip(t, 0, cap)) for t, cap in zip(oracle_layer_targets, dense_caps)]
    target_total = int(sum(oracle_layer_targets))

    masks = model.get_internal_masks()
    for _ in range(imp_max_rounds):
        current_total = _mask_total_nonzero(masks)
        if layerwise:
            done = True
            for mask, target in zip(masks, oracle_layer_targets):
                if int((mask > 0).sum().item()) > int(target):
                    done = False
                    break
            if done:
                break
            masks = _prune_smallest_layerwise(
                model=model,
                masks=masks,
                targets=oracle_layer_targets,
                prune_fraction=imp_prune_fraction,
            )
        else:
            if current_total <= target_total:
                break
            n_to_prune = max(1, int(np.ceil(current_total * imp_prune_fraction)))
            n_to_prune = min(n_to_prune, current_total - target_total)
            masks = _prune_smallest_global(model=model, masks=masks, n_to_prune=n_to_prune)

        _load_state_dict(model, rewind_state)
        model.set_internal_masks(masks)
        _, model, hist_round, t_round = _train_single_model(
            label=label,
            model=model,
            X_tr=X_tr,
            y_tr=y_tr,
            X_val=X_val,
            y_val=y_val,
            settings=settings,
            X_te=X_te,
            y_te=y_te,
            gt_phi=gt_phi,
            gt_phi_val=gt_phi_val,
            gt_phi_te=gt_phi_te,
            gt_phi_by_order=gt_phi_by_order,
            gt_phi_val_by_order=gt_phi_val_by_order,
            gt_phi_te_by_order=gt_phi_te_by_order,
            epochs=imp_round_epochs,
        )
        total_time += t_round
        merged_history = _merge_history_dict(merged_history, hist_round)

    if imp_final_ft_epochs > 0:
        _, model, hist_final, t_final = _train_single_model(
            label=label,
            model=model,
            X_tr=X_tr,
            y_tr=y_tr,
            X_val=X_val,
            y_val=y_val,
            settings=settings,
            X_te=X_te,
            y_te=y_te,
            gt_phi=gt_phi,
            gt_phi_val=gt_phi_val,
            gt_phi_te=gt_phi_te,
            gt_phi_by_order=gt_phi_by_order,
            gt_phi_val_by_order=gt_phi_val_by_order,
            gt_phi_te_by_order=gt_phi_te_by_order,
            epochs=imp_final_ft_epochs,
        )
        total_time += t_final
        merged_history = _merge_history_dict(merged_history, hist_final)

    model.apply_internal_masks()
    merged_history["train_time_sec"] = float(total_time)
    return label, model, merged_history, float(total_time), model.get_internal_masks()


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


# ---------------------- Evaluation helpers ----------------------
def _iter_pre_activation_weights(model: nn.Module):
    # Dense matched MLP family: internal `layers` are all pre-activation transforms.
    if hasattr(model, "layers") and isinstance(getattr(model, "layers"), nn.ModuleList):
        for idx, layer in enumerate(model.layers):
            weight = getattr(layer, "weight", None)
            if isinstance(weight, torch.Tensor):
                yield int(idx), f"layers.{idx}.weight", weight
        return

    # SimpleHNN family: sparse_layers are pre-activation transforms.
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
                "seed": seed,
                "model": label,
                "train_mse": train_metrics.get("mse"),
                "train_r2": train_metrics.get("r2"),
                "val_mse": val_metrics.get("mse"),
                "val_r2": val_metrics.get("r2"),
                "test_mse": test_metrics.get("mse"),
                "test_r2": test_metrics.get("r2"),
                "train_time": train_time,
                "gpu_mem_alloc_start_mb": history.get("gpu_mem_alloc_start_mb", float("nan")),
                "gpu_mem_reserved_start_mb": history.get("gpu_mem_reserved_start_mb", float("nan")),
                "gpu_mem_alloc_end_mb": history.get("gpu_mem_alloc_end_mb", float("nan")),
                "gpu_mem_reserved_end_mb": history.get("gpu_mem_reserved_end_mb", float("nan")),
                "gpu_mem_peak_alloc_mb": history.get("gpu_mem_peak_alloc_mb", float("nan")),
                "gpu_mem_peak_reserved_mb": history.get("gpu_mem_peak_reserved_mb", float("nan")),
                "n_params": count_trainable_params_torch(model),
            }
        )

        if collect_predictions:
            preds.extend(_pack_predictions(label, seed, "train", y_tr_np, train_pred))
            preds.extend(_pack_predictions(label, seed, "val", y_val_np, val_pred))
            preds.extend(_pack_predictions(label, seed, "test", y_te_np, test_pred))

    return rows, preds


def _prepare_device(settings: Dict[str, Any]) -> Dict[str, Any]:
    settings = dict(settings)
    if settings.get("DEVICE") == "cuda" and not torch.cuda.is_available():
        settings["DEVICE"] = "cpu"
    return settings


def _run_tabpfn_inference(
    label: str,
    seed: int,
    settings: Dict[str, Any],
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    collect_predictions: bool = True,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    if TabPFNRegressor is None:
        raise ImportError(f"tabpfn import failed: {_TABPFN_IMPORT_ERROR}")

    use_cuda_metrics = bool(torch.cuda.is_available() and str(settings.get("DEVICE", "cpu")).startswith("cuda"))
    tabpfn_device = "cuda" if use_cuda_metrics else "cpu"

    y_tr_np = np.asarray(y_tr).reshape(-1)
    y_te_np = np.asarray(y_te).reshape(-1)
    X_tr_np = np.asarray(X_tr)
    X_te_np = np.asarray(X_te)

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
    # This uses frozen pretrained weights; `fit` only prepares inference context for this dataset.
    model.fit(X_tr_np, y_tr_np)
    test_pred = np.asarray(model.predict(X_te_np)).reshape(-1)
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

    test_metrics = evaluate_regression(y_te_np, test_pred)
    row = {
        "seed": int(seed),
        "model": label,
        "train_mse": np.nan,
        "train_r2": np.nan,
        "val_mse": np.nan,
        "val_r2": np.nan,
        "test_mse": test_metrics.get("mse"),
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
        preds.extend(_pack_predictions(label, seed, "test", y_te_np, test_pred))

    return row, preds


# ---------------------- Pipeline ----------------------
def run_pipeline(
    base_settings: Dict[str, Any],
    output_dir: Path,
    save_config: bool = True,
    collect_learning: bool = True,
    collect_structures: bool = True,
    collect_predictions: bool = True,
    collect_weights: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    settings = _prepare_device(base_settings)
    requested_models = settings.get("MODELS")
    if requested_models is None:
        requested_model_types = None
    else:
        requested_model_types = {str(m).strip().lower() for m in requested_models if str(m).strip()}
        if not requested_model_types:
            requested_model_types = None

    valid_model_types = {
        "oracle",
        "ft_transformer",
        "matched_mlp",
        "matched_mlp_l1",
        "matched_mlp_prune_global_oneshot",
        "matched_mlp_prune_layerwise_oneshot",
        "matched_mlp_imp_global_rewind",
        "matched_mlp_imp_layerwise_rewind",
        "matched_plain_mlp",
        "matched_plain_mlp_l1",
        "shuffled",
        "underparam_random",
        "random_iso",
        "overparam_random",
        "learned",
        "tabpfn",
    }
    unavailable_by_default = {"ft_transformer"} if rtdl is None else set()
    if requested_model_types is None and unavailable_by_default:
        requested_model_types = valid_model_types - unavailable_by_default
    if requested_model_types is not None:
        invalid = sorted(requested_model_types - valid_model_types)
        if invalid:
            raise ValueError(
                "Unknown model type(s) in MODELS: "
                f"{invalid}. Valid options: {sorted(valid_model_types)}"
            )

    def _include(model_type: str) -> bool:
        return requested_model_types is None or model_type in requested_model_types

    seeds = [int(s) for s in settings["SEEDS"]]
    tpr_grid = [float(v) for v in settings.get("TPR_GRID", [0.0])]
    overparam_fpr_grid = [float(v) for v in settings.get("OVERPARAM_FPR_GRID", [])]

    summary_frames = []
    learning_records = []
    structure_records = []
    prediction_records = []
    weight_records = []
    tabpfn_explicit = requested_model_types is not None and "tabpfn" in requested_model_types
    tabpfn_warned_unavailable = False
    tabpfn_runtime_disabled = False
    if tabpfn_explicit and TabPFNRegressor is None:
        raise ImportError(f"Requested tabpfn model but import failed: {_TABPFN_IMPORT_ERROR}")

    for seed in tqdm(seeds, desc="Seeds"):
        tqdm.write(f"------------Training on seed {seed}--------------")
        learning_start = len(learning_records)
        structure_start = len(structure_records)
        prediction_start = len(prediction_records)
        weight_start = len(weight_records)
        seed_dir = output_dir / f"synthetic_{seed}"
        if save_config:
            seed_dir.mkdir(parents=True, exist_ok=True)

        seed_settings = dict(settings, SEED=seed)
        set_seed(seed)
        init_seed = int(seed_settings.get("INIT_SEED", seed))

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
        )
        X = np.asarray(data["X"])
        y = np.asarray(data["y"])
        gt_block = data.get("gt", {})
        phi_gt = gt_block.get("gt_feature_matrix", None)
        phi_gt_by_order = gt_block.get("gt_feature_matrix_by_order", None)
        gt_feature_keys = gt_block.get("gt_feature_keys", [])

        cliques = data["gt"]["selected_simplices"]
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
        pre_trained_entries = []
        meta_by_label: Dict[str, Dict[str, Any] | None] = {}
        info_by_label: Dict[str, Dict[str, Any]] = {}
        metrics_by_label: Dict[str, Dict[str, Any]] = {}
        tabpfn_rows: List[Dict[str, Any]] = []
        tabpfn_preds: List[Dict[str, Any]] = []

        # Oracle HNN
        with _torch_seed_context(init_seed):
            oracle_hnn, oracle_meta = _build_hnn(
                cliques,
                seed_settings,
                device=seed_settings["DEVICE"],
                readout_mode=readout_mode,
            )
        oracle_label = f"{seed}_OracleHNN"
        if _include("oracle"):
            entries.append((oracle_label, oracle_hnn, oracle_meta))
            meta_by_label[oracle_label] = oracle_meta
            info_by_label[oracle_label] = {"model_type": "oracle"}

        oracle_conn_set = _connection_set_from_meta(oracle_meta)
        total_possible = _total_possible_connections(oracle_meta["layer_sizes"])
        if _include("oracle"):
            metrics_by_label[oracle_label] = _compute_connection_metrics(
                oracle_conn_set, oracle_conn_set, total_possible
            )

        if _include("ft_transformer"):
            with _torch_seed_context(init_seed):
                ft_transformer = _build_ft_transformer(
                    int(oracle_meta["layer_sizes"][0]),
                    seed_settings,
                )
            ftt_label = f"{seed}_FTTransformer"
            entries.append((ftt_label, ft_transformer))
            meta_by_label[ftt_label] = None
            info_by_label[ftt_label] = {"model_type": "ft_transformer"}
            metrics_by_label[ftt_label] = _full_connection_metrics(oracle_conn_set, total_possible)

        # Matched MLP baseline
        if _include("matched_mlp"):
            with _torch_seed_context(init_seed):
                matched_mlp = _build_dense_mlp(oracle_meta, seed_settings)
            mlp_label = f"{seed}_MatchedMLP"
            entries.append((mlp_label, matched_mlp))
            meta_by_label[mlp_label] = None
            info_by_label[mlp_label] = {"model_type": "matched_mlp"}
            metrics_by_label[mlp_label] = _full_connection_metrics(oracle_conn_set, total_possible)

        # Matched MLP baseline with L1 penalty on pre-activation layer weights
        if _include("matched_mlp_l1"):
            with _torch_seed_context(init_seed):
                matched_mlp_l1 = _build_dense_mlp(oracle_meta, seed_settings)
            l1_lambda = float(seed_settings.get("MLP_L1_LAMBDA", 1e-5))
            l1_label = f"{seed}_MatchedMLP_L1"
            trained_l1 = _train_single_model(
                label=l1_label,
                model=matched_mlp_l1,
                X_tr=X_tr,
                y_tr=y_tr,
                X_val=X_val,
                y_val=y_val,
                settings=_mlp_l1_settings(seed_settings, l1_lambda),
                X_te=X_te,
                y_te=y_te,
                gt_phi=phi_gt_tr,
                gt_phi_val=phi_gt_val,
                gt_phi_te=phi_gt_te,
                gt_phi_by_order=phi_gt_by_order_tr,
                gt_phi_val_by_order=phi_gt_by_order_val,
                gt_phi_te_by_order=phi_gt_by_order_te,
            )
            pre_trained_entries.append(trained_l1)
            meta_by_label[l1_label] = None
            info_by_label[l1_label] = {"model_type": "matched_mlp_l1", "l1_lambda": l1_lambda}
            metrics_by_label[l1_label] = _full_connection_metrics(oracle_conn_set, total_possible)

        # Matched MLP one-shot global magnitude pruning (total oracle budget)
        if _include("matched_mlp_prune_global_oneshot"):
            prune_label = f"{seed}_MatchedMLP_OneShotGlobalPrune"
            with _torch_seed_context(init_seed):
                trained_prune = _train_pruned_oneshot(
                    label=prune_label,
                    oracle_meta=oracle_meta,
                    settings=seed_settings,
                    X_tr=X_tr,
                    y_tr=y_tr,
                    X_val=X_val,
                    y_val=y_val,
                    X_te=X_te,
                    y_te=y_te,
                    gt_phi=phi_gt_tr,
                    gt_phi_val=phi_gt_val,
                    gt_phi_te=phi_gt_te,
                    gt_phi_by_order=phi_gt_by_order_tr,
                    gt_phi_val_by_order=phi_gt_by_order_val,
                    gt_phi_te_by_order=phi_gt_by_order_te,
                    layerwise=False,
                )
            pre_trained_entries.append(trained_prune[:4])
            prune_masks = trained_prune[4]
            prune_meta = _meta_from_masks(oracle_meta, prune_masks)
            meta_by_label[prune_label] = prune_meta
            info_by_label[prune_label] = {"model_type": "matched_mlp_prune_global_oneshot"}
            metrics_by_label[prune_label] = _compute_connection_metrics(
                _connection_set_from_meta(prune_meta), oracle_conn_set, total_possible
            )

        # Matched MLP one-shot layer-wise magnitude pruning (oracle per-layer budget)
        if _include("matched_mlp_prune_layerwise_oneshot"):
            prune_label = f"{seed}_MatchedMLP_OneShotLayerwisePrune"
            with _torch_seed_context(init_seed):
                trained_prune = _train_pruned_oneshot(
                    label=prune_label,
                    oracle_meta=oracle_meta,
                    settings=seed_settings,
                    X_tr=X_tr,
                    y_tr=y_tr,
                    X_val=X_val,
                    y_val=y_val,
                    X_te=X_te,
                    y_te=y_te,
                    gt_phi=phi_gt_tr,
                    gt_phi_val=phi_gt_val,
                    gt_phi_te=phi_gt_te,
                    gt_phi_by_order=phi_gt_by_order_tr,
                    gt_phi_val_by_order=phi_gt_by_order_val,
                    gt_phi_te_by_order=phi_gt_by_order_te,
                    layerwise=True,
                )
            pre_trained_entries.append(trained_prune[:4])
            prune_masks = trained_prune[4]
            prune_meta = _meta_from_masks(oracle_meta, prune_masks)
            meta_by_label[prune_label] = prune_meta
            info_by_label[prune_label] = {"model_type": "matched_mlp_prune_layerwise_oneshot"}
            metrics_by_label[prune_label] = _compute_connection_metrics(
                _connection_set_from_meta(prune_meta), oracle_conn_set, total_possible
            )

        # Matched MLP IMP global magnitude pruning + rewind
        if _include("matched_mlp_imp_global_rewind"):
            prune_label = f"{seed}_MatchedMLP_IMPGlobalRewind"
            with _torch_seed_context(init_seed):
                trained_prune = _train_pruned_imp(
                    label=prune_label,
                    oracle_meta=oracle_meta,
                    settings=seed_settings,
                    X_tr=X_tr,
                    y_tr=y_tr,
                    X_val=X_val,
                    y_val=y_val,
                    X_te=X_te,
                    y_te=y_te,
                    gt_phi=phi_gt_tr,
                    gt_phi_val=phi_gt_val,
                    gt_phi_te=phi_gt_te,
                    gt_phi_by_order=phi_gt_by_order_tr,
                    gt_phi_val_by_order=phi_gt_by_order_val,
                    gt_phi_te_by_order=phi_gt_by_order_te,
                    layerwise=False,
                )
            pre_trained_entries.append(trained_prune[:4])
            prune_masks = trained_prune[4]
            prune_meta = _meta_from_masks(oracle_meta, prune_masks)
            meta_by_label[prune_label] = prune_meta
            info_by_label[prune_label] = {"model_type": "matched_mlp_imp_global_rewind"}
            metrics_by_label[prune_label] = _compute_connection_metrics(
                _connection_set_from_meta(prune_meta), oracle_conn_set, total_possible
            )

        # Matched MLP IMP layer-wise magnitude pruning + rewind
        if _include("matched_mlp_imp_layerwise_rewind"):
            prune_label = f"{seed}_MatchedMLP_IMPLayerwiseRewind"
            with _torch_seed_context(init_seed):
                trained_prune = _train_pruned_imp(
                    label=prune_label,
                    oracle_meta=oracle_meta,
                    settings=seed_settings,
                    X_tr=X_tr,
                    y_tr=y_tr,
                    X_val=X_val,
                    y_val=y_val,
                    X_te=X_te,
                    y_te=y_te,
                    gt_phi=phi_gt_tr,
                    gt_phi_val=phi_gt_val,
                    gt_phi_te=phi_gt_te,
                    gt_phi_by_order=phi_gt_by_order_tr,
                    gt_phi_val_by_order=phi_gt_by_order_val,
                    gt_phi_te_by_order=phi_gt_by_order_te,
                    layerwise=True,
                )
            pre_trained_entries.append(trained_prune[:4])
            prune_masks = trained_prune[4]
            prune_meta = _meta_from_masks(oracle_meta, prune_masks)
            meta_by_label[prune_label] = prune_meta
            info_by_label[prune_label] = {"model_type": "matched_mlp_imp_layerwise_rewind"}
            metrics_by_label[prune_label] = _compute_connection_metrics(
                _connection_set_from_meta(prune_meta), oracle_conn_set, total_possible
            )

        # Matched MLP baseline without intermediate readouts
        if _include("matched_plain_mlp"):
            with _torch_seed_context(init_seed):
                matched_plain_mlp = _build_dense_plain_mlp(oracle_meta, seed_settings)
            plain_mlp_label = f"{seed}_MatchedPlainMLP"
            entries.append((plain_mlp_label, matched_plain_mlp))
            meta_by_label[plain_mlp_label] = None
            info_by_label[plain_mlp_label] = {"model_type": "matched_plain_mlp"}
            metrics_by_label[plain_mlp_label] = _full_connection_metrics(oracle_conn_set, total_possible)

        # Matched plain MLP with L1 penalty on pre-activation layer weights
        if _include("matched_plain_mlp_l1"):
            with _torch_seed_context(init_seed):
                matched_plain_mlp_l1 = _build_dense_plain_mlp(oracle_meta, seed_settings)
            l1_lambda = float(seed_settings.get("MLP_L1_LAMBDA", 1e-5))
            l1_label = f"{seed}_MatchedPlainMLP_L1"
            trained_l1 = _train_single_model(
                label=l1_label,
                model=matched_plain_mlp_l1,
                X_tr=X_tr,
                y_tr=y_tr,
                X_val=X_val,
                y_val=y_val,
                settings=_mlp_l1_settings(seed_settings, l1_lambda),
                X_te=X_te,
                y_te=y_te,
                gt_phi=phi_gt_tr,
                gt_phi_val=phi_gt_val,
                gt_phi_te=phi_gt_te,
                gt_phi_by_order=phi_gt_by_order_tr,
                gt_phi_val_by_order=phi_gt_by_order_val,
                gt_phi_te_by_order=phi_gt_by_order_te,
            )
            pre_trained_entries.append(trained_l1)
            meta_by_label[l1_label] = None
            info_by_label[l1_label] = {"model_type": "matched_plain_mlp_l1", "l1_lambda": l1_lambda}
            metrics_by_label[l1_label] = _full_connection_metrics(oracle_conn_set, total_possible)


        # Shuffled HNNs (oracle topology, partial input permutation)
        if _include("shuffled"):
            for tpr in tpr_grid:
                rng = _make_grid_rng(seed, tpr, None, salt=19)
                with _torch_seed_context(init_seed):
                    shuffled_model, shuffled_meta = _build_input_shuffled_hnn(
                        meta_data=oracle_meta,
                        readout_mode=readout_mode,
                        setting=seed_settings,
                        keep_ratio=float(tpr),
                        rng=rng,
                    )
                shuffled_label = f"{seed}_ShuffledOracleHNN_tpr{tpr:.2f}"
                entries.append((shuffled_label, shuffled_model, shuffled_meta))
                meta_by_label[shuffled_label] = shuffled_meta
                info_by_label[shuffled_label] = {
                    "model_type": "shuffled",
                    "tpr_target": float(tpr),
                    "shuffle_keep_ratio": float(tpr),
                }
                metrics_by_label[shuffled_label] = _compute_connection_metrics(
                    _connection_set_from_meta(shuffled_meta), oracle_conn_set, total_possible
                )

        # Under-parameterized random oracle HNN (TPR-controlled, no false edges)
        if _include("underparam_random"):
            for tpr in tpr_grid:
                rng = _make_grid_rng(seed, tpr, None, salt=23)
                under_conns = _build_underparam_connections(oracle_meta, float(tpr), rng)
                with _torch_seed_context(init_seed):
                    under_model, under_meta = _build_hnn_from_connections(
                        oracle_meta["layer_sizes"],
                        under_conns,
                        seed_settings,
                        readout_mode,
                    )
                under_label = f"{seed}_UnderparamRandomOracleHNN_tpr{tpr:.2f}"
                entries.append((under_label, under_model, under_meta))
                meta_by_label[under_label] = under_meta
                info_by_label[under_label] = {"model_type": "underparam_random", "tpr_target": float(tpr)}
                metrics_by_label[under_label] = _compute_connection_metrics(
                    _connection_set_from_meta(under_meta), oracle_conn_set, total_possible
                )

        # Random oracle HNN (iso-parametric, TPR-controlled)
        if _include("random_iso"):
            for tpr in tpr_grid:
                rng = _make_grid_rng(seed, tpr, None, salt=11)
                iso_conns = _build_iso_random_connections(oracle_meta, float(tpr), rng)
                with _torch_seed_context(init_seed):
                    iso_model, iso_meta = _build_hnn_from_connections(
                        oracle_meta["layer_sizes"],
                        iso_conns,
                        seed_settings,
                        readout_mode,
                    )
                iso_label = f"{seed}_RandomOracleHNN_tpr{tpr:.2f}"
                entries.append((iso_label, iso_model, iso_meta))
                meta_by_label[iso_label] = iso_meta
                info_by_label[iso_label] = {"model_type": "random_iso", "tpr_target": float(tpr)}
                metrics_by_label[iso_label] = _compute_connection_metrics(
                    _connection_set_from_meta(iso_meta), oracle_conn_set, total_possible
                )

        # Over-parameterized random oracle HNN (fixed TPR=1.0, sweep FPR)
        if _include("overparam_random"):
            tpr_overparam = 1.0
            min_fpr = _min_fpr_for_tpr(oracle_meta, tpr_overparam)
            for fpr in overparam_fpr_grid:
                if np.isfinite(min_fpr) and float(fpr) + 1e-9 < min_fpr:
                    continue
                rng = _make_grid_rng(seed, tpr_overparam, fpr, salt=31)
                try:
                    over_conns = _build_overparam_connections(oracle_meta, tpr_overparam, float(fpr), rng)
                except ValueError:
                    continue
                with _torch_seed_context(init_seed):
                    over_model, over_meta = _build_hnn_from_connections(
                        oracle_meta["layer_sizes"],
                        over_conns,
                        seed_settings,
                        readout_mode,
                    )
                over_label = f"{seed}_OverparamRandomOracleHNN_tpr{tpr_overparam:.2f}_fpr{fpr:.2f}"
                entries.append((over_label, over_model, over_meta))
                meta_by_label[over_label] = over_meta
                info_by_label[over_label] = {
                    "model_type": "overparam_random",
                    "tpr_target": float(tpr_overparam),
                    "fpr_target": float(fpr),
                }
                metrics_by_label[over_label] = _compute_connection_metrics(
                    _connection_set_from_meta(over_meta), oracle_conn_set, total_possible
                )

        # Learned topologies via MFCF
        if _include("learned"):
            graph_strategies = seed_settings.get("GRAPH_STRATEGIES", ["single", "median_split"])
            if isinstance(graph_strategies, str):
                graph_strategies = [graph_strategies]
            for strategy in graph_strategies:
                graph_settings = dict(seed_settings, GRAPH_STRATEGY=strategy)
                sim, cov = build_similarity_matrices(X_tr, y_tr, graph_settings)
                simple_cliques = _collect_mfcf_cliques(sim, cov, graph_settings)
                if not simple_cliques:
                    tqdm.write(f"[seed {seed}] No cliques found for {strategy}; skipping.")
                    continue
                with _torch_seed_context(init_seed):
                    hnn_model, hnn_meta = _build_hnn(
                        simple_cliques,
                        seed_settings,
                        device=seed_settings["DEVICE"],
                        readout_mode=readout_mode,
                    )
                label = f"{seed}_{strategy}_HNN"
                entries.append((label, hnn_model, hnn_meta))
                meta_by_label[label] = hnn_meta
                info_by_label[label] = {"model_type": "learned", "graph_strategy": strategy}
                metrics_by_label[label] = _compute_connection_metrics(
                    _connection_set_from_meta(hnn_meta), oracle_conn_set, total_possible
                )

        if _include("tabpfn"):
            if TabPFNRegressor is None:
                if not tabpfn_warned_unavailable:
                    tqdm.write(f"TabPFN unavailable, skipping tabpfn baseline: {_TABPFN_IMPORT_ERROR}")
                    tabpfn_warned_unavailable = True
            elif not tabpfn_runtime_disabled:
                tabpfn_label = f"{seed}_TabPFN"
                try:
                    tabpfn_row, tabpfn_pred = _run_tabpfn_inference(
                        label=tabpfn_label,
                        seed=seed,
                        settings=seed_settings,
                        X_tr=X_tr,
                        y_tr=y_tr,
                        X_te=X_te,
                        y_te=y_te,
                        collect_predictions=collect_predictions,
                    )
                except Exception as exc:
                    if tabpfn_explicit:
                        raise RuntimeError(
                            "TabPFN baseline failed. Ensure access to the pretrained weights "
                            "(for v2.5 this may require Hugging Face authentication)."
                        ) from exc
                    tqdm.write(f"TabPFN baseline failed; skipping for remaining seeds: {exc}")
                    tabpfn_runtime_disabled = True
                else:
                    tabpfn_rows.append(tabpfn_row)
                    tabpfn_preds.extend(tabpfn_pred)
                    info_by_label[tabpfn_label] = {"model_type": "tabpfn"}

        if not entries and not pre_trained_entries and not tabpfn_rows:
            raise ValueError("No models selected to train. Check --models.")

        trained = []
        if entries:
            trained.extend(
                _train_models(
                    entries,
                    X_tr,
                    y_tr,
                    X_val,
                    y_val,
                    seed_settings,
                    X_te=X_te,
                    y_te=y_te,
                    gt_phi=phi_gt_tr,
                    gt_phi_val=phi_gt_val,
                    gt_phi_te=phi_gt_te,
                    gt_phi_by_order=phi_gt_by_order_tr,
                    gt_phi_val_by_order=phi_gt_by_order_val,
                    gt_phi_te_by_order=phi_gt_by_order_te,
                )
            )
        if pre_trained_entries:
            trained.extend(pre_trained_entries)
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
            collect_predictions=collect_predictions,
        )
        if tabpfn_rows:
            model_rows.extend(tabpfn_rows)
            preds.extend(tabpfn_preds)

        for row in model_rows:
            label = row["model"]
            row["num_samples"] = int(seed_settings["NUM_SAMPLES"])
            row["num_vars"] = int(seed_settings["NUM_VARS"])
            row.update(info_by_label.get(label, {}))
            row.update(metrics_by_label.get(label, {}))

        if collect_predictions:
            prediction_records.extend(preds)

        if collect_weights:
            missing_weight_models = []
            for label, model, _, _ in trained:
                rows = _collect_pre_activation_weight_rows(
                    seed=seed,
                    model_label=label,
                    model=model,
                    model_info=info_by_label.get(label, {}),
                )
                if rows:
                    weight_records.extend(rows)
                else:
                    missing_weight_models.append(label)
            if missing_weight_models:
                tqdm.write(
                    f"[seed {seed}] Warning: no pre-activation weights extracted for: {missing_weight_models}"
                )

        if collect_learning:
            for label, _, history, _ in trained:
                train_curve = history.get("train_loss", [])
                val_curve = history.get("val_loss", [])
                grad_curve = history.get("grad_norm", [])
                grad_instability = history.get("grad_instability", [])
                update_ratio = history.get("update_ratio", [])
                grad_cos = history.get("grad_cos", [])
                stable_rank = history.get("stable_rank", [])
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
                    len(grad_curve),
                    len(grad_instability),
                    len(update_ratio),
                    len(grad_cos),
                    len(stable_rank),
                    len(cka_gt),
                    len(val_cka),
                    len(test_cka),
                    len(test_curve) if test_curve else len(train_curve),
                    len(test_r2_curve) if test_r2_curve else len(train_curve),
                )
                for offset in range(epochs_tracked):
                    per_order = sorted(
                        set(cka_by_order) | set(val_cka_by_order) | set(test_cka_by_order)
                    )
                    learning_records.append(
                        {
                            "seed": seed,
                            "model": label,
                            "epoch": offset + 1,
                            "train_loss": train_curve[offset],
                            "val_loss": val_curve[offset],
                            "test_loss": test_curve[offset] if test_curve else np.nan,
                            "test_r2": test_r2_curve[offset] if test_r2_curve else np.nan,
                            "grad_norm": grad_curve[offset],
                            "grad_instability": grad_instability[offset],
                            "update_ratio": update_ratio[offset],
                            "grad_cos": grad_cos[offset],
                            "stable_rank": stable_rank[offset],
                            "cka_gt": cka_gt[offset],
                            "val_cka": val_cka[offset],
                            "test_cka": test_cka[offset],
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
                        }
                    )

        if collect_structures:
            for label, meta in meta_by_label.items():
                entry = {
                    "seed": seed,
                    "model": label,
                    **info_by_label.get(label, {}),
                    **metrics_by_label.get(label, {}),
                }
                if meta and isinstance(meta, dict):
                    entry.update(
                        {
                            "layer_sizes": meta.get("layer_sizes"),
                            "connection_counts": [len(conn) for conn in meta.get("connections", [])],
                            "connections": meta.get("connections"),
                            "cliques": meta.get("cliques"),
                        }
                    )
                structure_records.append(entry)

        df = pd.DataFrame(model_rows)
        summary_frames.append(df)

        if save_config:
            df.to_csv(seed_dir / "results.csv", index=False)
            (seed_dir / "config.json").write_text(json.dumps(seed_settings, indent=2))
            _save_df(df, seed_dir, "results_df")
            if collect_learning:
                seed_learning_df = pd.DataFrame(learning_records[learning_start:])
                _save_df(seed_learning_df, seed_dir, "learning_df")
            if collect_structures:
                seed_structure_df = pd.DataFrame(structure_records[structure_start:])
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

    results_df = pd.concat(summary_frames, ignore_index=True) if summary_frames else pd.DataFrame()
    learning_df = pd.DataFrame(learning_records)
    structure_df = pd.DataFrame(structure_records)
    preds_df = pd.DataFrame(prediction_records)
    return results_df, learning_df, structure_df, preds_df


def _save_df(df: pd.DataFrame, out_dir: Path, name: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_pickle(out_dir / f"{name}.pkl")


def _plot_pruning_mlp_oracle_r2(results_df: pd.DataFrame, out_dir: Path) -> None:
    if results_df.empty or "model_type" not in results_df.columns or "test_r2" not in results_df.columns:
        return

    model_order = [
        "oracle",
        "matched_mlp",
        "matched_mlp_l1",
        "matched_plain_mlp",
        "matched_plain_mlp_l1",
        "matched_mlp_prune_global_oneshot",
        "matched_mlp_prune_layerwise_oneshot",
        "matched_mlp_imp_global_rewind",
        "matched_mlp_imp_layerwise_rewind",
    ]
    label_map = {
        "oracle": "Oracle HNN",
        "matched_mlp": "Matched MLP",
        "matched_mlp_l1": "Matched MLP (L1)",
        "matched_plain_mlp": "Matched Plain MLP",
        "matched_plain_mlp_l1": "Matched Plain MLP (L1)",
        "matched_mlp_prune_global_oneshot": "One-shot Global",
        "matched_mlp_prune_layerwise_oneshot": "One-shot Layerwise",
        "matched_mlp_imp_global_rewind": "IMP Global Rewind",
        "matched_mlp_imp_layerwise_rewind": "IMP Layerwise Rewind",
    }

    plot_df = results_df.loc[results_df["model_type"].isin(model_order), ["model_type", "test_r2"]].copy()
    if plot_df.empty:
        return
    plot_df["test_r2"] = pd.to_numeric(plot_df["test_r2"], errors="coerce")

    data = []
    labels = []
    kept_model_types = []
    for model_type in model_order:
        vals = plot_df.loc[plot_df["model_type"] == model_type, "test_r2"].dropna()
        if vals.empty:
            continue
        data.append(vals.to_numpy())
        labels.append(label_map.get(model_type, model_type))
        kept_model_types.append(model_type)

    if not data:
        return

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.boxplot(data, labels=labels, showmeans=True)
    ax.set_title("Test R2 Comparison: Oracle vs MLP vs Pruning Models")
    ax.set_ylabel("Test R2")
    ax.set_xlabel("Model")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    fig.tight_layout()
    fig.savefig(out_dir / "r2_comparison_pruning_mlp_oracle.png", dpi=200)
    plt.close(fig)

    summary = (
        plot_df.loc[plot_df["model_type"].isin(kept_model_types)]
        .groupby("model_type")["test_r2"]
        .agg(count="count", mean="mean", std="std", min="min", max="max")
        .reset_index()
    )
    summary["label"] = summary["model_type"].map(label_map).fillna(summary["model_type"])
    summary.to_csv(out_dir / "r2_comparison_pruning_mlp_oracle_summary.csv", index=False)


def _split_hessian_eigvals(df: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    if df.empty or "hessian_eigvals" not in df.columns:
        return df
    cols = [c for c in ("seed", "model", "epoch", "hessian_eigvals") if c in df.columns]
    hessian_df = df[cols].copy()
    _save_df(hessian_df, out_dir, "hessian_eigvals_df")
    return df.drop(columns=["hessian_eigvals"])


def _parse_list(arg: str, cast=float) -> list:
    return [cast(x.strip()) for x in arg.split(",") if x.strip()]


def _parse_models(arg: str) -> List[str]:
    return [x.strip().lower() for x in arg.split(",") if x.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Oracle vs learned/random HNN sweep with iso/overparam baselines."
    )
    parser.add_argument("--output-dir", type=str, default="run_oracle_rewire_sweep")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--seeds", type=str, default=None, help="Comma-separated seed list")
    parser.add_argument("--tpr-grid", type=str, default=None, help="Comma-separated TPR grid values")
    parser.add_argument(
        "--overparam-fpr-grid",
        type=str,
        default=None,
        help="Comma-separated FPR grid values for overparam baselines",
    )
    parser.add_argument(
        "--models",
        type=str,
        default=None,
        help=(
            "Comma-separated model types to train. "
            "Options: oracle,ft_transformer,matched_mlp,matched_mlp_l1,matched_mlp_prune_global_oneshot,"
            "matched_mlp_prune_layerwise_oneshot,matched_mlp_imp_global_rewind,"
            "matched_mlp_imp_layerwise_rewind,matched_plain_mlp,matched_plain_mlp_l1,"
            "shuffled,underparam_random,random_iso,overparam_random,learned,tabpfn"
        ),
    )
    parser.add_argument(
        "--mlp-l1-lambda",
        type=float,
        default=None,
        help="L1 coefficient used by matched_mlp_l1 and matched_plain_mlp_l1",
    )
    parser.add_argument("--no-predictions", action="store_true", help="Skip storing per-sample predictions")
    args = parser.parse_args()

    settings = dict(BASE_SETTINGS)
    if args.device is not None:
        settings["DEVICE"] = args.device
    if args.seeds:
        settings["SEEDS"] = _parse_list(args.seeds, cast=int)
    if args.tpr_grid:
        settings["TPR_GRID"] = _parse_list(args.tpr_grid, cast=float)
    if args.overparam_fpr_grid:
        settings["OVERPARAM_FPR_GRID"] = _parse_list(args.overparam_fpr_grid, cast=float)
    if args.models:
        settings["MODELS"] = _parse_models(args.models)
    if args.mlp_l1_lambda is not None:
        settings["MLP_L1_LAMBDA"] = float(args.mlp_l1_lambda)

    output_dir = Path(args.output_dir).resolve()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = output_dir.parent / f"{output_dir.name}_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)

    results_df, learning_df, structure_df, preds_df = run_pipeline(
        settings,
        output_dir=output_dir,
        collect_predictions=not args.no_predictions,
    )
    _plot_pruning_mlp_oracle_r2(results_df, output_dir)

    print(f"Saved results to: {output_dir}")


if __name__ == "__main__":
    if not torch.cuda.is_available() and BASE_SETTINGS.get("DEVICE") == "cuda":
        print("Warning: CUDA not available. Consider passing --device cpu.")
    main()
