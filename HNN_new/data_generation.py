"""
dataset_generator.py
--------------------
Handles the generation of synthetic graph-structured data.
Supports both Erdos-Renyi (Random) and Block-Diagonal (Cluster) structures.
Now supports targets generated from ANY simplex order (Edges, Triangles, Tetrahedra...).
"""

from __future__ import annotations

import itertools
import random
from collections import defaultdict
from typing import Dict, List, Tuple, Any, Optional

import networkx as nx
import numpy as np

Array = np.ndarray
Simplices = Dict[int, List[Tuple[int, ...]]]

# ==============================================================================
# 1. Graph & Precision Matrix Generators
# ==============================================================================

def generate_precision_erdos_renyi(
    n: int,
    edge_prob: float = 0.2,
    seed: int | None = None,
) -> Tuple[Array, nx.Graph]:
    """Generates a precision matrix based on a random Erdos-Renyi topology."""
    rng = np.random.default_rng(seed)
    G = nx.erdos_renyi_graph(n=n, p=edge_prob, seed=seed)
    prec = np.zeros((n, n))
    
    for u, v in G.edges():
        weight = rng.uniform(0.2, 0.5)
        if rng.random() > 0.5: 
            weight *= -1
        prec[u, v] = weight
        prec[v, u] = weight
        
    row_sum = np.sum(np.abs(prec), axis=1)
    np.fill_diagonal(prec, row_sum + 0.2)
    return prec, G

def generate_precision_blocks(
    n: int,
    *,
    ensure_pd: bool = True,
    sparsity: float = 0.2,
    w_min: float = 0.5,
    w_max: float = 0.9,
    diag_margin: float = 0.2,
    max_cluster_size: int | None = None,
    seed: int | None = None,
    allow_overlap: bool = True,
) -> Tuple[Array, nx.Graph]:
    """Generates a precision matrix with overlapping block structure."""
    if n <= 0: raise ValueError("n must be positive")

    py_rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    clusters: List[List[int]] = []
    overlap_sizes: List[int] = []
    remaining_vars = n
    first_upper = n if max_cluster_size is None else min(n, max_cluster_size)
    first_cluster_size = py_rng.randint(1, max(1, first_upper))
    clusters.append(list(range(first_cluster_size)))
    remaining_vars -= first_cluster_size
    start_idx = first_cluster_size

    while remaining_vars > 0:
        prev_cluster = clusters[-1]
        max_overlap = len(prev_cluster) - 1 if allow_overlap else 0
        overlap_size = py_rng.randint(0, max_overlap) if max_overlap > 0 else 0
        overlap_sizes.append(overlap_size)

        max_size = remaining_vars + overlap_size
        if max_cluster_size is not None: max_size = min(max_size, max_cluster_size)
        min_size = overlap_size + 1
        if max_size < min_size: max_size = min_size 

        next_cluster_size = py_rng.randint(min_size, max_size)
        pending = sum(len(c) for c in clusters) + next_cluster_size - sum(overlap_sizes)
        if pending > n:
             next_cluster_size = n - (sum(len(c) for c in clusters) - sum(overlap_sizes)) + overlap_size

        new_cluster = list(range(start_idx - overlap_size, start_idx - overlap_size + next_cluster_size))
        clusters.append(new_cluster)
        remaining_vars -= (next_cluster_size - overlap_size)
        start_idx += (next_cluster_size - overlap_size)
    overlap_sizes.append(0)

    prec = np.zeros((n, n), dtype=float)
    for cluster in clusters:
        size = len(cluster)
        block = np_rng.uniform(w_min, w_max, (size, size))
        block = np.triu(block, 1)
        mask = np_rng.random((size, size)) < (1.0 - sparsity)
        mask = np.triu(mask, 1)
        block *= mask
        block = block + block.T
        idx = np.ix_(cluster, cluster)
        prec[idx] += block
    prec = (prec + prec.T) / 2.0

    if ensure_pd:
        row_abs_sum = np.sum(np.abs(prec), axis=1) - np.abs(np.diag(prec))
        np.fill_diagonal(prec, row_abs_sum + diag_margin)
        prec += 1e-6 * np.eye(n)
        
    adj = (np.abs(prec) > 1e-5).astype(float)
    np.fill_diagonal(adj, 0)
    G = nx.from_numpy_array(adj)
    return prec, G

# ==============================================================================
# 2. Data & Target Generation
# ==============================================================================

def generate_multivariate_normal(n_samples, cov_matrix, seed=None):
    rng = np.random.default_rng(seed)
    return rng.multivariate_normal(np.zeros(cov_matrix.shape[0]), cov_matrix, size=n_samples)


def generate_independent_normal(n_samples, n, seed=None):
    rng = np.random.default_rng(seed)
    return rng.standard_normal(size=(n_samples, n))

def simplices_from_precision(precision, tol=0.0, min_size=2):
    mask = np.abs(precision) > tol
    np.fill_diagonal(mask, False)
    G = nx.from_numpy_array(mask)
    simplices = defaultdict(list)
    for clique in nx.find_cliques(G):
        clique = tuple(sorted(clique))
        for k in range(min_size, len(clique) + 1):
            for subset in itertools.combinations(clique, k):
                simplices[k].append(subset)
    return {k: sorted(set(subsets)) for k, subsets in simplices.items() if k >= min_size}

def _sample_simplices_with_closure(simplices, subset_ratio, rng):
    selected = defaultdict(list)
    seen = defaultdict(set)
    def add_shape(nodes):
        size = len(nodes)
        if nodes not in seen[size]:
            seen[size].add(nodes)
            selected[size].append(nodes)
        for sub_size in range(2, size):
            for subset in itertools.combinations(nodes, sub_size):
                if subset not in seen[sub_size]:
                    seen[sub_size].add(subset)
                    selected[sub_size].append(subset)
    for size in sorted(simplices.keys()):
        pool = simplices[size]
        if not pool: continue
        n_take = int(np.ceil(subset_ratio * len(pool)))
        n_take = max(1, min(len(pool), n_take))
        if n_take == len(pool): choices = pool
        else:
            idx = rng.choice(len(pool), size=n_take, replace=False)
            choices = [pool[i] for i in idx]
        for nodes in choices: add_shape(tuple(nodes))
    return dict(selected)

# ------------------------------------------------------------------------------
# NEW: Multi-order Simplicial Targets
# ------------------------------------------------------------------------------
# def _build_targets_simplicial(
#     X: Array, 
#     shapes: Simplices, 
#     rng: np.random.Generator, 
#     noise_std: float = 0.5
# ) -> Array:
#     """
#     Y = sum_{simplices S} alpha_S * Interaction(X_S) + epsilon
    
#     Iterates through ALL orders present in `shapes` (Edges, Triangles, Tetrahedra...),
#     not just edges.
#     """
#     y = np.zeros(X.shape[0])
#     total_interactions = 0
    
#     # Iterate over all simplex orders found (2=Edges, 3=Triangles...)
#     for order in sorted(shapes.keys()):
#         simplices_list = shapes[order]
#         if not simplices_list:
#             continue
            
#         print(f"   -> Adding interactions from {len(simplices_list)} simplices of order {order}...")
        
#         for simplex_nodes in simplices_list:
#             # Define a random weight for this specific interaction
#             # Higher orders might have smaller weights to keep scale reasonable? 
#             # For now, uniform random.
#             alpha = rng.uniform(-1, 1)
            
#             # Interaction: Sum of variables inside the Sine function.
#             # Y += alpha * sin(X_i + X_j + X_k + ...)
#             # This is learnable by HNN nodes at layer `order`.
            
#             # Select columns for this simplex
#             cols = list(simplex_nodes)
            
#             # Calculate sum of features for this simplex
#             simplex_sum = np.sum(X[:, cols], axis=1)
            
#             # Non-linear interaction
#             interaction = np.sin(simplex_sum)
            
#             y += alpha * interaction
#             total_interactions += 1

#     if total_interactions == 0:
#         print("Warning: No simplices found. Y will be pure noise.")
#         return rng.normal(0, noise_std, size=(X.shape[0], 1))

#     y += rng.normal(0, noise_std, size=y.shape)
#     return y.reshape(-1, 1)

# New data generation funciton, a family of nonlinear functions are chosen at random for each simplical interaction
def _build_targets_simplicial(
    X: Array, 
    shapes: Simplices, 
    rng: np.random.Generator, 
    noise_std: float = 0.5,
    normalize_each: bool = True,
) -> Tuple[Array, Dict[Tuple[int, ...], float], Dict[Tuple[int, ...], str], Array, float]:
    """
    Y = sum_{simplices S} alpha_S * f_S( sum_{i in S} X_i ) + epsilon

    - Uses ALL orders present in `shapes` (edges, triangles, ...).
    - Each simplex S gets a randomly chosen nonlinear function f_S
      from a fixed family of functions.
    """

    # Family of nonlinearities.
    # Each entry: (name, function(z, rng) -> interaction)
    nonlinear_fns = [
        ("sin",      lambda z, r: np.sin(z)),
        ("cos",      lambda z, r: np.cos(z)),
        ("tanh",     lambda z, r: np.tanh(z)),
        ("sigmoid0", lambda z, r: 2.0 / (1.0 + np.exp(-z)) - 1.0),  # centered sigmoid
        ("quad",     lambda z, r: (z**2) / (1.0 + np.abs(z))),      # tamed quadratic
        ("cubic",    lambda z, r: (z**3) / (1.0 + z**2)),           # tamed cubic
        ("relu",     lambda z, r: np.maximum(z, 0.0)),
        # Gaussian bump with slightly random width
        ("gauss",    lambda z, r: np.exp(-0.5 * (z / (1.0 + 0.5 * r.random()))**2)),
    ]

    y = np.zeros(X.shape[0])
    total_interactions = 0
    gt_coeffs = {}
    gt_functions = {}
    gt_feature_std = {}
    gt_feature_keys = []
    phi_cols = []

    for order in sorted(shapes.keys()):
        simplices_list = shapes[order]
        if not simplices_list:
            continue

        print(f"   -> Adding interactions from {len(simplices_list)} simplices of order {order}...")

        for simplex_nodes in simplices_list:
            cols = list(simplex_nodes)
            simplex_sum = np.sum(X[:, cols], axis=1)

            # Pick a random nonlinearity for this simplex
            fn_name, fn = nonlinear_fns[rng.integers(len(nonlinear_fns))]
            interaction = fn(simplex_sum, rng)

            # Optional: normalize each interaction so different f_S
            # contribute on similar scale
            if normalize_each:
                std = interaction.std()
                if std > 1e-6:
                    interaction = interaction / std

            # Random coefficient alpha_S
            alpha = rng.uniform(-1, 1)
            key = tuple(simplex_nodes)
            gt_coeffs[key] = alpha
            gt_functions[key] = fn_name
            gt_feature_std[key] = float(interaction.std())
            gt_feature_keys.append(key)
            phi_cols.append(interaction)

            y += alpha * interaction
            total_interactions += 1

    if total_interactions == 0:
        print("Warning: No simplices found. Y will be pure noise.")
        empty_phi = np.zeros((X.shape[0], 0), dtype=float)
        return rng.normal(0, noise_std, size=(X.shape[0], 1)), gt_coeffs, gt_functions, gt_feature_std, gt_feature_keys, empty_phi, 0.0

    # Add Gaussian noise
    y += rng.normal(0, noise_std, size=y.shape)
    phi = np.stack(phi_cols, axis=1) if phi_cols else np.zeros((X.shape[0], 0), dtype=float)
    if phi.size == 0:
        sr_phi = 0.0
    else:
        _, S, _ = np.linalg.svd(phi, full_matrices=False)
        sum_sq = np.sum(S ** 2)
        sr_phi = float((np.sum(S) ** 2) / sum_sq) if sum_sq > 0 else 0.0
    return y.reshape(-1, 1), gt_coeffs, gt_functions, gt_feature_std, gt_feature_keys, phi, sr_phi

def build_targets_from_simplices(X, shapes, f_type="simplicial", rng=None, target_params=None):
    if rng is None: rng = np.random.default_rng()
    
    # "pairwise" alias mapped to the new general function
    if f_type in ["pairwise", "simplicial"]:
        return _build_targets_simplicial(X, shapes, rng)
        
    raise ValueError(f"Unknown f_type: {f_type}")

# ==============================================================================
# 3. Main Pipeline Function
# ==============================================================================

def generate_dataset(
    *,
    n_samples: int = 5000,
    subset_ratio: float = 0.2,
    simplex_tol: float = 0.0,
    data_seed: int | None = None,
    n: int = 30,
    graph_type: str = "erdos_renyi",
    edge_prob: float = 0.2,
    ensure_pd: bool = True,
    sparsity: float = 0.3,
    w_min: float = 0.5,
    w_max: float = 0.9,
    diag_margin: float = 0.1,
    max_cluster_size: int | None = None,
    precision_seed: int | None = None,
    allow_overlap: bool = True,
    independent_x: bool = False,
    f_type: str = "simplicial",  # Changed default to generic name
    target_params: Dict[str, float] | None = None,
) -> Dict[str, object]:
    
    gt_extra = {}
    
    # 1. Generate Precision
    if graph_type == "erdos_renyi":
        precision, G = generate_precision_erdos_renyi(n, edge_prob, precision_seed)
    elif graph_type == "block":
        precision, G = generate_precision_blocks(
            n, ensure_pd=ensure_pd, sparsity=sparsity, w_min=w_min, 
            w_max=w_max, diag_margin=diag_margin, max_cluster_size=max_cluster_size,
            seed=precision_seed, allow_overlap=allow_overlap
        )
    else:
        raise ValueError(f"Unknown graph_type: {graph_type}")

    gt_extra["graph_obj"] = G

    # 2. Generate X
    cov = np.linalg.inv(precision)
    if independent_x:
        X = generate_independent_normal(n_samples, n, seed=data_seed)
    else:
        X = generate_multivariate_normal(n_samples, cov, seed=data_seed)

    # 3. Find shapes (Edges, Triangles...)
    simplices = simplices_from_precision(precision, tol=simplex_tol, min_size=2)
    simplices_counts = {order: len(shapes) for order, shapes in simplices.items()}

    # 4. Select subset
    rng = np.random.default_rng(data_seed)
    selected_shapes = _sample_simplices_with_closure(simplices, subset_ratio, rng)
    selected_counts = {order: len(shapes) for order, shapes in selected_shapes.items()}
    
    # 5. Generate Y (Now uses ALL selected shapes via 'simplicial')
    y, gt_coeffs, gt_functions, gt_feature_std, gt_feature_keys, gt_feature_matrix, sr_phi = build_targets_from_simplices(
        X,
        selected_shapes,
        f_type=f_type,
        rng=rng,
        target_params=target_params,
    )

    gt = {
        "precision": precision,
        "covariance": cov,
        "independent_x": bool(independent_x),
        "simplices_counts": simplices_counts,
        "selected_simplices": selected_shapes,
        "selected_counts": selected_counts,
        "gt_coeffs": gt_coeffs,
        "gt_functions": gt_functions,
        "gt_feature_std": gt_feature_std,
        "gt_feature_keys": gt_feature_keys,
        "gt_feature_matrix": gt_feature_matrix,
        "gt_feature_keys_by_order": {},
        "gt_feature_matrix_by_order": {},
        "gt_feature_stable_rank": sr_phi,
        **gt_extra
    }
    if gt_feature_keys and gt_feature_matrix is not None and gt_feature_matrix.size > 0:
        idx_by_order: Dict[int, List[int]] = {}
        keys_by_order: Dict[int, List[Tuple[int, ...]]] = {}
        for col_idx, key in enumerate(gt_feature_keys):
            order = len(key)
            idx_by_order.setdefault(order, []).append(col_idx)
            keys_by_order.setdefault(order, []).append(key)
        gt["gt_feature_keys_by_order"] = keys_by_order
        gt["gt_feature_matrix_by_order"] = {
            order: gt_feature_matrix[:, idxs] for order, idxs in idx_by_order.items()
        }
    return {"X": X.astype(np.float32), "y": y.astype(np.float32), "gt": gt}

# ==============================================================================
# 4. Visualization & Testing
# ==============================================================================

def test_and_visualize():
    import matplotlib.pyplot as plt
    import seaborn as sns
    
    print("--- Running Data Generation Test ---")
    
    n_nodes = 15
    data = generate_dataset(
        n=n_nodes, 
        n_samples=2000, 
        graph_type="block", 
        sparsity=0.2,
        max_cluster_size=4, # Allow larger clusters to get tetrahedra (order 4)
        allow_overlap=True,
        f_type="simplicial",
        subset_ratio=1.0,
        precision_seed=5454
    )
    
    X = data['X']
    y = data['y']
    gt = data['gt']
    prec = gt['precision']
    simplices = gt['selected_simplices']
    
    print(f"Data Generated: X={X.shape}, y={y.shape}")
    print(f"Simplices found: {gt['selected_counts']}")

    # --- Plot 1: Precision Matrix (Heatmap) ---
    plt.figure(figsize=(10, 8))
    sns.heatmap(prec, cmap="RdBu_r", center=0, square=True, cbar_kws={"shrink": 0.8})
    plt.title("Ground Truth Precision Matrix (Block Structure)")
    plt.tight_layout()
    plt.show()

    # --- Plot 2: Adjacency Graph (Network Topology) ---
    if 'graph_obj' in gt:
        G = gt['graph_obj']
    else:
        adj = (np.abs(prec) > 1e-5).astype(int)
        np.fill_diagonal(adj, 0)
        G = nx.from_numpy_array(adj)
    
    plt.figure(figsize=(12, 10))
    pos = nx.kamada_kawai_layout(G)
    # Draw with labels
    nx.draw_networkx_nodes(G, pos, node_size=600, node_color="orange", alpha=0.8)
    nx.draw_networkx_edges(G, pos, edge_color="gray", alpha=0.4, width=1.0)
    nx.draw_networkx_labels(G, pos, font_size=12, font_color="black", font_weight="bold")
    plt.title(f"Graph Topology (Nodes: {n_nodes}, Edges: {len(G.edges())})")
    plt.axis('off')
    plt.tight_layout()
    plt.show()

    # --- Plot 3: Target Variable Distribution ---
    plt.figure(figsize=(10, 6))
    sns.histplot(y, kde=True, color="purple", bins=40)
    plt.title(f"Target Variable (y) Distribution\n(Mean: {np.mean(y):.2f}, Std: {np.std(y):.2f})")
    plt.xlabel("Target Value")
    plt.tight_layout()
    plt.show()

    # --- Plot 4: Clique/Simplex Size Distribution ---
    plt.figure(figsize=(10, 6))
    simplex_sizes = []
    for order, shapes in simplices.items():
        simplex_sizes.extend([order] * len(shapes))
        
    if simplex_sizes:
        ax = sns.countplot(x=simplex_sizes, palette="viridis")
        plt.title("Distribution of Simplex Sizes Used for Y\n(Includes Triangles/Tetrahedra!)")
        plt.xlabel("Simplex Order (2=Edge, 3=Triangle, 4=Tetrahedron)")
        plt.ylabel("Count")
        for p in ax.patches:
            ax.annotate(f'{int(p.get_height())}', (p.get_x() + p.get_width() / 2., p.get_height()), 
                        ha='center', va='bottom', fontsize=12)
    else:
        plt.text(0.5, 0.5, "No Simplices Found", ha='center', fontsize=14)

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    test_and_visualize()
