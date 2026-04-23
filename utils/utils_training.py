import time
from typing import Dict, List, Tuple, Optional
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset
from sklearn.metrics import mean_squared_error, r2_score
from tqdm import tqdm

import math
from torch.optim.optimizer import Optimizer

class CAdam(Optimizer):
    """
    Implements Cautious Adam (C-Adam).
    
    It modifies the Adam update rule by masking updates where the 
    momentum and the gradient are not aligned (i.e., pointing in opposite directions).
    
    Reference: "Cautious Optimizers" (Jiang et al., 2024)
    """
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0):
        if not 0.0 <= lr:
            raise ValueError("Invalid learning rate: {}".format(lr))
        if not 0.0 <= eps:
            raise ValueError("Invalid epsilon value: {}".format(eps))
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError("Invalid beta parameter at index 0: {}".format(betas[0]))
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError("Invalid beta parameter at index 1: {}".format(betas[1]))
            
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super(CAdam, self).__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            params_with_grad = []
            grads = []
            exp_avgs = []
            exp_avg_sqs = []
            state_steps = []
            
            beta1, beta2 = group['betas']

            for p in group['params']:
                if p.grad is not None:
                    params_with_grad.append(p)
                    if p.grad.is_sparse:
                        raise RuntimeError('CAdam does not support sparse gradients')
                    grads.append(p.grad)

                    state = self.state[p]
                    # Lazy state initialization
                    if len(state) == 0:
                        state['step'] = 0
                        state['exp_avg'] = torch.zeros_like(p, memory_format=torch.preserve_format)
                        state['exp_avg_sq'] = torch.zeros_like(p, memory_format=torch.preserve_format)

                    exp_avgs.append(state['exp_avg'])
                    exp_avg_sqs.append(state['exp_avg_sq'])
                    state_steps.append(state['step'])

            for i, param in enumerate(params_with_grad):
                grad = grads[i]
                exp_avg = exp_avgs[i]
                exp_avg_sq = exp_avg_sqs[i]
                
                # Update step count
                self.state[param]['step'] += 1
                step = self.state[param]['step']

                # Weight decay
                if group['weight_decay'] != 0:
                    grad = grad.add(param, alpha=group['weight_decay'])

                # 1. Update Momentum (m) and Variance (v)
                exp_avg.mul_(beta1).add_(grad, alpha=1 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)

                # Bias correction
                bias_correction1 = 1 - beta1 ** step
                bias_correction2 = 1 - beta2 ** step
                
                # Denominator: sqrt(v) + eps
                denom = (exp_avg_sq.sqrt() / math.sqrt(bias_correction2)).add_(group['eps'])
                
                # Unbiased Momentum
                step_size = group['lr'] / bias_correction1
                
                # ============================================================
                # CAUTIOUS UPDATE LOGIC
                # ============================================================
                
                # 2. Compute Mask: (m * grad > 0)
                # We check alignment between the current momentum (exp_avg) and current gradient.
                mask = (exp_avg * grad > 0).float()
                
                # 3. Apply Update: w = w - lr * (m * mask) / (sqrt(v) + eps)
                # We apply the mask to the momentum term.
                # Note: We use addcdiv_. The negative sign is handled by value=-step_size.
                
                param.addcdiv_(exp_avg * mask, denom, value=-step_size)

        return loss

# ==============================================================================
# 1. New Helper Functions for Metrics
# ==============================================================================

def compute_hessian_trace(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> float:
    """
    Approximates the Trace of the Hessian using Hutchinson's Estimator.
    Trace(H) = E[v^T H v], where v is a standard normal or Rademacher vector.
    """
    model.eval()
    # Enable grad for input/params temporarily
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        return 0.0

    # Forward pass
    loss_fn = nn.MSELoss()
    pred = model(x)
    loss = loss_fn(pred.view(-1), y.view(-1))

    # First derivative (Gradient)
    grads = torch.autograd.grad(loss, params, create_graph=True, allow_unused=True)
    used = [(p, g) for p, g in zip(params, grads) if g is not None]
    if not used:
        return 0.0
    params, grads = zip(*used)

    # Random vector v (Rademacher: +1 or -1)
    v = [torch.randint_like(p, high=2) * 2 - 1 for p in params]

    # Compute Hv (Hessian-vector product) = grad(grad_loss * v)
    grad_v_prod = sum((g * v_elem).sum() for g, v_elem in zip(grads, v))
    Hv = torch.autograd.grad(grad_v_prod, params, create_graph=False, allow_unused=True)

    # Estimate Trace = v^T * (Hv)
    trace_est = sum((hv * v_elem).sum() for hv, v_elem in zip(Hv, v) if hv is not None)
    
    return trace_est.item()


def _center_kernel(K: torch.Tensor) -> torch.Tensor:
    n = K.shape[0]
    if n == 0:
        return K
    mean_row = K.mean(dim=1, keepdim=True)
    mean_col = K.mean(dim=0, keepdim=True)
    mean_all = K.mean()
    return K - mean_row - mean_col + mean_all


def compute_kernel_cka_from_features(
    phi: torch.Tensor,
    phi_ref: torch.Tensor,
) -> float:
    if phi is None or phi_ref is None:
        return float("nan")
    if phi.ndim != 2 or phi_ref.ndim != 2:
        return float("nan")
    if phi.shape[0] != phi_ref.shape[0] or phi.shape[0] < 2:
        return float("nan")
    if phi.shape[1] == 0 or phi_ref.shape[1] == 0:
        return float("nan")

    K = phi @ phi.T
    L = phi_ref @ phi_ref.T
    Kc = _center_kernel(K)
    Lc = _center_kernel(L)
    denom = torch.linalg.norm(Kc) * torch.linalg.norm(Lc)
    denom_val = float(denom.item())
    if denom_val == 0.0:
        return float("nan")
    return float((Kc * Lc).sum().item() / denom_val)


def compute_hessian_eigvals_from_features(features: torch.Tensor) -> List[float]:
    if features is None or not isinstance(features, torch.Tensor):
        return []
    if features.ndim != 2 or features.shape[1] == 0:
        return []
    if not torch.isfinite(features).all():
        return []

    phi = features.to(device="cpu", dtype=torch.float64)
    try:
        G = phi.T @ phi
        eigvals = torch.linalg.eigvalsh(G)
    except torch._C._LinAlgError:
        return []

    return [float(v) for v in eigvals.detach().cpu().tolist()]


def compute_stable_rank_from_features(features: torch.Tensor) -> float:
    if features is None or not isinstance(features, torch.Tensor):
        return float("nan")
    if not torch.isfinite(features).all():
        return float("nan")

    features_2d = features.reshape(features.shape[0], -1).detach()
    features_2d = features_2d.to(device="cpu", dtype=torch.float64)

    try:
        S = torch.linalg.svdvals(features_2d)
    except torch._C._LinAlgError:
        return float("nan")

    sum_sq = (S ** 2).sum()
    if sum_sq == 0:
        return 0.0

    rank = (S.sum() ** 2) / sum_sq
    return float(rank.item())

def compute_stable_rank(model: nn.Module, x: torch.Tensor) -> float:
    """
    Computes Stable Rank of the feature representation (activations).
    Stable Rank = (sum(sigma))^2 / sum(sigma^2)
    Requires model.forward(x, return_features=True) or similar mechanism.
    """
    model.eval()
    with torch.no_grad():
        try:
            # Try calling with return_features=True (Supported by FairDenseMLP/SimpleHNN updates)
            features = model(x, return_features=True)
        except TypeError:
            # Fallback: if model doesn't support the arg, return NaN
            return float('nan')
            
        if not isinstance(features, torch.Tensor):
            return float('nan')

        # Guard against non-finite activations (can occur with aggressive optimizers like LBFGS).
        if not torch.isfinite(features).all():
            return float("nan")

        # SVD can fail to converge on GPU for ill-conditioned matrices. Move to CPU float64
        # and catch failures so metrics don't crash training.
        features_2d = features.reshape(features.shape[0], -1).detach()
        features_2d = features_2d.to(device="cpu", dtype=torch.float64)

        try:
            S = torch.linalg.svdvals(features_2d)
        except torch._C._LinAlgError:
            return float("nan")

        # Avoid division by zero
        sum_sq = (S ** 2).sum()
        if sum_sq == 0:
            return 0.0

        rank = (S.sum() ** 2) / sum_sq
        return float(rank.item())

def _rankdata(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a)
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(len(a), dtype=float)
    sorted_a = a[order]
    i = 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and sorted_a[j + 1] == sorted_a[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i:j + 1]] = avg_rank
        i = j + 1
    return ranks

def _spearmanr(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.size < 2 or y.size < 2:
        return float("nan")
    rx = _rankdata(x)
    ry = _rankdata(y)
    rx_std = rx.std()
    ry_std = ry.std()
    if rx_std == 0 or ry_std == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])

def train_torch_model(
    model: nn.Module,
    Xtr: np.ndarray,
    ytr: np.ndarray,
    Xval: np.ndarray,
    yval: np.ndarray,
    Xte: np.ndarray = None,
    yte: np.ndarray = None,
    cfg: Dict = None,
    meta_data: Dict = None,      # clique structure (from build_hnn)
    gt_coeffs: Dict = None,      # true alphas (from generator)
    gt_importance: Dict = None,  # effective importance (|alpha| * std)
    gt_phi: np.ndarray = None,   # ground-truth feature matrix for CKA (train split)
    gt_phi_val: np.ndarray = None,   # ground-truth feature matrix for CKA (val split)
    gt_phi_te: np.ndarray = None,    # ground-truth feature matrix for CKA (test split)
    gt_phi_by_order: Dict[int, np.ndarray] = None,  # per-order GT phi (train)
    gt_phi_val_by_order: Dict[int, np.ndarray] = None,  # per-order GT phi (val)
    gt_phi_te_by_order: Dict[int, np.ndarray] = None,  # per-order GT phi (test)
):
    """
    Train a PyTorch regression model and record:
      - train / val loss
      - per-epoch mean grad L2 norm
      - grad_instability: CV over sliding window of grad norms
      - update_ratio: ||w_t - w_{t-1}|| / ||w_{t-1}||
      - grad_cos: cosine similarity of gradients on a fixed probe batch

    If meta_data + gt_coeffs are provided, also track:
      - per-clique weights for a few top ground-truth cliques
      - mean |weight| of correct vs false cliques per layer
    """
    device = torch.device(cfg["DEVICE"])
    model.to(device)

    # -----------------------------
    # 1. HNN-specific tracking setup
    # -----------------------------
    do_tracking = (meta_data is not None) and (gt_coeffs is not None)
    tracker_map: Dict[Tuple[int, int], Dict] = {}  # (order, idx) -> info
    layer_indices: Dict[int, Dict[str, List[int]]] = {}
    layer_stats: Dict[int, Dict[str, List[float]]] = {}

    if do_tracking:
        # Track top-k strongest ground-truth cliques
        sorted_coeffs = sorted(gt_coeffs.items(), key=lambda x: abs(x[1]), reverse=True)
        max_tracked = 5

        print(f"--- Selecting Top Cliques to Track ---")
        count = 0
        for clique, alpha in sorted_coeffs:
            if count >= max_tracked:
                break
            order = len(clique)
            if order in meta_data.get("cliques", {}):
                try:
                    idx = meta_data["cliques"][order].index(tuple(sorted(clique)))
                    tracker_map[(order, idx)] = {
                        "name": f"Order-{order} {clique}",
                        "true_alpha": alpha,
                        "history": [],
                    }
                    print(f"Tracking: {clique} (alpha={alpha:.4f}) -> layer order {order}, index {idx}")
                    count += 1
                except ValueError:
                    # This true clique is not present in the graph
                    pass

        # Build lookup tables for correct/false neurons per layer
        for order, clique_list in meta_data.get("cliques", {}).items():
            layer_indices[order] = {"correct": [], "false": []}
            layer_stats[order] = {"correct": [], "false": []}
            for idx, clique in enumerate(clique_list):
                key = tuple(sorted(clique))
                if gt_coeffs and key in gt_coeffs:
                    layer_indices[order]["correct"].append(idx)
                else:
                    layer_indices[order]["false"].append(idx)

    # -----------------------------
    # 2. Data & optimisation setup
    # -----------------------------
    dataset = TensorDataset(
        torch.tensor(Xtr).float(),
        torch.tensor(ytr).float()
    )
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=cfg["BATCH_SIZE"],
        shuffle=True,
    )

    Xval_t = torch.tensor(Xval).float().to(device)
    yval_t = torch.tensor(yval).float().to(device)
    Xte_t = None
    yte_t = None
    if Xte is not None and yte is not None:
        Xte_t = torch.tensor(Xte).float().to(device)
        yte_t = torch.tensor(yte).float().to(device)

    loss_fn = nn.MSELoss()
    optimizer_type = str(cfg.get("OPTIMIZER", "Adam"))
    optimizer_key = optimizer_type.lower()

    if optimizer_key == "cadam":
        opt = CAdam(model.parameters(), lr=cfg["LR"])
    elif optimizer_key == "sgd":
        momentum = float(cfg.get("SGD_MOMENTUM", 0.0))
        opt = torch.optim.SGD(model.parameters(), lr=cfg["LR"], momentum=momentum)
    elif optimizer_key == "adagrad":
        opt = torch.optim.Adagrad(model.parameters(), lr=cfg["LR"])
    elif optimizer_key == "rmsprop":
        momentum = float(cfg.get("RMSPROP_MOMENTUM", 0.0))
        alpha = float(cfg.get("RMSPROP_ALPHA", 0.99))
        opt = torch.optim.RMSprop(
            model.parameters(),
            lr=cfg["LR"],
            momentum=momentum,
            alpha=alpha,
        )
    elif optimizer_key == "lbfgs":
        opt = torch.optim.LBFGS(model.parameters(), lr=cfg["LR"])
    else:
        opt = torch.optim.Adam(model.parameters(), lr=cfg["LR"])

    l1_lambda = float(cfg.get("L1_LAMBDA", 0.0))
    l1_scope = str(cfg.get("L1_SCOPE", "all")).lower()
    l1_include_bias = bool(cfg.get("L1_INCLUDE_BIAS", False))

    def _collect_l1_params():
        selected = []
        if l1_scope == "pre_activation":
            # Explicit hidden/pre-activation transforms in current model families.
            if hasattr(model, "layers"):
                for layer in model.layers:
                    weight = getattr(layer, "weight", None)
                    if isinstance(weight, torch.Tensor) and weight.requires_grad:
                        selected.append(weight)
                    if l1_include_bias:
                        bias = getattr(layer, "bias", None)
                        if isinstance(bias, torch.Tensor) and bias.requires_grad:
                            selected.append(bias)
            if hasattr(model, "sparse_layers"):
                for layer in model.sparse_layers:
                    weight = getattr(layer, "weight", None)
                    if isinstance(weight, torch.Tensor) and weight.requires_grad:
                        selected.append(weight)
                    if l1_include_bias:
                        bias = getattr(layer, "bias", None)
                        if isinstance(bias, torch.Tensor) and bias.requires_grad:
                            selected.append(bias)
            if selected:
                return selected

        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if not l1_include_bias and name.endswith("bias"):
                continue
            selected.append(param)
        return selected

    l1_params = _collect_l1_params() if l1_lambda > 0 else []

    def _apply_l1_penalty(base_loss: torch.Tensor) -> torch.Tensor:
        if l1_lambda <= 0.0 or not l1_params:
            return base_loss
        l1_term = sum(param.abs().sum() for param in l1_params)
        return base_loss + (l1_lambda * l1_term)

    # Fixed probe batches (train/val/test) for diagnostics
    probe_n = int(cfg.get("PROBE_BATCH", 512))
    seed_val = int(cfg.get("SEED", 0))
    rng = np.random.default_rng(seed_val)

    def _build_probe(split_x, split_y, split_gt_phi):
        if split_x is None or split_y is None:
            return None, None, None, None
        n = len(split_x)
        if n == 0:
            return None, None, None, None
        k = min(probe_n, n)
        idx = rng.choice(n, size=k, replace=False) if k > 0 else np.array([], dtype=int)
        probe_x_local = torch.tensor(split_x[idx]).float().to(device)
        probe_y_local = torch.tensor(split_y[idx]).float().to(device)
        gt_phi_probe_local = None
        if split_gt_phi is not None:
            split_gt_phi = np.asarray(split_gt_phi)
            if split_gt_phi.ndim == 1:
                split_gt_phi = split_gt_phi.reshape(-1, 1)
            if split_gt_phi.shape[0] >= k and split_gt_phi.shape[1] > 0:
                gt_phi_probe_local = torch.tensor(
                    split_gt_phi[idx]
                ).to(dtype=torch.float64, device="cpu")
        return probe_x_local, probe_y_local, gt_phi_probe_local, idx

    def _slice_gt_phi_by_order(split_gt_phi_by_order, idx):
        if split_gt_phi_by_order is None or idx is None:
            return None
        out = {}
        for order, mat in split_gt_phi_by_order.items():
            if mat is None:
                continue
            mat = np.asarray(mat)
            if mat.ndim == 1:
                mat = mat.reshape(-1, 1)
            if mat.shape[0] < len(idx) or mat.shape[1] == 0:
                continue
            out[order] = torch.tensor(mat[idx]).to(dtype=torch.float64, device="cpu")
        return out

    probe_x, probe_y, gt_phi_probe, probe_idx = _build_probe(Xtr, ytr, gt_phi)
    probe_x_val, probe_y_val, gt_phi_probe_val, probe_idx_val = _build_probe(Xval, yval, gt_phi_val)
    probe_x_te, probe_y_te, gt_phi_probe_te, probe_idx_te = _build_probe(Xte, yte, gt_phi_te)
    gt_phi_probe_by_order = _slice_gt_phi_by_order(gt_phi_by_order, probe_idx)
    gt_phi_probe_val_by_order = _slice_gt_phi_by_order(gt_phi_val_by_order, probe_idx_val)
    gt_phi_probe_te_by_order = _slice_gt_phi_by_order(gt_phi_te_by_order, probe_idx_te)

    # -----------------------------
    # 3. History & diagnostics state
    # -----------------------------
    history = {
        "train_loss": [], "val_loss": [], "grad_norm": [],
        "grad_instability": [], "update_ratio": [], "grad_cos": [],
        "val_r2": [], "test_loss": [], "test_r2": [],
        # NEW METRICS
        "stable_rank": [],
        "cka_gt": [],
        "val_cka": [],
        "test_cka": [],
        "cka_by_order": {},
        "val_cka_by_order": {},
        "test_cka_by_order": {},
        # Existing tracking
        "clique_history": tracker_map if do_tracking else {},
        "layer_weight_stats": layer_stats if do_tracking else {},
        "rank_corr": {} if do_tracking else {},
    }

    best_loss = float("inf")
    best_state = None
    bad = 0

    # for update_ratio
    prev_params_vec = None
    # for grad_cos
    prev_grad_vec = None
    # for grad_instability
    window = int(cfg.get("GRAD_CV_WINDOW", 10))

    # -----------------------------
    # 4. Training loop
    # -----------------------------
    for epoch in tqdm(range(cfg["EPOCHS"]), desc="Training"):
        model.train()
        epoch_loss = 0.0
        grad_epoch = []

        # ------- standard minibatch training -------
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            if optimizer_key == "lbfgs":
                stats = {"grad": None, "loss": None}

                def closure():
                    opt.zero_grad()
                    pred = model(xb)
                    loss = loss_fn(pred.view(-1), yb.view(-1))
                    loss = _apply_l1_penalty(loss)
                    loss.backward()
                    grad_val = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    stats["grad"] = float(grad_val)
                    stats["loss"] = float(loss.item())
                    return loss

                opt.step(closure)
                if stats["grad"] is not None:
                    grad_epoch.append(stats["grad"])
                if stats["loss"] is not None:
                    epoch_loss += stats["loss"]
            else:
                opt.zero_grad()
                pred = model(xb)
                loss = loss_fn(pred.view(-1), yb.view(-1))
                loss = _apply_l1_penalty(loss)
                loss.backward()
                grad_val = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                grad_epoch.append(float(grad_val))
                opt.step()
                epoch_loss += float(loss.item())

        # Mean train loss and grad norm
        mean_train_loss = epoch_loss / len(loader)
        history["train_loss"].append(mean_train_loss)
        mean_grad = float(np.mean(grad_epoch)) if grad_epoch else 0.0
        history["grad_norm"].append(mean_grad)

        # ------- 4a. Gradient instability (CV over recent window) -------
        if len(history["grad_norm"]) >= window:
            recent = history["grad_norm"][-window:]
            mu = float(np.mean(recent))
            sigma = float(np.std(recent))
            instab = sigma / mu
        else:
            instab = float("nan")
        history["grad_instability"].append(instab)

        # ------- 4b. Update size: ||w_t - w_{t-1}|| / ||w_{t-1}|| -------
        with torch.no_grad():
            params_vec = torch.cat([p.view(-1).detach().cpu() for p in model.parameters()])
            if prev_params_vec is None:
                history["update_ratio"].append(0.0)
            else:
                delta = (params_vec - prev_params_vec).norm().item()
                base = prev_params_vec.norm().item()
                history["update_ratio"].append(delta / base)
            prev_params_vec = params_vec  # only keep previous, not full history

        # ------- 4c. Gradient-direction stability on probe batch -------
        model.train()
        opt.zero_grad()
        if probe_x is not None and probe_y is not None:
            probe_pred = model(probe_x)
            probe_loss = loss_fn(probe_pred.view(-1), probe_y.view(-1))
            probe_loss = _apply_l1_penalty(probe_loss)
            probe_loss.backward()
        # ============================================================
        # Compute Advanced Metrics (Stable Rank, CKA)
        # ============================================================
        def _extract_features(x):
            if x is None:
                return None
            try:
                return model(x, return_features="per_layer")
            except TypeError:
                return model(x, return_features=True)

        def _normalize_features(feats):
            if isinstance(feats, (list, tuple)):
                layers = list(feats)
                concat = torch.cat(layers, dim=1) if layers else None
                return concat, layers
            if isinstance(feats, torch.Tensor):
                return feats, None
            return None, None

        def _append_layer_cka(target_hist, layers, gt_by_order):
            if layers is None:
                return
            for layer_idx, layer_feats in enumerate(layers):
                order = layer_idx + 2
                series = target_hist.setdefault(order, [])
                if gt_by_order is None or order not in gt_by_order:
                    series.append(float("nan"))
                    continue
                layer_cpu = layer_feats.detach().cpu().to(torch.float64)
                series.append(compute_kernel_cka_from_features(layer_cpu, gt_by_order[order]))

        was_training = model.training
        model.eval()
        with torch.no_grad():
            try:
                feats_raw = _extract_features(probe_x)
                feats_val_raw = _extract_features(probe_x_val)
                feats_te_raw = _extract_features(probe_x_te)
            except TypeError:
                feats_raw = None
                feats_val_raw = None
                feats_te_raw = None
        if was_training:
            model.train()

        features, features_layers = _normalize_features(feats_raw)
        features_val, features_val_layers = _normalize_features(feats_val_raw)
        features_te, features_te_layers = _normalize_features(feats_te_raw)

        if isinstance(features, torch.Tensor):
            features_cpu = features.detach().cpu().to(torch.float64)
            history["stable_rank"].append(compute_stable_rank_from_features(features_cpu))
            if gt_phi_probe is not None:
                history["cka_gt"].append(compute_kernel_cka_from_features(features_cpu, gt_phi_probe))
            else:
                history["cka_gt"].append(float("nan"))
        else:
            history["stable_rank"].append(float("nan"))
            history["cka_gt"].append(float("nan"))

        if isinstance(features_val, torch.Tensor):
            features_val_cpu = features_val.detach().cpu().to(torch.float64)
            if gt_phi_probe_val is not None:
                history["val_cka"].append(
                    compute_kernel_cka_from_features(features_val_cpu, gt_phi_probe_val)
                )
            else:
                history["val_cka"].append(float("nan"))
        else:
            history["val_cka"].append(float("nan"))

        if isinstance(features_te, torch.Tensor):
            features_te_cpu = features_te.detach().cpu().to(torch.float64)
            if gt_phi_probe_te is not None:
                history["test_cka"].append(
                    compute_kernel_cka_from_features(features_te_cpu, gt_phi_probe_te)
                )
            else:
                history["test_cka"].append(float("nan"))
        else:
            history["test_cka"].append(float("nan"))

        _append_layer_cka(history["cka_by_order"], features_layers, gt_phi_probe_by_order)
        _append_layer_cka(history["val_cka_by_order"], features_val_layers, gt_phi_probe_val_by_order)
        _append_layer_cka(history["test_cka_by_order"], features_te_layers, gt_phi_probe_te_by_order)

        if probe_x is not None and probe_y is not None:
            grad_vec = torch.cat(
                [p.grad.view(-1) for p in model.parameters() if p.grad is not None]
            ).detach().cpu()
            grad_norm = grad_vec.norm().item()

            if prev_grad_vec is None:
                cos_sim = float("nan")
            else:
                cos_sim = float(
                    (grad_vec @ prev_grad_vec) /
                    (grad_norm * (prev_grad_vec.norm().item()))
                )
            history["grad_cos"].append(cos_sim)

            prev_grad_vec = grad_vec.clone()
            opt.zero_grad()
        else:
            history["grad_cos"].append(float("nan"))

        # ------- 4d. HNN clique / layer tracking -------
        if do_tracking:
            with torch.no_grad():
                # Per-clique weights for selected ground-truth cliques
                for (order, idx), data_dict in tracker_map.items():
                    layer_idx = order - 2  # order 2 -> index 0, etc.
                    if hasattr(model, "layer_aggregators") and layer_idx < len(model.layer_aggregators):
                        agg_layer = model.layer_aggregators[layer_idx]
                        if agg_layer.weight.dim() > 1:
                            w_val = agg_layer.weight[0, idx].item()
                        else:
                            w_val = agg_layer.weight[idx].item()
                        data_dict["history"].append(w_val)

                # Layer-level stats: mean |w| for correct vs false cliques
                for order, idx_groups in layer_indices.items():
                    if order <= 1:
                        continue  # no aggregator layer corresponds to order-1 cliques
                    layer_idx = order - 2
                    if not hasattr(model, "layer_aggregators") or layer_idx >= len(model.layer_aggregators):
                        continue
                    agg_layer = model.layer_aggregators[layer_idx]
                    if agg_layer.weight.dim() > 1:
                        weights = agg_layer.weight[0].detach().cpu().numpy()
                    else:
                        weights = agg_layer.weight.detach().cpu().numpy()

                    corr_idx = [i for i in idx_groups.get("correct", []) if i < len(weights)]
                    false_idx = [i for i in idx_groups.get("false", []) if i < len(weights)]

                    corr_mean = float(np.mean(np.abs(weights[corr_idx]))) if corr_idx else float("nan")
                    false_mean = float(np.mean(np.abs(weights[false_idx]))) if false_idx else float("nan")

                    stats_entry = history["layer_weight_stats"].setdefault(
                        order, {"correct": [], "false": []}
                    )
                    stats_entry["correct"].append(corr_mean)
                    stats_entry["false"].append(false_mean)

                # Rank correlation between learned weights and GT coefficients
                weights_all = []
                gt_all = []
                for order, idx_groups in layer_indices.items():
                    if order <= 1:
                        continue
                    layer_idx = order - 2
                    if not hasattr(model, "layer_aggregators") or layer_idx >= len(model.layer_aggregators):
                        continue
                    agg_layer = model.layer_aggregators[layer_idx]
                    if agg_layer.weight.dim() > 1:
                        weights = agg_layer.weight[0].detach().cpu().numpy()
                    else:
                        weights = agg_layer.weight.detach().cpu().numpy()
                    corr_idx = [i for i in idx_groups.get("correct", []) if i < len(weights)]
                    if len(corr_idx) >= 2:
                        w = np.asarray(weights[corr_idx], dtype=float)
                        keys = [tuple(sorted(meta_data["cliques"][order][i])) for i in corr_idx]
                        if gt_importance is not None:
                            gt = np.asarray([gt_importance.get(k, 0.0) for k in keys], dtype=float)
                        else:
                            gt = np.asarray([gt_coeffs.get(k, 0.0) for k in keys], dtype=float)
                        corr_val = _spearmanr(np.abs(w), gt)
                        weights_all.append(w)
                        gt_all.append(gt)
                    else:
                        corr_val = float("nan")
                    history["rank_corr"].setdefault(order, []).append(corr_val)

                if weights_all and gt_all:
                    w_all = np.concatenate(weights_all)
                    gt_all = np.concatenate(gt_all)
                    corr_all = _spearmanr(np.abs(w_all), gt_all) if len(w_all) >= 2 else float("nan")
                else:
                    corr_all = float("nan")
                history["rank_corr"].setdefault("all", []).append(corr_all)

        # ------- 4e. Validation loss / early stopping -------
        model.eval()
        with torch.no_grad():
            v = model(Xval_t).float()
            vloss = float(loss_fn(v.view(-1), yval_t.view(-1)))
            v_pred = v.view(-1).detach().cpu().numpy()
            v_true = yval_t.view(-1).detach().cpu().numpy()
            vr2 = float(r2_score(v_true, v_pred))
        history["val_loss"].append(vloss)
        history["val_r2"].append(vr2)

        if Xte_t is not None and yte_t is not None:
            with torch.no_grad():
                t = model(Xte_t).float()
                tloss = float(loss_fn(t.view(-1), yte_t.view(-1)))
                t_pred = t.view(-1).detach().cpu().numpy()
                t_true = yte_t.view(-1).detach().cpu().numpy()
                tr2 = float(r2_score(t_true, t_pred))
            history["test_loss"].append(tloss)
            history["test_r2"].append(tr2)

        if vloss + 1e-12 < best_loss:
            best_loss = vloss
            best_state = {k: p.detach().cpu().clone() for k, p in model.state_dict().items()}
            bad = 0
        else:
            bad += 1

        if bad >= cfg["PATIENCE"]:
            break

    # Load best parameters
    if best_state:
        model.load_state_dict(best_state)

    return history


# -------------------------
# Utility helpers unchanged
# -------------------------

def evaluate_regression(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "mse": float(mean_squared_error(y_true.reshape(-1), y_pred.reshape(-1))),
        "rmse": float(np.sqrt(mean_squared_error(y_true.reshape(-1), y_pred.reshape(-1)))),
        "r2": float(r2_score(y_true.reshape(-1), y_pred.reshape(-1))),
    }


def count_trainable_params_torch(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def _train_models(
    entries,
    X_tr,
    y_tr,
    X_val,
    y_val,
    settings,
    X_te=None,
    y_te=None,
    gt_coeffs=None,
    gt_importance=None,
    gt_phi=None,
    gt_phi_val=None,
    gt_phi_te=None,
    gt_phi_by_order=None,
    gt_phi_val_by_order=None,
    gt_phi_te_by_order=None,
):
    trained = []
    for entry in entries:
        if len(entry) == 2:
            label, model = entry
            meta_data = None
        else:
            label, model, meta_data = entry
        use_cuda_metrics = bool(torch.cuda.is_available() and str(settings.get("DEVICE", "cpu")).startswith("cuda"))
        if use_cuda_metrics:
            # Keep timing consistent with CUDA async execution and capture clean peak stats per model.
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
            cfg=settings,
            meta_data=meta_data,
            gt_coeffs=gt_coeffs,
            gt_importance=gt_importance,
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
        trained.append((label, model, history, train_time))
    return trained


def _evaluate_models(trained_entries, X_val, y_val, X_te, y_te, settings):
    rows = []
    device = settings["DEVICE"]
    for label, model, history, train_time in trained_entries:
        with torch.no_grad():
            val_pred = model(torch.tensor(X_val).float().to(device))
            test_pred = model(torch.tensor(X_te).float().to(device))
        val_pred = val_pred.view(-1).cpu().numpy()
        test_pred = test_pred.view(-1).cpu().numpy()
        val_metrics = evaluate_regression(y_val, val_pred)
        test_metrics = evaluate_regression(y_te, test_pred)
        rows.append({
            "model": label,
            "val_mse": val_metrics.get("mse"),
            "val_rmse": val_metrics.get("rmse"),
            "val_r2": val_metrics.get("r2"),
            "test_mse": test_metrics.get("mse"),
            "test_rmse": test_metrics.get("rmse"),
            "test_r2": test_metrics.get("r2"),
            "train_time": train_time,
            "gpu_mem_alloc_start_mb": history.get("gpu_mem_alloc_start_mb", float("nan")),
            "gpu_mem_reserved_start_mb": history.get("gpu_mem_reserved_start_mb", float("nan")),
            "gpu_mem_alloc_end_mb": history.get("gpu_mem_alloc_end_mb", float("nan")),
            "gpu_mem_reserved_end_mb": history.get("gpu_mem_reserved_end_mb", float("nan")),
            "gpu_mem_peak_alloc_mb": history.get("gpu_mem_peak_alloc_mb", float("nan")),
            "gpu_mem_peak_reserved_mb": history.get("gpu_mem_peak_reserved_mb", float("nan")),
            "n_params": count_trainable_params_torch(model),
        })
    return rows

def get_loss_landscape_grid(model, X, y, resolution=20, range_val=1.0):
    """
    Generates 3D coordinates for loss landscape visualization around current weights.
    Uses 'Filter Normalization' style random directions.
    """
    model.eval()
    device = next(model.parameters()).device
    X, y = torch.tensor(X).float().to(device), torch.tensor(y).float().to(device)
    loss_fn = nn.MSELoss()

    # Save current weights
    base_params = [p.clone() for p in model.parameters()]
    
    # Generate two random direction vectors (d1, d2) normalized by filter weights
    d1 = [torch.randn_like(p) for p in base_params]
    d2 = [torch.randn_like(p) for p in base_params]
    
    # Grid setup
    coords = np.linspace(-range_val, range_val, resolution)
    x_grid, y_grid = np.meshgrid(coords, coords)
    loss_grid = np.zeros_like(x_grid)

    with torch.no_grad():
        for i in range(resolution):
            for j in range(resolution):
                alpha, beta = x_grid[i, j], y_grid[i, j]
                
                # Perturb weights: w' = w + alpha*d1 + beta*d2
                for p, bp, g1, g2 in zip(model.parameters(), base_params, d1, d2):
                    p.data = bp + alpha * g1 + beta * g2
                
                # Compute loss
                pred = model(X)
                loss_grid[i, j] = loss_fn(pred.view(-1), y.view(-1)).item()

    # Restore weights
    for p, bp in zip(model.parameters(), base_params):
        p.data = bp
        
    return x_grid, y_grid, loss_grid
