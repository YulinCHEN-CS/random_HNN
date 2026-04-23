from typing import Any, Dict, Tuple
from sklearn.discriminant_analysis import StandardScaler
from sklearn.model_selection import train_test_split
import os, random, numpy as np, torch
from scipy.stats import rankdata

def set_seed(seed: int):
    os.environ["PYTHONHASHSEED"] = str(int(seed))
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def build_similarity_matrix(
    X: np.ndarray,
    method: str = "pearson",
    absolute: bool = True,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    
    X = np.asarray(X)
    # --- Correlation (similarity) matrix as before
    if method == "pearson":
        C = np.corrcoef(X, rowvar=False)
    elif method == "spearman":
        # rank-transform each column, then Pearson on ranks
        Xr = np.apply_along_axis(rankdata, 0, X)
        C = np.corrcoef(Xr, rowvar=False)
        
    cov = np.cov(X, rowvar=False)

    return C, cov

def build_similarity_matrices(
    X: np.ndarray,
    y: np.ndarray,
    settings: Dict[str, Any]
) -> Tuple[Any, Any]:
    """
    Computes similarity and covariance matrices. 
    Supports 'single', 'median_split', and 'bagging' strategies 
    to create graph ensembles.
    """
    strategy = settings.get("GRAPH_STRATEGY", "single") # Default to standard
    sim_method = settings["SIMILARITY"]
    keep_sign = settings["KEEP_SIGN"]

    if strategy == "median_split":
        # --- Your Idea: Split by Target Median ---
        median_y = np.median(y)
        mask_high = (y > median_y).flatten()
        mask_low = ~mask_high
        
        # Build two views of the data
        C_high, cov_high = build_similarity_matrix(
            X[mask_high],
            method=sim_method,
            absolute=keep_sign
        )
        
        C_low, cov_low = build_similarity_matrix(
            X[mask_low],
            method=sim_method,
            absolute=keep_sign
        )
        
        # Return as tuples (matches your _collect_mfcf_cliques logic)
        print(f"[Structure] Ensembling: Median Split (High N={sum(mask_high)}, Low N={sum(mask_low)})")
        return (C_high, C_low), (cov_high, cov_low)

    elif strategy == "bagging":
        # --- Robust Alternative: Bootstrap Aggregation ---
        n_bags = settings.get("GRAPH_BAGS", 3)
        n_samples = X.shape[0]
        sub_size = int(n_samples * 0.8)
        
        sims, covs = [], []
        print(f"[Structure] Ensembling: Bagging ({n_bags} estimators)")
        
        rng = np.random.default_rng(settings.get("SEED", 42))
        
        for i in range(n_bags):
            # Sampling with replacement (standard bagging)
            idx = rng.choice(n_samples, sub_size, replace=True)
            c, cv = build_similarity_matrix(
                X[idx],
                method=sim_method,
                absolute=keep_sign
            )
            sims.append(c)
            covs.append(cv)
            
        return tuple(sims), tuple(covs)

    else:
        # --- Standard: Single Graph ---
        return build_similarity_matrix(
                X,
                method=sim_method,
                absolute=keep_sign
            )

def _split_data(
    X: np.ndarray,
    y: np.ndarray,
    seed: int,
    val_size: float,
    test_size: float,
    return_idx: bool = False,
):
    idx = np.arange(len(X))
    X_tr, X_te, y_tr, y_te, idx_tr, idx_te = train_test_split(
        X,
        y,
        idx,
        test_size=test_size,
        random_state=seed,
        shuffle=True,
    )
    X_tr, X_val, y_tr, y_val, idx_tr, idx_val = train_test_split(
        X_tr,
        y_tr,
        idx_tr,
        test_size=val_size,
        random_state=seed,
        shuffle=True,
    )
    scaler = StandardScaler().fit(X_tr)
    X_tr_s = scaler.transform(X_tr).astype(np.float32)
    X_val_s = scaler.transform(X_val).astype(np.float32)
    X_te_s = scaler.transform(X_te).astype(np.float32)
    if return_idx:
        return X_tr_s, X_val_s, X_te_s, y_tr, y_val, y_te, idx_tr, idx_val, idx_te
    return X_tr_s, X_val_s, X_te_s, y_tr, y_val, y_te
