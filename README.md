# random_hnn

This repository contains experiments for synthetic graph-structured regression with hypergraph neural networks (HNNs). The code generates structured datasets, builds sparse HNNs from clique structure, and compares them against dense MLP and other baselines under oracle, randomized, and ablation settings.

## Layout

- `HNN_new/`: synthetic data generation, clique finding, and sparse HNN construction.
- `utils/`: data splitting, training, and evaluation helpers.

## Scripts

- `run_oracle_rewire_sweep.py`: runs the main benchmark comparing oracle, randomized, rewired, MLP, FT-Transformer, and TabPFN baselines across seeds while tracking both predictive and structural metrics.
- `run_optimizer_ablation_oracle_rewire.py`: reruns the oracle rewiring benchmark under different optimizers to measure how optimization choice changes the results.
- `run_oracle_l1_lambda_grid.py`: sweeps the L1 regularization strength for oracle and L1-penalized MLP baselines using the oracle rewiring pipeline.
- `run_oracle_swap_experiment.py`: trains oracle HNNs built from one graph seed on datasets generated from another seed to test cross-structure transfer.
- `run_sample_size_ablation.py`: studies how performance changes with sample size for oracle, random, MLP, FT-Transformer, and TabPFN-style baselines on the dynamic synthetic pipeline.
- `run_sample_sweep.py`: sweeps sample count in a smaller synthetic setting to examine where sparse HNNs keep generalizing while matched dense baselines overfit.
- `run_subset_ratio_ablation_dynamic_new_data.py`: varies the fraction of retained ground-truth simplices to test how partial structural information affects HNN and baseline performance.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Example

```bash
python run_sample_sweep.py --device cpu
```

## Note

`run_oracle_rewire_sweep.py` and `run_sample_size_ablation.py` include FT-Transformer baselines that originally used a vendored `rtdl/` package. That folder is intentionally not part of this public export, so those FT-Transformer paths require restoring the local dependency; the HNN and MLP experiment paths remain in the repo.
