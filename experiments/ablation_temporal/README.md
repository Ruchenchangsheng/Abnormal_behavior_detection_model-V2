# Temporal Ablation Experiment

This ablation directory is organized for direct PyCharm execution instead of
command-line argument startup.

## Path setup

All key paths are written directly in:

- `ablation_settings.py`

This includes:

- project root
- feature directory
- label npz path
- ablation output root

If your local project path changes, edit only `ablation_settings.py`.

## Module layout

- `ablation_runtime.py`
  Re-exports reused project modules so the experiment code no longer has
  ambiguous imports like `from dataset import ...`.
- `ablation_config.py`
  Builds the fixed experiment config object.
- `ablation_models.py`
  Contains the 3 temporal variants:
  - MS-TCN
  - MS-TCN + Transformer
  - MS-TCN + Mamba
- `train_ablation.py`
  Core training function `run_train(cfg)`.
- `eval_ablation.py`
  Core evaluation function `run_eval(cfg)`.
- `collect_ablation_results.py`
  Core result aggregation function.
- `plot_ablation_results.py`
  Core plotting function.

## PyCharm run files

Run these files directly in PyCharm:

- `run_train_mstcn.py`
- `run_train_mstcn_transformer.py`
- `run_train_mstcn_mamba.py`
- `run_eval_mstcn.py`
- `run_eval_mstcn_transformer.py`
- `run_eval_mstcn_mamba.py`
- `run_collect_results.py`
- `run_plot_results.py`

## Variable control

Fixed across all three experiments:

- same dataset
- same cross-subject split
- same 5-label setup
- same features
- same loss
- same optimizer
- same scheduler
- same epoch count
- same event post-processing

Only changed variable:

- temporal module choice
