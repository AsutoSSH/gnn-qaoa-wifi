# Project structure

This document maps the main source files, notebooks, and generated artifacts in the repository.

```text
.
├── README.md
├── project_structure.md
├── .gitignore
├── .python-version
├── pyproject.toml
├── uv.lock
├── main.py
├── dataset_builder.py
├── train_gnn.py
├── solve_qaoa.py
├── solve_warm_qaoa.py
├── analysis.ipynb
├── evaluate_gnn.ipynb
├── evaluate_qaoa.ipynb
├── evaluate_warm_start.ipynb
├── master_benchmark.ipynb
├── environments/
│   ├── __init__.py
│   └── wireless_network.py
├── solvers/
│   ├── __init__.py
│   ├── exact_solver.py
│   ├── gnn.py
│   ├── qaoa.py
│   └── warm_start_QAOA.py
├── datasets/
│   ├── master_benchmark_dataset.csv
│   └── master_benchmark_dataset_max15.csv
├── checkpoints/
│   ├── best_gnn.pt
│   ├── metrics.csv
│   └── training_curve.png
├── results/
│   ├── gnn_benchmark_max15_nr1.csv
│   ├── master_benchmark_test.csv
│   ├── qaoa_benchmark_max15_nr1_sht100.csv
│   └── warm_start_benchmark_p1_rest1_max15.csv
└── plots/
    ├── aggregate_performance.png
    ├── best_ar_vs_nodes.png
    ├── expected_ar_vs_nodes.png
    └── network_assignments.png
```

## Root files

| File | Role |
| --- | --- |
| `README.md` | Project overview, mathematical formulation, benchmark protocol, results, and interpretation. |
| `project_structure.md` | This guide to repository files and their roles. |
| `.gitignore` | Excludes Python build/cache files and local virtual environments. |
| `.python-version` | Selects Python 3.12 for the project. |
| `pyproject.toml` | Project metadata, Python requirement, runtime dependencies, and development dependencies. |
| `uv.lock` | Locked dependency versions for reproducible environment setup with uv. |
| `main.py` | Small visualization demo: generate a wireless graph, solve it with exact Max-Cut, and render assignments before and after. |
| `dataset_builder.py` | Generates reproducible benchmark datasets, loads them, and reconstructs graph environments from rows. |
| `train_gnn.py` | Trains the weighted graph neural network and writes its checkpoint, training metrics, and training-curve plot. |
| `solve_qaoa.py` | Runs standard QAOA on a generated wireless graph and compares its assignment and metrics with the initial assignment. |
| `solve_warm_qaoa.py` | Runs GNN inference, P0 sampling, standard QAOA, and warm-start QAOA on a selected dataset graph. |

## Packages

### `environments/`

| File | Role |
| --- | --- |
| `__init__.py` | Marks the environment module as a Python package. |
| `wireless_network.py` | Defines transmitters and `WirelessNetworkEnv`, which generates the weighted interference graph, evaluates channel assignments, and renders networks. |

### `solvers/`

| File | Role |
| --- | --- |
| `__init__.py` | Marks the solver module as a Python package. |
| `exact_solver.py` | Exhaustively solves weighted Max-Cut and returns an optimal assignment and cut value. |
| `gnn.py` | Implements graph data conversion, weighted message passing, the Max-Cut loss, and GNN inference. |
| `qaoa.py` | Implements the standard QAOA solver for weighted Max-Cut. |
| `warm_start_QAOA.py` | Extends QAOA with a GNN-probability initial state, probability clipping, and a compatible warm-start mixer. |

## Notebooks

| Notebook | Role |
| --- | --- |
| `analysis.ipynb` | Reads benchmark results and creates overall performance and mean best/expected approximation-ratio plots by graph size. |
| `evaluate_gnn.ipynb` | Evaluates the GNN on a single graph and runs batch GNN benchmarks. |
| `evaluate_qaoa.ipynb` | Examines uniform random-sampling baselines and evaluates standard QAOA across graphs. |
| `evaluate_warm_start.ipynb` | Runs and resumes warm-start QAOA benchmarks, including GNN-based sampling comparisons. |
| `master_benchmark.ipynb` | Defines and runs the unified benchmark across GNN, P0, standard QAOA, and WS-QAOA. |

## Data and generated artifacts

### `datasets/`

Both CSV files contain 1,000 reproducibly generated graph configurations and exact Max-Cut reference data. The supported interference radii are 25–60 in steps of 5. `master_benchmark_dataset.csv` covers 6–20 nodes; `master_benchmark_dataset_max15.csv` covers 6–15 nodes.

### `checkpoints/`

| File | Role |
| --- | --- |
| `best_gnn.pt` | Trained GNN checkpoint, including model configuration and learned weights. |
| `metrics.csv` | Per-epoch training and validation loss and learning-rate history. |
| `training_curve.png` | Training and validation curves generated during training. |

### `results/`

Each CSV contains per-instance solver benchmark results:

- `gnn_benchmark_max15_nr1.csv` — GNN benchmark.
- `qaoa_benchmark_max15_nr1_sht100.csv` — standard QAOA benchmark with 100 shots.
- `warm_start_benchmark_p1_rest1_max15.csv` — warm-start benchmark at depth 1 with one optimizer restart.
- `master_benchmark_test.csv` — unified 1,000-instance comparison with graph metadata, solver metrics, assignments, and configuration.

### `plots/`

- `network_assignments.png` — example wireless graph with its channel assignment.
- `aggregate_performance.png` — overall best-sampled and expected approximation ratios.
- `best_ar_vs_nodes.png` — mean best approximation ratio by node count.
- `expected_ar_vs_nodes.png` — mean expected approximation ratio by node count.

## Typical workflow

1. Use `dataset_builder.py` to create or reconstruct benchmark graph instances.
2. Train the GNN with `train_gnn.py`; its checkpoint is stored in `checkpoints/`.
3. Run an individual solver script or the unified benchmark in `master_benchmark.ipynb`.
4. Inspect per-instance CSV outputs in `results/` and regenerate summary figures from `analysis.ipynb`.
