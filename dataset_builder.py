import csv, json, time
from pathlib import Path
import numpy as np
from tqdm.auto import tqdm
from environments.wireless_network import WirelessNetworkEnv
from solvers.exact_solver import ExactMaxCutSolver
import pandas as pd

FIELDS = [
    "run_id", "base_seed", "graph_seed", "num_nodes", "interference_radius",
    "area_size", "path_loss_exponent", "power_min", "power_max", "epsilon",
    "num_edges", "graph_density", "mean_degree", "total_edge_weight",
    "optimal_cut", "optimal_assignment", "optimal_interference",
    "optimal_cut_fraction", "exact_runtime", "exact_status",
]

def _build_reproducible_dataset(num_datapoints, sizes, radii, base_seed):
    return [
        (
            run_id,
            int((rng := np.random.default_rng(np.random.SeedSequence([base_seed, run_id]))).choice(sizes)),
            float(rng.choice(radii)),
            int(rng.integers(0, 2**31 - 1)),
        )
        for run_id in range(num_datapoints)
    ]

def generate_dataset_file(
    num_datapoints=500, sizes=None, radii=None, base_seed=42,
    area_size=100.0, path_loss_exponent=2.0, power_range=(1.0, 2.0),
    epsilon=1.0, run_exact=True, output_file="datasets/master_benchmark_dataset.csv",
):
    sizes = sizes or list(range(6, 21))
    radii = radii or [25, 30, 35, 40, 45, 50, 55, 60]
    dataset = _build_reproducible_dataset(num_datapoints, sizes, radii, base_seed)
    out = Path(output_file)
    out.parent.mkdir(parents=True, exist_ok=True)

    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        pbar = tqdm(dataset, desc="Generating dataset")

        for run_id, n, radius, seed in pbar:
            g = WirelessNetworkEnv(n, area_size, radius, path_loss_exponent, power_range, epsilon, seed).graph
            m = g.number_of_edges()
            w_tot = sum(float(a.get("weight", 1.0)) for _, _, a in g.edges(data=True))
            row = {
                "run_id": run_id, "base_seed": base_seed, "graph_seed": seed, "num_nodes": n,
                "interference_radius": radius, "area_size": area_size, "path_loss_exponent": path_loss_exponent,
                "power_min": power_range[0], "power_max": power_range[1], "epsilon": epsilon,
                "num_edges": m, "graph_density": (2 * m / (n * (n - 1))) if n > 1 else 0.0,
                "mean_degree": (2 * m / n) if n else 0.0, "total_edge_weight": w_tot,
                "optimal_cut": None, "optimal_assignment": None, "optimal_interference": None,
                "optimal_cut_fraction": None, "exact_runtime": None, "exact_status": "not_run",
            }
            if run_exact:
                t0 = time.perf_counter()
                try:
                    res = ExactMaxCutSolver(g).solve()
                    opt = float(res["cut_value"])
                    row.update({
                        "optimal_cut": opt,
                        "optimal_assignment": json.dumps(np.asarray(res["assignment"], dtype=int).tolist()),
                        "optimal_interference": w_tot - opt,
                        "optimal_cut_fraction": (opt / w_tot) if w_tot > 0 else None,
                        "exact_runtime": time.perf_counter() - t0,
                        "exact_status": "success",
                    })
                except Exception as exc:
                    row.update({"exact_runtime": time.perf_counter() - t0, "exact_status": f"failed: {type(exc).__name__}: {exc}"})
                    tqdm.write(f"Run {run_id} failed: {exc}")
            writer.writerow(row)
            f.flush()
            pbar.set_postfix(nodes=n, edges=m, radius=radius, status=row["exact_status"])

    print(f"\nDataset saved to: {out}\nTotal graphs: {num_datapoints}\nBase seed: {base_seed}")
    return out


def load_dataset(file_path, max_nodes=None, num_datapoints=None, require_exact=True):
    df = pd.read_csv(file_path)
    if require_exact:
        df = df[(df["exact_status"] == "success") & (df["optimal_cut"] > 0)]
    if max_nodes is not None:
        df = df[df["num_nodes"] <= max_nodes]
    if num_datapoints is not None:
        df = df.head(num_datapoints)
    return df.reset_index(drop=True)


def reconstruct_environment(row):
    return WirelessNetworkEnv(
        int(row["num_nodes"]), float(row["area_size"]), float(row["interference_radius"]),
        float(row["path_loss_exponent"]), (float(row["power_min"]), float(row["power_max"])),
        float(row["epsilon"]), int(row["graph_seed"]),
    )


def get_optimal_assignment(row):
    return np.asarray(json.loads(row["optimal_assignment"]), dtype=int)

if __name__ == "__main__":
    generate_dataset_file(num_datapoints=1000, sizes=list(range(6, 16)), output_file="datasets/master_benchmark_dataset_max15.csv")