import time
import numpy as np
import torch
from qiskit.quantum_info import Statevector

from dataset_builder import load_dataset, reconstruct_environment
from solvers.gnn import MaxCutGNN, GNNSolver
from solvers.qaoa import QAOASolver
from solvers.warm_start_QAOA import WarmStartQAOASolver

DATASET_PATH = "datasets/master_benchmark_dataset_max15.csv"
CHECKPOINT_PATH = "checkpoints/best_gnn.pt"
RUN_ID, P, SHOTS, MAX_ITER, N_RESTARTS, GNN_RESTARTS = 6, 1, 100, 200, 1, 1
WS_EPSILON, SEED_OFFSET = 0.001, 42


def expected_cut(graph, probs):
    idx = {n: i for i, n in enumerate(graph.nodes())}
    return sum(
        float(d.get("weight", 1.0)) * (probs[idx[u]] + probs[idx[v]] - 2 * probs[idx[u]] * probs[idx[v]])
        for u, v, d in graph.edges(data=True)
    )


def timed(fn):
    t0 = time.perf_counter()
    res = fn()
    return res, time.perf_counter() - t0


def main():
    row = load_dataset(DATASET_PATH, require_exact=True).loc[lambda d: d["run_id"] == RUN_ID].iloc[0]
    graph = reconstruct_environment(row).graph
    seed, opt_cut = int(row["graph_seed"]) + SEED_OFFSET, float(row["optimal_cut"])

    print(f"\nGraph: run={RUN_ID}, N={graph.number_of_nodes()}, E={graph.number_of_edges()}, "
          f"r={row['interference_radius']}, seed={row['graph_seed']}, opt={opt_cut:.6f}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=True)
    model = MaxCutGNN(**ckpt["model_config"])
    model.load_state_dict(ckpt["model_state_dict"])
    gnn_solver = GNNSolver(model, device=device)

    gnn_res, gnn_t = timed(lambda: gnn_solver.solve(graph, n_restarts=GNN_RESTARTS, seed=seed))
    gnn_probs = np.asarray(gnn_res["probabilities"], dtype=float)
    gnn_cut = float(gnn_res["cut_value"])

    qaoa_res, qaoa_t = timed(lambda: QAOASolver(graph, P, MAX_ITER, N_RESTARTS, SHOTS, seed=seed).solve())
    warm_solver = WarmStartQAOASolver(graph, gnn_probs, epsilon=WS_EPSILON, p=P, maxiter=MAX_ITER,
                                     n_restarts=N_RESTARTS, shots=SHOTS, seed=seed)
    warm_res, warm_t = timed(warm_solver.solve)

    gnn_exp = expected_cut(graph, gnn_probs)
    ws_init_exp = expected_cut(graph, warm_solver.initial_probs)

    print(f"\n{'Solver':<18}{'Best':>11}{'Expected':>11}{'BestAR':>9}{'ExpAR':>9}{'Time(s)':>11}\n" + "-" * 69)
    for name, best, exp, dt in [
        ("GNN", gnn_cut, gnn_exp, gnn_t),
        ("Standard QAOA", qaoa_res["cut_value"], qaoa_res["expected_cut"], qaoa_t),
        ("Warm-start QAOA", warm_res["cut_value"], warm_res["expected_cut"], warm_t + gnn_t),
        ("Exact", opt_cut, opt_cut, float(row["exact_runtime"])),
    ]:
        print(f"{name:<18}{best:>11.6f}{exp:>11.6f}{best/opt_cut:>9.4f}{exp/opt_cut:>9.4f}{dt:>11.6f}")

    gap = opt_cut - gnn_cut
    gap_str = f"{(warm_res['cut_value'] - gnn_cut) / gap:.2%}" if gap > 1e-9 * opt_cut else "GNN already optimal"
    print(f"\nWS eps={WS_EPSILON} | init_exp={ws_init_exp:.6f} -> exp={warm_res['expected_cut']:.6f} | "
          f"d_best={warm_res['cut_value']-gnn_cut:+.6f} | gap_closed={gap_str}")
    print(f"Converged: QAOA={qaoa_res.get('converged')}, WS={warm_res.get('converged')}")
    print("Assignments:", gnn_res["assignment"], qaoa_res["assignment"], warm_res["assignment"], row["optimal_assignment"])

    ops = warm_solver.build_circuit(np.zeros(2 * P)).count_ops()
    n = graph.number_of_nodes()
    assert not ops.get("h") and not ops.get("rx")
    assert ops.get("ry") == (1 + 2 * P) * n and ops.get("rz") == P * n
    state = Statevector.from_instruction(warm_solver.build_circuit(np.zeros(2 * P)))
    for i, p in enumerate(warm_solver.initial_probs):
        assert np.isclose(state.probabilities(qargs=[i])[1], p), f"Bad prob on qubit {i}"
    print("Warm-start circuit verification passed.")


if __name__ == "__main__":
    main()