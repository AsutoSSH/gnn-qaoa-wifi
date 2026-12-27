import matplotlib.pyplot as plt

from environments.wireless_network import WirelessNetworkEnv


from solvers.qaoa import QAOASolver
from solvers.exact_solver import ExactMaxCutSolver

def main():

    env = WirelessNetworkEnv(
        n_transmitters=16,
        area_size=100,
        interference_radius=45,
        path_loss_exponent=2,
        power_range=(1.0, 2.0),
        seed=42
    )

    initial_assignment = env.get_assignment().copy()

    initial_metrics = env.get_metrics(initial_assignment)

    solver = QAOASolver(graph=env.graph, p = 1, maxiter=200, n_restarts=3, shots=1024, seed=42)

    result = solver.solve()

    # Convert solver node ordering to environment ordering.
    proposal = [result["node_assignment"][i] for i in range(env.n_nodes)]

    # Accept only an improvement.
    if env.objective(proposal) > env.objective():
        env.set_assignment(proposal)

    final_metrics = env.get_metrics()

    print("\nInitial metrics:")

    for key, value in initial_metrics.items():
        print(f"{key}: {value}")

    print("\nFinal metrics:")

    for key, value in final_metrics.items():
        print(f"{key}: {value}")

    print("\nQAOA expected cut:", result["expected_cut"])
    print("QAOA best sampled cut:", result["cut_value"])
    print("QAOA parameters:", result["params"])
    print("Circuit evaluations:", result["n_evaluations"])

    initial_interference = initial_metrics["interference"]
    final_interference = final_metrics["interference"]

    if initial_interference > 0:
        reduction = 100 * (initial_interference - final_interference) / initial_interference
        print(f"Interference reduction: {reduction:.2f}%")

    # Exact SOlving
    exact_solver = ExactMaxCutSolver(graph=env.graph)
    exact_result = exact_solver.solve()

    exact_cut = exact_result["cut_value"]
    exact_interference = exact_result.get(
        "interference",
        (initial_metrics["cut_value"] + initial_metrics["interference"]) - exact_cut,
    )

    print("\nExact Max-Cut solution:")
    print(f"cut_value: {exact_cut}")
    print(f"interference: {exact_interference}")
    if "assignment" in exact_result:
        print(f"assignment: {exact_result['assignment']}")

    if exact_cut > 0:
        approx_ratio = result["cut_value"] / exact_cut
        optimality_gap = 100.0 * (exact_cut - result["cut_value"]) / exact_cut
        print(f"QAOA approximation ratio (best sampled): {approx_ratio:.4f}")
        print(f"QAOA optimality gap: {optimality_gap:.2f}%")


if __name__ == "__main__":
    main()

    
