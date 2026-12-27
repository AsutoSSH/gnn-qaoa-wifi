from environments.wireless_network import WirelessNetworkEnv
import matplotlib.pyplot as plt
from solvers.exact_solver import ExactMaxCutSolver


def main():
    wireless = WirelessNetworkEnv(
        n_transmitters=20,
        area_size=100,
        interference_radius=30,
        seed=42,
    )

    fig, (ax_before, ax_after) = plt.subplots(1, 2, figsize=(16, 9))

    # Before solving
    wireless.render(ax=ax_before)
    ax_before.set_title(f"Before | {ax_before.get_title()}")

    # Solve exact Max-Cut
    solver = ExactMaxCutSolver(wireless.graph)
    result = solver.solve()
    best_assignment = result["assignment"]

    # Apply solved assignment and render after
    wireless.set_assignment(best_assignment)
    wireless.render(assignment=best_assignment, ax=ax_after)
    ax_after.set_title(f"After (Exact) | {ax_after.get_title()}")

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.subplots_adjust(top=0.88)
    plt.show()


if __name__ == "__main__":
    main()
