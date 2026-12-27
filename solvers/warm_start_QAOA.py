import networkx as nx
import numpy as np
from qiskit import QuantumCircuit

from .qaoa import QAOASolver

class WarmStartQAOASolver(QAOASolver):
    """
    GNN warm-start Quantum Approximate Optimization Algorithm
    for weighted Max-Cut.

    The initial quantum state is prepared using probabilities
    obtained from a pretrained GNN.

    A compatible mixer Hamiltonian is used instead of the
    standard Pauli-X mixer.
    """
    def __init__(
        self,
        graph: nx.Graph,
        initial_probs: np.ndarray,
        epsilon: float = 0.05,          # Not Graph's epsilon
        p: int = 1,
        maxiter: int = 200,
        n_restarts: int = 1,
        shots: int = 100,
        normalize_weights: bool = True,
        seed: int | None = None,
    ):

        if not 0.0 <= epsilon <= 0.5:
            raise ValueError("Warm-start epsilon must be between 0 and 0.5.")
        
        probs = np.asarray(initial_probs, dtype=np.float64)
        if probs.shape != (graph.number_of_nodes(),):
            raise ValueError("initial_probs must contain one probability per graph node.")
        if not (np.all(np.isfinite(probs)) and np.all((probs >= 0.0) & (probs <= 1.0))):
            raise ValueError("initial_probs must be finite values in [0, 1].")

        self.epsilon = epsilon
        self.raw_probs = probs.copy()
        self.initial_probs = np.clip(probs, epsilon, 1.0 - epsilon)
        self.theta = 2.0 * np.arcsin(np.sqrt(self.initial_probs))

        super().__init__(
            graph=graph,
            p=p,
            maxiter=maxiter,
            n_restarts=n_restarts,
            shots=shots,
            normalize_weights=normalize_weights,
            seed=seed,
        )
        self.rhobeg = 0.05

    def _node_map(self) -> dict:
        return {node: i for i, node in enumerate(self.graph.nodes())}

    def initial_state(self, circuit):
        """Prepare the GNN-informed initial product state."""

        for i, theta_i in enumerate(self.theta):
            circuit.ry(float(theta_i), i)

    def _initial_params(self):
        gammas = self.rng.uniform(0, 2*np.pi, size=self.p)
        betas  = self.rng.uniform(0, 0.1,    size=self.p)   # near 0
        return np.concatenate([gammas, betas])

    def mixer_layer(self, circuit, beta):
        """Apply the warm-start compatible mixer."""

        for i, theta_i in enumerate(self.theta):

            theta_i = float(theta_i)

            circuit.ry(-theta_i, i)
            circuit.rz(-2.0 * beta, i)
            circuit.ry(theta_i, i)

    def get_initial_assignment(self) -> np.ndarray:
        return (self.initial_probs >= 0.5).astype(int)

    def get_initial_expected_cut(self) -> float:
        idx = self._node_map()
        total = 0.0
        for u, v, data in self.graph.edges(data=True):
            pu, pv = self.initial_probs[idx[u]], self.initial_probs[idx[v]]
            total += float(data.get("weight", 1.0)) * (pu + pv - 2.0 * pu * pv)
        return float(total)

    def get_initial_cut(self) -> float:
        assignment = self.get_initial_assignment()
        idx = self._node_map()
        return float(
            sum(
                float(data.get("weight", 1.0))
                for u, v, data in self.graph.edges(data=True)
                if assignment[idx[u]] != assignment[idx[v]]
            )
        )

    def get_initial_circuit(self) -> QuantumCircuit:
        circuit = QuantumCircuit(self.graph.number_of_nodes())
        self.initial_state(circuit)
        return circuit

    def solve(self) -> dict:
        result = super().solve()
        result.update(
            {
                "initial_probs": self.initial_probs.copy(),
                "raw_probs": self.raw_probs.copy(),
                "initial_assignment": self.get_initial_assignment(),
                "initial_cut": self.get_initial_cut(),
                "initial_expected_cut": self.get_initial_expected_cut(),
                "epsilon": self.epsilon,
            }
        )
        return result