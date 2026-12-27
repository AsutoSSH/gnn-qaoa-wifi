import numpy as np
import networkx as nx
from tqdm import tqdm

from scipy.optimize import minimize

from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector,SparsePauliOp


class QAOASolver:
    def __init__(self, graph: nx.Graph, p=1, maxiter=200, n_restarts=5, 
                 shots=4096, normalize_weights=True, seed=None):
        
        if graph.number_of_nodes() == 0:
            raise ValueError("Graph cannot be empty.")

        if p < 1 or n_restarts < 1 or shots < 1:
            raise ValueError("Invalid QAOA configuration.")

        self.graph = graph.copy()
        self.rhobeg = 0.5

        self.p = p
        self.maxiter = maxiter
        self.n_restarts = n_restarts
        self.shots = shots

        self.rng = np.random.default_rng(seed)

        self.nodes = list(self.graph.nodes())
        self.n_qubits = len(self.nodes)

        self.node_to_qubit = {node:i for i, node in enumerate(self.nodes)}

        self.edges = [(self.node_to_qubit[i], self.node_to_qubit[j], float(data.get("weight", 1.0))) for i,j,data in self.graph.edges(data=True)]

        self.total_weight = sum(w for _,_, w in self.edges)

        # Rescale small physical interference weights to improve numerical optimisation.
        max_weight = max((w for _, _, w in self.edges), default=1.0)
        self.scale = (max_weight if normalize_weights and max_weight > 0 else 1.0)

        self.scaled_edges = [(i, j, w / self.scale) for i, j, w in self.edges]

        self.cost_hamiltonian = (self.build_cost_hamiltonian())

        self.best_params = None
        self.best_energy = np.inf

        self.history = []
        self.restart_results = []


    def build_cost_hamiltonian(self):
        """Construct the negative Max-Cut Hamiltonian."""

        terms = []

        for i, j, weight in self.scaled_edges:
            terms.append(("ZZ", [i,j], weight / 2))

        identity_coefficient = -sum(w/2 for _, _, w in self.scaled_edges)

        identity = SparsePauliOp.from_list([("I" * self.n_qubits, identity_coefficient)])

        if not terms:
            return identity

        zz_operator = SparsePauliOp.from_sparse_list(terms, num_qubits=self.n_qubits)

        return (identity + zz_operator).simplify()


    def initial_state(self, circuit):
        """Prepare uniform superposition."""

        circuit.h(range(self.n_qubits))


    def cost_layer(self, circuit, gamma):
        """Apply exp(-i gamma H_C).

        The constant identity term contributes
        only a global phase and can be omitted.
        """

        for i, j, weight in self.scaled_edges:
            circuit.rzz(gamma*weight, i, j)


    def mixer_layer(self, circuit, beta):
        """Apply exp(-i beta H_M)."""

        for i in range(self.n_qubits):
            circuit.rx(2 * beta, i)

    
    def build_circuit(self, params, measure=False):

        params = np.asarray(params, dtype=float)

        if params.shape != (2 * self.p,):
            raise ValueError("Expected 2*p parameters.")

        gammas = params[:self.p]
        betas = params[self.p:]

        circuit = QuantumCircuit(self.n_qubits)

        self.initial_state(circuit)

        for gamma, beta in zip(gammas, betas):

            self.cost_layer(circuit, gamma)
            self.mixer_layer(circuit, beta)

        if measure:
            circuit.measure_all()

        return circuit


    def expectation(self, params):
        """Exact expectation of the scaled Hamiltonian."""

        circuit = self.build_circuit(params)
        state = Statevector.from_instruction(circuit)
        energy = state.expectation_value(self.cost_hamiltonian)

        return float(np.real(energy))


    def optimization_objective(self, params):

        energy = self.expectation(params)

        # Record energy in original physical units.
        self.history.append(energy * self.scale)

        return energy


    def cut_value(self, assignment):
        """Evaluate a binary assignment."""

        assignment = np.asarray(assignment)

        return sum(w for i,j,w in self.edges if assignment[i] != assignment[j])


    def sample(self, params, shots=None):
        """Sample from the ideal QAOA state."""

        if shots is None:
            shots = self.shots

        circuit = self.build_circuit(params)
        state = Statevector.from_instruction(circuit)
        state.seed(int(self.rng.integers(0, 2**32 - 1)))

        return dict(state.sample_counts(shots))


    def decode_bitstring(self, bitstring):
        """Convert Qiskit ordering into node ordering."""
        return np.array([int(bit) for bit in bitstring[::-1]], dtype=int)

    def _initial_params(self):
        gammas = self.rng.uniform(0, 2*np.pi, size=self.p)
        betas  = self.rng.uniform(0, np.pi,   size=self.p)
        return np.concatenate([gammas, betas])

    def solve(self):

        self.history = []
        self.restart_results = []

        self.best_params = None
        self.best_energy = np.inf

        # Multiple random parameter initialisations.
        for restart in range(self.n_restarts):
            restart_best = np.inf

            initial_params = self._initial_params()

            with tqdm(
                total=self.maxiter,
                desc=f"Restart {restart + 1}/{self.n_restarts}",
                unit="eval",
                leave=True,
                dynamic_ncols=True
            ) as pbar:

                def objective(params):
                    nonlocal restart_best
                    energy = self.optimization_objective(params)
                    restart_best = min(restart_best, energy)

                    pbar.set_postfix(energy=f"{energy * self.scale:.6f}",best=f"{restart_best * self.scale:.6f}")
                    pbar.update(1)

                    return energy

                result = minimize(objective, initial_params, method="COBYLA", options={
                    "maxiter": self.maxiter,
                    "rhobeg": self.rhobeg,
                    "tol": 1e-4
                })

                pbar.set_postfix(
                    best=f"{result.fun * self.scale:.6f}",
                    status="Converged" if result.success else "Stopped"
                )
    
            self.restart_results.append(result)
            if result.fun < self.best_energy:
                self.best_energy = float(result.fun)
                self.best_params = result.x.copy()

        counts = self.sample(self.best_params)
        best_assignment = None
        best_cut = -np.inf

        sampled_cut_sum = 0.0

        for bitstring, count in counts.items():

            assignment = self.decode_bitstring(bitstring)
            cut = self.cut_value(assignment)
            sampled_cut_sum += count * cut

            if cut > best_cut:
                best_cut = cut
                best_assignment = assignment.copy()

        return {
            "assignment": best_assignment,
            "node_assignment": dict(zip(self.nodes, best_assignment.tolist())),

            "cut_value": best_cut,
            "interference": (self.total_weight - best_cut),
            "expected_cut": (-self.best_energy * self.scale),
            "sampled_mean_cut": (sampled_cut_sum / self.shots),
            "energy": (self.best_energy * self.scale),
            "params": self.best_params.copy(),
            "counts": counts,
            "history": self.history.copy(),
            "n_evaluations": len(self.history),
            "n_qubits": self.n_qubits,
            "depth": self.p,
            "converged": result.success
        }

            

            

