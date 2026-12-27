from dataclasses import dataclass
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt

@dataclass
class Transmitter:
    id: int
    position: np.ndarray
    power: float = 1.0
    channel: int = 0


class WirelessNetworkEnv:
    N_CHANNELS = 2
    def __init__(self, n_transmitters=10, area_size=100.0, interference_radius=40.0, path_loss_exponent=2.0, power_range=(1.0, 2.0), epsilon=1.0, seed=None, min_dist=None):

        self.n_transmitters = n_transmitters
        self.area_size = area_size
        self.interference_radius = interference_radius
        self.alpha = path_loss_exponent
        self.power_range = power_range
        self.epsilon = epsilon
        self.min_dist = min_dist

        self.rng = np.random.default_rng(seed)

        self.transmitters = []
        self.graph = nx.Graph()

        self.reset()

    @property
    def n_nodes(self):
        return len(self.transmitters)

    @property
    def total_weight(self):
        return sum(data["weight"] for _, _, data in self.graph.edges(data=True))

    def reset(self, seed=None):
        """Generate a new wireless network."""
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        self.transmitters = []

        if self.min_dist is None:
            self.min_dist = self.area_size / 10

        max_attempts = 1000
        for i in range(self.n_transmitters):
            for _ in range(max_attempts):
                pos = self.rng.uniform(0, self.area_size, size=2)
                if all(np.linalg.norm(pos - tx.position) >= self.min_dist for tx in self.transmitters):
                    break
            else:
                raise RuntimeError("Could not place transmitter without violating min_dist.")

            transmitter = Transmitter(
                id=i,
                position=pos,
                power=self.rng.uniform(*self.power_range),
                channel=int(self.rng.integers(0, self.N_CHANNELS)),
            )
            self.transmitters.append(transmitter)

        self.build_graph()

        return self.graph

    def interference_weight(self, tx_i, tx_j):
        """Calculate symmetric pairwise interference."""
        distance = np.linalg.norm(tx_i.position - tx_j.position)
        if distance > self.interference_radius:
            return 0.0

        effective_power = np.sqrt(tx_i.power * tx_j.power)
        weight = effective_power / (distance+self.epsilon)**self.alpha

        return float(weight)

    def build_graph(self):
        """Construct the weighted interference graph."""
        self.graph.clear()

        for tx in self.transmitters:
            self.graph.add_node(tx.id, position=tx.position.copy(),
                                power=tx.power, channel=tx.channel)

        for i in range(self.n_nodes):
            for j in range(i + 1, self.n_nodes):
                tx_i = self.transmitters[i]
                tx_j = self.transmitters[j]

                weight = self.interference_weight(tx_i, tx_j)
                if weight > 0:
                    distance = np.linalg.norm(tx_i.position - tx_j.position)
                    self.graph.add_edge(tx_i.id, tx_j.id, weight=weight, distance=distance)

        return self.graph


    def get_assignment(self):
        """Return current binary channel assignment."""

        return np.array([tx.channel for tx in self.transmitters],dtype=int)

    def validate_assignment(self, assignment):

        assignment = np.asarray(assignment)

        if assignment.shape != (self.n_nodes,):
            raise ValueError("Invalid assignment shape.")
        
        if not np.all(np.isin(assignment, [0, 1])):
            raise ValueError("Channels must be 0 or 1.")
        return assignment.astype(int)


    def set_assignment(self, assignment):
        """Update transmitter channels."""

        assignment = self.validate_assignment(assignment)

        for tx, channel in zip(self.transmitters, assignment):
            tx.channel = int(channel)
            self.graph.nodes[tx.id]["channel"] = int(channel)

    def objective(self, assignment=None):
        """Calculate weighted Max-Cut objective."""

        if assignment is None:
            assignment = self.get_assignment()

        assignment = self.validate_assignment(assignment)
        cut = 0.0

        for i, j, data in self.graph.edges(data=True):
            if assignment[i] != assignment[j]:
                cut += data["weight"]

        return cut

    def interference(self, assignment=None):
        """Calculate total residual interference."""
        return self.total_weight - self.objective(assignment)

    ############################
    # Optimizer assiting method

    def flip_gain(self, node, assignment=None):
        """Change in cut value after flipping a node."""

        if assignment is None:
            assignment = self.get_assignment()
        assignment = self.validate_assignment(assignment)

        gain = 0.0

        for neighbour, data in self.graph[node].items():
            weight = data["weight"]

            if assignment[node] == assignment[neighbour]:
                gain += weight
            else:
                gain -= weight

        return gain

    def node_interference(self, assignmen=None):
        """Residual interference experienced by each node."""
        if assignment is None:
            assignment = self.get_assignment()
        assignment = self.validate_assignment(assignment)

        interference = np.zeros(self.n_nodes)

        for i, j, data in self.graph.edges(data=True):

            if assignment[i] == assignment[j]:
                interference[i] += data["weight"]
                interference[j] += data["weight"]

        return interference

    def adjacency_matrix(self):
        """Return weighted adjacency matrix."""

        return nx.to_numpy_array(
            self.graph,
            nodelist=range(self.n_nodes),
            weight="weight"
        )

    def get_metrics(self, assignment=None):

        cut = self.objective(assignment)
        interference = self.total_weight - cut

        return {
            "n_nodes": self.n_nodes,
            "n_edges": self.graph.number_of_edges(),
            "total_weight": self.total_weight,
            "cut_value": cut,
            "interference": interference,
            "cut_fraction": (
                cut / self.total_weight
                if self.total_weight > 0
                else 0.0
            )
        }

    def render(self, assignment=None, ax=None, show_edge_lengths=True, show_interference=True, decimals=1, weight_decimals=3):
        """Visualise the wireless interference network."""

        if assignment is None:
            assignment = self.get_assignment()

        assignment = self.validate_assignment(assignment)

        if ax is None:
            _, ax = plt.subplots(figsize=(8, 8))

        positions = {tx.id: tx.position for tx in self.transmitters}

        node_colors = ["royalblue" if channel == 0 else "seagreen" for channel in assignment]

        conflict_edges = []
        separated_edges = []

        for i, j in self.graph.edges():
            if assignment[i] == assignment[j]:
                conflict_edges.append((i, j))
            else:
                separated_edges.append((i, j))

        nx.draw_networkx_nodes(self.graph, positions, node_color=node_colors, node_size=400, ax=ax)

        nx.draw_networkx_labels(self.graph, positions, font_color="white", ax=ax)

        nx.draw_networkx_edges(self.graph, positions, edgelist=conflict_edges, edge_color="red", style="dashed",
                               width=2, alpha=0.7, ax=ax)

        nx.draw_networkx_edges(self.graph, positions, edgelist=separated_edges, edge_color="gray", style="dashed", alpha=0.4, ax=ax)

        if (show_edge_lengths or show_interference) and self.graph.number_of_edges() > 0:
            conflict_set = set(conflict_edges)

            conflict_labels = {}
            separated_labels = {}

            for i, j, data in self.graph.edges(data=True):
                parts = []
                if show_edge_lengths:
                    parts.append(f"d={data['distance']:.{decimals}f}")
                if show_interference:
                    parts.append(f"w={data['weight']:.{weight_decimals}f}")
                text = " | ".join(parts)

                if (i, j) in conflict_set or (j, i) in conflict_set:
                    conflict_labels[(i, j)] = text
                else:
                    separated_labels[(i, j)] = text

            if conflict_labels:
                nx.draw_networkx_edge_labels(
                    self.graph,
                    positions,
                    edge_labels=conflict_labels,
                    font_size=7,
                    font_color="crimson",
                    bbox=None,
                    ax=ax,
                )

            if separated_labels:
                nx.draw_networkx_edge_labels(
                    self.graph,
                    positions,
                    edge_labels=separated_labels,
                    font_size=7,
                    font_color="dimgray",
                    bbox=None,
                    ax=ax,
                )

        ax.set_title(
            f"Cut: {self.objective(assignment):.5f} | "
            f"Interference: "
            f"{self.interference(assignment):.5f}"
        )

        ax.set_xlim(-5, self.area_size + 5)
        ax.set_ylim(-5, self.area_size + 5)
        ax.set_aspect("equal")

        return ax







