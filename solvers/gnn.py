import numpy as np
import networkx as nx
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass

@dataclass
class GraphData:
    x: torch.Tensor
    edge_index: torch.Tensor
    edge_weight: torch.Tensor
    num_nodes: int
    num_graphs: int = 1
    batch: torch.Tensor | None = None
    

    def to(self, device):
        return GraphData(
            x=self.x.to(device),
            edge_index=self.edge_index.to(device),
            edge_weight=self.edge_weight.to(device),
            num_nodes=self.num_nodes,
            batch=None if self.batch is None else self.batch.to(device),
            num_graphs=self.num_graphs
        )


def scatter_sum(src: torch.Tensor, index: torch.Tensor, dim_size: int) -> torch.Tensor:
    out_shape = (dim_size,) + src.shape[1:]
    out = torch.zeros(out_shape, dtype=src.dtype, device=src.device)
    expand_shape = (index.shape[0],) + (1,) * (src.ndim - 1)
    idx = index.view(expand_shape).expand_as(src)
    return out.scatter_add_(0, idx, src)


def graph_to_data(graph, seed=None):
    """
    Convert a weighted NetworkX graph into
    a PyTorch Geometric Data object.
    """

    rng = np.random.default_rng(seed)

    nodes = list(graph.nodes())
    node_map = {node: i for i, node in enumerate(nodes)}

    n = len(nodes)
    adjacency = nx.to_numpy_array(graph, nodelist=nodes, weight="weight")

    degree = (adjacency > 0).sum(axis=1)
    strength = adjacency.sum(axis=1)

    # Normalised structural features
    degree = degree / max(n - 1, 1)
    strength = strength / max(strength.max(), 1e-8)

    # Random features break graph symmetries
    random_features = rng.normal(size=(n, 8))

    x = np.column_stack([degree, strength, random_features])

    edges = []
    weights = []
    for u, v, attributes in graph.edges(data=True):
        i = node_map[u]
        j = node_map[v]
        w = attributes.get("weight", 1.0)

        edges.extend([[i,j], [j,i]])
        weights.extend([w, w])

    edge_index = torch.tensor(edges, dtype=torch.long).reshape(-1, 2).T.contiguous()
    edge_weight = torch.tensor(weights, dtype=torch.float32)

    if edge_weight.numel() > 0:
        edge_weight = (edge_weight / edge_weight.max().clamp_min(1e-8))

    return GraphData(
        x=torch.tensor(x, dtype=torch.float32),
        edge_index=edge_index,
        edge_weight=edge_weight,
        num_nodes=n
    )


class WeightedGraphConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.self_linear = nn.Linear(in_channels, out_channels)
        self.neighbor_linear = nn.Linear(in_channels, out_channels)

    def forward(self, x, edge_index, edge_weight):
        src, dst = edge_index
        num_nodes = x.size(0)

        msg = x[src] * edge_weight.unsqueeze(-1)
        neighbors = scatter_sum(msg, dst, dim_size=num_nodes)

        strength = scatter_sum(edge_weight, dst, dim_size=num_nodes)
        neighbors = neighbors / strength.unsqueeze(-1).clamp_min(1e-8)

        return self.self_linear(x) + self.neighbor_linear(neighbors)


class MaxCutGNN(nn.Module):
    def __init__(
        self,
        in_channels=10,
        hidden_channels=64,
        num_layers=4,
        dropout=0.0,
    ):
        super().__init__()
        self.dropout = dropout
        self.input_layer = nn.Linear(in_channels, hidden_channels)
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()

        for _ in range(num_layers):
            self.convs.append(WeightedGraphConv(hidden_channels, hidden_channels))
            self.norms.append(nn.LayerNorm(hidden_channels))

        self.output_layer = nn.Linear(hidden_channels, 1)

    def forward(self, data):
        x = F.gelu(self.input_layer(data.x))

        for conv, norm in zip(self.convs, self.norms):
            h = conv(x, data.edge_index, data.edge_weight)
            h = norm(h)
            h = F.gelu(h)
            h = F.dropout(h, p=self.dropout, training=self.training)
            x = x + h

        logits = self.output_layer(x)
        return torch.sigmoid(logits.squeeze(-1))


def maxcut_loss(probs, data):
    src, dst = data.edge_index
    weights = data.edge_weight

    p_i = probs[src]
    p_j = probs[dst]

    cut_probability = p_i + p_j - 2 * p_i * p_j
    expected_cut = weights * cut_probability

    batch = data.batch
    if batch is None:
        batch = torch.zeros(data.num_nodes, dtype=torch.long, device=probs.device)

    num_graphs = int(batch.max().item()) + 1
    edge_batch = batch[src]

    graph_cut = scatter_sum(expected_cut, edge_batch, dim_size=num_graphs)
    graph_weight = scatter_sum(weights, edge_batch, dim_size=num_graphs)

    valid = graph_weight > 0
    if not valid.any():
        return probs.sum() * 0.0

    return -(graph_cut[valid] / graph_weight[valid]).mean()


class GNNSolver:
    """
    Inference wrapper for a trained MaxCutGNN.
    """
    def __init__(self, model, device="cpu"):

        self.device = torch.device(device)

        self.model = model.to(self.device)
        self.model.eval()

    def gnn_expected_cut(self, graph, probs):
        node_map = {node: i for i, node in enumerate(graph.nodes())}

        expected_cut = 0.0

        for u, v, attr in graph.edges(data=True):
            p_i = probs[node_map[u]]
            p_j = probs[node_map[v]]

            w = float(attr.get("weight", 1.0))

            expected_cut += w * (p_i + p_j - 2 * p_i * p_j)

        return expected_cut

    @torch.no_grad()
    def solve(self, graph, n_restarts=1, seed=42):
        best_cut = -np.inf
        best_assignment = None
        best_probs = None

        nodes = list(graph.nodes())
        node_map = {node:i for i, node in enumerate(nodes)}

        rng = np.random.default_rng(seed)

        history = []

        for restart in range(n_restarts):
            data = graph_to_data(graph, seed=int(rng.integers(0, 2**31))).to(self.device)

            probs = self.model(data).cpu().numpy()
            assignment = (probs >= 0.5).astype(int)
            cut = sum(
                attributes.get("weight", 1.0) for u,v,attributes in graph.edges(data=True)
                if assignment[node_map[u]] != assignment[node_map[v]]
                )

            history.append(cut)

            if cut > best_cut:
                best_cut = cut
                best_assignment = assignment.copy()
                best_probs = probs.copy()

        total_weight = sum(attributes.get("weight", 1.0) for _, _, attributes in graph.edges(data=True))
        expected_cut = self.gnn_expected_cut(graph, best_probs)

        return {
            "assignment": best_assignment,
            "node_assignment": dict(
                zip(nodes, best_assignment)
            ),
            "probabilities": best_probs,
            "cut_value": best_cut,
            "interference": total_weight - best_cut,
            "expected_cut": expected_cut,
            "history": history
        }






