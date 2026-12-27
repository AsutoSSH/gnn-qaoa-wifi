from itertools import product

import numpy as np
from tqdm import tqdm

class ExactMaxCutSolver:

    def __init__(self, graph):
        self.graph = graph
        self.nodes = list(graph.nodes())
        self.node_to_index = {node: i for i, node in enumerate(self.nodes)}
        self.total_weight = 0.0
        self.edges = []

        for i, j, data in graph.edges(data=True):
            w = data.get("weight", 1.0)
            self.edges.append((self.node_to_index[i], self.node_to_index[j], w))
            self.total_weight += w

    def objective(self, assignment):
        return sum( w for i, j, w in self.edges if assignment[i] != assignment[j])

    def solve(self):
        n = len(self.nodes)

        if n == 0:
            return {
                "assignment": np.array([], dtype=int),
                "cut_value": 0.0,
                "interference": 0.0,
            }

        best_cut = -np.inf
        best_assignment = None

        # Fix the first bit to zero using
        # global bit-flip symmetry.
        for bits in product([0, 1], repeat=n - 1):
            assignment = np.array((0,) + bits,dtype=int)

            cut = self.objective(assignment)

            if cut > best_cut:
                best_cut = cut
                best_assignment = assignment.copy()

        return {
            "assignment": best_assignment,
            "cut_value": best_cut,
            "interference": self.total_weight - best_cut, 
        }


    

