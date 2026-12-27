# Learning-Guided Quantum Optimization for Wireless Channel Assignment

This README describes the problem formulation, implementation methods, benchmark protocol, results, and interpretation. For a map of the repository's source files, notebooks, datasets, and generated artifacts, see [project_structure.md](project_structure.md).

This project investigates whether graph neural network (GNN) warm-starts improve shallow quantum approximate optimization algorithms (QAOA) for interference-aware wireless channel assignment. The project formulates two-channel allocation as weighted Max-Cut and evaluates learned, classical sampling, quantum, and hybrid solvers against exact enumeration.

This study asks whether GNN warm-starting improves shallow QAOA’s expected solution quality over standard QAOA, and whether variational refinement adds value over classical sampling from the same GNN probabilities. These comparisons do not establish quantum advantage.

## Problem formulation

A network instance has $n$ transmitters. Transmitter $i$ is represented by a node with position $\mathbf r_i$ and transmit power $P_i$. Its Euclidean distance from transmitter $j$ is

$$
d_{ij}=\lVert \mathbf r_i-\mathbf r_j\rVert_2.
$$

The instance is converted into an undirected weighted graph $G=(V,E)$: $V=\lbrace1,\ldots,n\rbrace$ contains every transmitter, while an edge joins each pair within interference radius $R$,

$$
E=\lbrace(i,j):i<j,\ d_{ij}\le R\rbrace.
$$

Each edge weight is a symmetric proxy for the interference between its transmitters:

$$
w_{ij}=\frac{\sqrt{P_i P_j}}{(d_{ij}+\epsilon_{\mathrm{env}})^\alpha}.
$$

Here $\alpha$ is the path-loss exponent and $\epsilon_{\mathrm{env}}$ is additive distance regularization (set to $1$ in the project configuration). The weight increases with transmitter power and decreases with separation.

An assignment $x\in\lbrace0,1\rbrace^n$ gives each transmitter one of two channels. An edge is in the cut when its endpoints use different channels, so the weighted cut value is

$$
C(x)=\sum_{(i,j)\in E}w_{ij}\mathbb{1}[x_i\ne x_j].
$$

The remaining same-channel interference proxy is

$$
I(x)=\sum_{(i,j)\in E}w_{ij}\mathbb{1}[x_i=x_j]
=W-C(x),
\qquad
W=\sum_{(i,j)\in E}w_{ij}.
$$

Because $W$ is fixed for a graph, maximizing $C(x)$ is equivalent to minimizing $I(x)$. This is a simplified, additive pairwise model: it treats different-channel edges as fully separated and does not calculate SINR, throughput, or channel overlap. The distance regularization $\epsilon_{\mathrm{env}}$ is distinct from the warm-start probability-clipping parameter introduced below.

## Methods

| Method | Description |
| --- | --- |
| Exact Max-Cut | Exhaustive enumeration, exploiting global bit-flip symmetry; used to establish the optimal cut. |
| GNN | Unsupervised weighted message-passing network trained to maximize the expected weighted cut; probabilities are thresholded into binary assignments. |
| P0 | Classical Bernoulli sampling of clipped GNN probabilities, equivalent to measuring the warm-start product state without variational layers. |
| QAOA | Standard uniform initial state, weighted Ising cost Hamiltonian and Pauli-X mixer, optimized using COBYLA. |
| WS-QAOA | GNN-informed initial state and compatible warm-start mixer, followed by the same number of variational cost and mixer layers. |

The GNN is trained across problem instances, rather than being retrained for each test graph. Its probabilistic objective is

$$
\mathcal{L}=-\frac{\sum_{(i,j)\in E}w_{ij}(p_i+p_j-2p_ip_j)}{\sum_{(i,j)\in E}w_{ij}}.
$$

For warm-start QAOA, the GNN probabilities are clipped to $[\epsilon_{\mathrm{ws}},1-\epsilon_{\mathrm{ws}}]$ and mapped into rotation angles $\theta_i=2\arcsin\sqrt{\tilde p_i}$. The cost Hamiltonian and compatible mixer are

$$
H_C=-\frac12\sum_{(i,j)\in E}w_{ij}(I-Z_iZ_j),
\qquad H_M^{\mathrm{WS}}=-\sum_i(\sin\theta_i X_i+\cos\theta_i Z_i).
$$

Clipping keeps probabilities away from deterministic endpoints so every node retains a nonzero $X$ component in the warm-start mixer:

$$
\sin\theta_i=2\sqrt{\tilde p_i(1-\tilde p_i)}.
$$

At $\tilde p_i=0$ or $1$, this component vanishes and the mixer cannot flip that node, limiting exploration of alternative assignments. Clipping therefore trades some of the GNN initialization's expected cut for the ability to explore; in the benchmark, $\epsilon_{\mathrm{ws}}=0.005$.

Only the $2p$ variational angles are optimized. The GNN-derived rotation angles are fixed during optimization.

### Workflow

```mermaid
flowchart TD
    A[Reproducible weighted wireless graph] --> B[Exact optimum]
    A --> C[GNN inference]
    A --> D[Standard QAOA]
    C --> E[Clip probabilities]
    E --> F[P0 classical sampling]
    E --> G[Warm-start QAOA]
    B --> H[Unified benchmark CSV]
    C --> H
    D --> H
    F --> H
    G --> H
```

<img src="plots/network_assignments.png" alt="Example wireless graph with its maximum-cut channel assignment" width="700">

## Benchmark protocol

The results below are from the completed unified benchmark, `results/master_benchmark_test.csv` (1,000 graph instances, 73 columns). All methods use the same graph instances and exact reference cuts. GNN inference is performed once per graph, and the identical GNN probabilities are used by P0 and WS-QAOA.

| Setting | Value |
| --- | --- |
| Test graphs | 1,000 |
| Transmitters | 6–15 |
| Area | 100 × 100 |
| Interference radii | 25, 30, 35, 40, 45, 50, 55, 60 |
| Path-loss exponent | 2 |
| QAOA depth | 1 |
| COBYLA evaluation cap per restart | 200 |
| Quantum optimizer restarts | 1 |
| GNN inference restarts | 1 |
| Final samples / shots (P0, QAOA, WS-QAOA) | 100 |
| Warm-start clipping epsilon | 0.005 |
| Execution | CPU, ideal statevector simulation |
| Exact reference | Loaded from the master dataset; not recomputed during this run |

The GNN training range was reported as 10–25 nodes; independent training/test graph splits should be preserved and verified. Test graph sizes 6–9 are outside that training size range.

### Metrics

- **Final/best approximation ratio (AR):** returned cut divided by the exact optimum. GNN uses threshold rounding, whereas P0 and both quantum solvers return the best of 100 samples.
- **Expected AR:** expected cut under the solver's probability distribution divided by the optimum; computed analytically for the independent GNN distributions and from the ideal quantum state for QAOA.
- **Optimal solution rate:** fraction with final AR within $10^{-8}$ of one.
- **Runtime:** recorded wall-clock solver time; P0 and WS-QAOA totals include GNN inference. GNN training and precomputed exact-reference generation are excluded.
- **Optimality gap closed:** $(C_{\mathrm{WS}}-C_{\mathrm{GNN}})/(C^*-C_{\mathrm{GNN}})$, reported only for initially suboptimal GNN solutions.

The final/best metric compares complete solver pipelines, not equal computational budgets. P0, QAOA and WS-QAOA do have the same final sampling budget. Quantum objective evaluations use exact statevector expectations; the 100 shots are for final readout, not the full optimization measurement cost.

## Results

### Overall performance

| Metric | GNN | P0 | QAOA | WS-QAOA |
| --- | ---: | ---: | ---: | ---: |
| Mean final/best AR (%) | 97.105 | 97.592 | **98.739** | 97.599 |
| Mean expected AR (%) | **97.057** | 96.345 | 77.356 | 96.814 |
| Final/best AR std. dev. (pp) | 3.578 | 2.936 | **2.470** | 3.028 |
| Worst final/best AR (%) | 73.744 | 83.425 | **84.289** | 78.908 |
| Optimal solution rate (%) | 34.4 | 36.5 | **61.6** | 36.5 |
| Mean total runtime (s) | **0.002896** | 0.003257 | 0.908520 | 1.006732 |
| Optimizer convergence (%) | — | — | 95.9 | 90.1 |

<img src="plots/aggregate_performance.png" alt="Overall best-sampled and expected approximation ratios by solver" width="700">

*Mean approximation ratios across the $`N=1000`$ test graphs, where $`C_i^*`$ is the exact optimal cut for graph $`i`$:*

```math
\overline{\mathrm{AR}}^{\mathrm{best}}_m
=\frac{1}{N}\sum_{i=1}^{N}\frac{C_{i,m}^{\mathrm{best}}}{C_i^*},
\qquad
\overline{\mathrm{AR}}^{\mathrm{expected}}_m
=\frac{1}{N}\sum_{i=1}^{N}\frac{\mathbb{E}[C_{i,m}]}{C_i^*}.
```

*Here $`C_{i,m}^{\mathrm{best}}`$ is the returned cut (threshold-rounded for GNN and best-of-100 samples for P0, QAOA, and WS-QAOA). For GNN and P0's independent Bernoulli assignments, with node probabilities $`p_{u,m}`$:*

$$
\mathbb{E}[C_{i,m}]
=\sum_{(u,v)\in E_i}w_{uv}
\left(p_{u,m}+p_{v,m}-2p_{u,m}p_{v,m}\right).
$$

*For QAOA and WS-QAOA, where $`|\psi_{i,m}\rangle`$ is the optimized state and $`Z_u`$ is the Pauli-$`Z`$ operator on node $`u`$:*

$$
\mathbb{E}[C_{i,m}]
=\langle\psi_{i,m}|\hat C_i|\psi_{i,m}\rangle
=\frac12\sum_{(u,v)\in E_i}w_{uv}
\left(1-\langle Z_uZ_v\rangle_{\psi_{i,m}}\right).
$$

*P0 uses clipped GNN probabilities; GNN uses its raw probabilities. The panels use different x-axis ranges for readability.*

### Scaling with graph size

Mean final/best AR (%):

| Nodes | Graphs | GNN | P0 | QAOA | WS-QAOA |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 6 | 90 | 98.780 | 98.928 | 99.815 | 98.823 |
| 7 | 104 | 98.076 | 98.410 | 99.654 | 98.346 |
| 8 | 98 | 97.578 | 98.116 | 99.558 | 97.963 |
| 9 | 107 | 97.434 | 97.875 | 98.995 | 97.735 |
| 10 | 115 | 97.516 | 97.945 | 99.118 | 97.979 |
| 11 | 90 | 96.785 | 97.592 | 98.771 | 97.609 |
| 12 | 88 | 96.314 | 96.509 | 98.413 | 96.767 |
| 13 | 108 | 96.614 | 97.235 | 98.322 | 97.279 |
| 14 | 106 | 96.486 | 97.179 | 97.584 | 97.201 |
| 15 | 94 | 95.362 | 95.994 | 97.137 | 96.185 |

Standard QAOA achieves the highest mean best-sampled AR at every tested graph size. Its advantage narrows at the larger sizes in this dataset. WS-QAOA maintains much higher expected AR than standard QAOA across the tested range. Since graph size also affects density in the fixed-area network, these trends should not be interpreted as pure size scaling.

<img src="plots/best_ar_vs_nodes.png" alt="Mean best approximation ratio versus node count" width="700">

*Lines and markers show the mean best AR for each solver. The y-axis is limited to 90–102% for readability.*

<img src="plots/expected_ar_vs_nodes.png" alt="Mean expected approximation ratio versus node count" width="700">

*Lines and markers show the mean expected AR for each solver. The y-axis is limited to 70–100% for readability.*

<!-- INSERT: ![Runtime scaling](plots/runtime_vs_nodes.png) -->

### Does quantum refinement improve the learned solution?

Paired comparisons use an AR tolerance of $10^{-8}$.

| Comparison | Wins | Ties | Losses | Mean AR change (pp) |
| --- | ---: | ---: | ---: | ---: |
| P0 vs GNN | 168 | 832 | 0 | +0.4870 |
| WS-QAOA vs GNN | 185 | 815 | 0 | +0.4943 |
| WS-QAOA vs P0 | 71 | 874 | 55 | +0.0073 |
| WS-QAOA vs QAOA | 187 | 322 | 491 | -1.1396 |

Of the 656 graphs with a suboptimal initial GNN solution, WS-QAOA improved 185 (28.2%). Its mean fraction of the remaining optimality gap closed was 12.27% across those 656 graphs. However, P0 also closed 11.21% on average. Both methods returned optimal assignments in 365 cases overall.

The paired WS-QAOA minus P0 difference in mean best AR is only +0.0073 percentage points. An approximate 95% paired normal confidence interval is [-0.062, +0.077] percentage points, treating graphs as independent observations. This does not establish a reliable best-cut advantage from the variational quantum layers at the tested configuration.

*A win means WS-QAOA has higher best AR than P0 by more than $`10^{-8}`$; ties are within that tolerance. The histogram includes every graph (including ties), shows WS-QAOA minus P0 best AR in percentage points on a logarithmic count scale, and marks zero and the mean difference.*

### Expected solution quality and probability clipping

| Quantity | Definition | Value |
| --- | --- | ---: |
| Raw GNN expected AR | Mean expected AR before clipping | 97.057% |
| Clipped P0 expected AR | Mean expected AR after clipping | 96.345% |
| Optimized WS-QAOA expected AR | Mean expected AR after warm-start optimization | 96.814% |
| Standard QAOA expected AR | Mean expected AR with a uniform initial state | 77.356% |
| Regularization loss from clipping | $`\overline{\mathrm{AR}}_{\mathrm{GNN}}-\overline{\mathrm{AR}}_{\mathrm{P0}}`$ | 0.7112 pp |
| Expected-AR gain from WS-QAOA | $`\overline{\mathrm{AR}}_{\mathrm{WS}}-\overline{\mathrm{AR}}_{\mathrm{P0}}`$ | 0.4687 pp |
| Fraction of clipping loss recovered | $`\dfrac{\overline{\mathrm{AR}}_{\mathrm{WS}}-\overline{\mathrm{AR}}_{\mathrm{P0}}}{\overline{\mathrm{AR}}_{\mathrm{GNN}}-\overline{\mathrm{AR}}_{\mathrm{P0}}}`$ | 65.9% |

The table below compares expected AR on each graph; positive mean change means the first method in the comparison is higher. Paired wins, ties, and losses use the same $10^{-8}$ tolerance as the best-AR comparison above.

| Comparison | Wins | Ties | Losses | Mean expected AR change (pp) |
| --- | ---: | ---: | ---: | ---: |
| P0 vs GNN | 0 | 0 | 1,000 | -0.7112 |
| WS-QAOA vs GNN | 63 | 0 | 937 | -0.2425 |
| WS-QAOA vs P0 | 999 | 1 | 0 | +0.4687 |
| WS-QAOA vs QAOA | 998 | 0 | 2 | +19.4584 |

WS-QAOA recovers 65.9% of the mean expected-AR loss introduced by clipping, but its mean remains 0.2425 percentage points below the raw GNN.

The GNN distribution is highly concentrated: 94.0% of 10,509 node probabilities lie outside the clipping interval [0.005, 0.995]. Consequently, a small epsilon preserves the original solution but restricts exploration. The improvement in expected cut does not imply that quantum evolution finds better best-of-100 assignments than classical sampling.

## Interpretation

The results suggest complementary properties of the solvers:

- **GNN:** offers strong solution quality with millisecond inference.
- **P0:** inexpensive stochastic exploration improves upon deterministic rounding and is competitive with WS-QAOA.
- **QAOA:** obtains the best returned assignments at 100 shots, despite lower mean quality per individual measurement.
- **WS-QAOA:** produces considerably higher-quality individual measurements than standard QAOA, but is approximately 309 times slower than P0 on average in this CPU simulation and shows no established best-cut advantage over it.

A useful research direction is therefore learning-guided quantum optimization under restricted measurement budgets, not a claim of quantum advantage. The present experiment establishes an improvement over uninformed shallow QAOA in expected solution quality, while identifying a limitation of quantum refinement relative to a strong classical control.

## Reproducibility and limitations

- The unified CSV stores graph and solver seeds, dataset/checkpoint hashes, configuration, raw and clipped probabilities, assignments, optimized variational parameters and solver runtimes.
- The graph configurations and stored metrics are internally consistent. All 1,000 run IDs are unique; solver seeds equal graph seeds + 42; clipping and threshold rounding match the stored arrays; AR, residual-interference and comparative-gain arithmetic agree to floating-point precision.
- The weighted edge lists are not included in this CSV. Actual cut values, exact optimality, and graph regeneration cannot be independently verified from the results file alone.
- No graphs have zero optimal cut. Exact runtimes are missing intentionally because exact reference solutions were loaded. Gap-closed values are undefined for 344 initially optimal GNN assignments.
- Current results use one optimizer restart, one final sampling realization per graph, one checkpoint and p=1. Results should not be extrapolated to deeper circuits, other noise models or hardware.
- These are simulated runtimes, not hardware performance estimates. GNN training time and quantum training-shot overhead are not included.
- The benchmark is not evidence of quantum computational advantage.

## References

1. **Jain, N., Coyle, B., Kashefi, E., & Kumar, N. (2022).**
   [Graph neural network initialisation of quantum approximate optimisation](https://doi.org/10.22331/q-2022-11-17-861).
   *Quantum, 6, 861.*

   Primary inspiration for GNN-assisted warm-start QAOA and 
   learning-based initialization for Max-Cut.

2. **Egger, D. J., Mareček, J., & Woerner, S. (2021).**
   [Warm-starting quantum optimization](https://doi.org/10.22331/q-2021-06-17-479).
   *Quantum, 5, 479.*

   Theoretical foundation for warm-start state preparation,
   probability regularization and compatible mixer Hamiltonians.

3. **Schuetz, M. J. A., Brubaker, J. K., & Katzgraber, H. G. (2022).**
   [Combinatorial optimization with physics-inspired graph neural networks](https://doi.org/10.1038/s42256-022-00468-6).
   *Nature Machine Intelligence, 4, 367–377.*

   Foundation for unsupervised GNN-based combinatorial
   optimization using differentiable objective functions.

4. **Farhi, E., Goldstone, J., & Gutmann, S. (2014).**
   [A Quantum Approximate Optimization Algorithm](https://arxiv.org/abs/1411.4028).
   *arXiv:1411.4028.*

   Original formulation of QAOA for combinatorial optimization.

5. **Mahmud, I., & Abdelhadi, A. (2026).**
   [Optimization of Interference-Aware Wireless Mesh Networks Using Quantum Algorithm](https://doi.org/10.1109/QCNC69040.2026.00171).
   *IEEE International Conference on Quantum Communications,
   Networking, and Computing (QCNC), 1006–1013.*

   Application of weighted Max-Cut and QAOA to interference-aware
   wireless channel assignment.

6. **Tate, R., Farhadi, M., Herold, C., Mohler, G., & Gupta, S. (2023).**
   [Bridging Classical and Quantum with SDP Initialized Warm-Starts for QAOA](https://doi.org/10.1145/3549554).
   *ACM Transactions on Quantum Computing, 4(2), Article 9.*

   Investigation of classical initialization techniques for
   improving low-depth QAOA performance.

7. **Goemans, M. X., & Williamson, D. P. (1995).**
   [Improved Approximation Algorithms for Maximum Cut and Satisfiability Problems Using Semidefinite Programming](https://www-math.mit.edu/~goemans/PAPERS/maxcut-jacm.pdf).
   *Journal of the ACM, 42(6), 1115–1145.*

   Foundational classical approximation algorithm for Max-Cut.

