"""Open graphs shared by the flow tests (``test_flows.py``, ``test_patterns.py``, ``contract/test_contract_flows.py``).

The examples of Booth and Markham, Quantum 7, 1146 (2023), and the seeded random open graphs every
flow test draws from. Not a test module: it holds no test.
"""

from __future__ import annotations

import numpy as np

from qassian.mbqc import Graph, OpenGraph, graphs


def figure_2() -> OpenGraph:
    """Booth and Markham, Fig. 2: inputs a, b, c (0-2), middle d, e, f (3-5), outputs g, h, i (6-8)."""
    a, b, c, d, e, f, g, h, i = range(9)
    edges = [
        (a, d, 3), (a, e, 1), (b, e, 1), (b, f, 1), (c, d, 6), (c, f, 4),
        (d, g, 3), (d, h, 1), (e, g, 2), (e, i, 4), (f, h, 1), (f, i, 1),
    ]  # fmt: skip
    return OpenGraph(Graph.from_edges(9, edges), inputs=[a, b, c], outputs=[g, h, i])


def proposition_25() -> OpenGraph:
    """Booth and Markham, Prop. 25: the cube without one vertex; measured 0-3 (0 the centre), outputs 4-6.

    The adjacency is read from the correction matrices printed in the proof (rows: centre, then the
    three outer measured nodes; columns: the three outputs).
    """
    edges = [(0, 4), (0, 5), (0, 6), (1, 4), (1, 5), (2, 4), (2, 6), (3, 5), (3, 6)]
    return OpenGraph(Graph.from_edges(7, edges), inputs=[], outputs=[4, 5, 6])


def proposition_26() -> OpenGraph:
    """Booth and Markham, Prop. 26: the hexagon, every other node an output (1, 3, 5), no inputs."""
    return OpenGraph(graphs.ring(6), inputs=[], outputs=[1, 3, 5])


def hexagon_with_inputs() -> OpenGraph:
    """The hexagon of Prop. 26 with its measured nodes as inputs, so that ``|I| = |O|``."""
    return OpenGraph(graphs.ring(6), inputs=[0, 2, 4], outputs=[1, 3, 5])


def random_open_graph(rng: np.random.Generator, n: int, weighted: bool = True, disjoint: bool = False) -> OpenGraph:
    """A random open graph on ``n`` nodes: edge probability ½, weights in ``±[0.5, 2]`` (or 1 when not ``weighted``),
    at least one output, and inputs among all nodes, or among the measured ones if ``disjoint``."""
    edges = []
    for j in range(n):
        for k in range(j + 1, n):
            if rng.random() < 0.5:
                w = float(rng.choice([-1, 1]) * rng.uniform(0.5, 2)) if weighted else 1.0
                edges.append((j, k, w))
    nodes = rng.permutation(n)
    n_out = int(rng.integers(1, n))
    outputs = sorted(int(v) for v in nodes[:n_out])
    pool = [int(v) for v in nodes[n_out:]] if disjoint else list(range(n))
    size = int(rng.integers(0, min(n_out, len(pool)) + 1))
    inputs = sorted(int(v) for v in rng.choice(pool, size=size, replace=False))
    return OpenGraph(Graph.from_edges(n, edges), inputs=inputs, outputs=outputs)
