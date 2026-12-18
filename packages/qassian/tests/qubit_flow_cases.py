"""Open graphs, labels and a brute force shared by the qubit-flow tests (roadmap Q3).

The brute force states the conditions of a Pauli flow with Python sets, node by node, and never uses
the linear systems of the search under test. Not a test module: it holds no test.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Collection

import numpy as np

from qassian.mbqc import Graph, OpenGraph, QubitPattern, find_qubit_flow
from qassian.mbqc.qubit_patterns import E, M, N, X

PLANES = ("XY", "YZ", "XZ")
#: For each label, the measurements (plane, angle) that have it as a Pauli axis.
ON_AXIS = {
    "X": (("XY", 0.0), ("XY", math.pi), ("XZ", math.pi / 2)),
    "Y": (("XY", math.pi / 2), ("YZ", -math.pi / 2)),
    "Z": (("YZ", 0.0), ("XZ", math.pi)),
}


def g_flow_without_cv_flow() -> OpenGraph:
    """Seven nodes, no input, outputs 1, 2, 3: a g-flow of two layers and no CV flow.

    On the outputs, the rows of the measured nodes 0, 4, 5, 6 are (1,0,1), (0,1,1), (1,1,0), (0,0,1), and
    ``row_0 + row_4 − row_5 = 2 row_6``. Over the reals all four rows enter this relation, so no node can
    be measured last; over GF(2) row 6 drops out of it, and node 6 can.
    """
    edges = [(0, 1), (0, 3), (1, 5), (2, 4), (2, 5), (3, 4), (3, 6), (4, 6)]
    return OpenGraph(Graph.from_edges(7, edges), inputs=[], outputs=[1, 2, 3])


def line_without_its_z_correction() -> QubitPattern:
    """The line 0-1-2 from input 0, node 1 corrected by node 0 and output 2 by node 1, without the ``Z_2`` that the
    outcome of node 0 also asks for."""
    commands = [N(1), N(2), E(0, 1), E(1, 2), M(0, "XY", 0.4), X(1, frozenset({0}))]
    return QubitPattern([*commands, M(1, "XY", -0.9), X(2, frozenset({1}))], [0])


def random_labels(rng: np.random.Generator, og: OpenGraph, choices: Collection[str]) -> dict[int, str]:
    """A label drawn from ``choices`` for every measured node."""
    return {u: str(rng.choice(list(choices))) for u in og.measured}


def random_measurements(rng: np.random.Generator, labels: dict[int, str]) -> dict[int, tuple[str, float]]:
    """A measurement for every label: a random angle in a plane, or one of the measurements along an axis."""
    return {
        u: ON_AXIS[label][rng.integers(len(ON_AXIS[label]))]
        if label in ON_AXIS
        else (label, float(rng.uniform(-math.pi, math.pi)))
        for u, label in labels.items()
    }


def neighbourhoods(og: OpenGraph) -> dict[int, set[int]]:
    """``{node: its neighbours}``."""
    adjacent: dict[int, set[int]] = {n: set() for n in og.nodes}
    for a, b, _ in og.graph.edges:
        adjacent[og.nodes[a]].add(og.nodes[b])
        adjacent[og.nodes[b]].add(og.nodes[a])
    return adjacent


def brute_force(og: OpenGraph, labels: dict[int, str]) -> bool:
    """Whether some total order of the measured nodes and some correction sets satisfy Simmons (2021), Def. 4.1."""
    adjacent = neighbourhoods(og)
    subsets = [set(c) for size in range(1, len(og.prepared) + 1) for c in itertools.combinations(og.prepared, size)]
    odd_sets = [{v for v in og.nodes if len(adjacent[v] & p) % 2} for p in subsets]

    def corrects(u: int, p: set[int], odd: set[int], earlier: Collection[int]) -> bool:
        own = {
            "XY": u not in p and u in odd,
            "XZ": u in p and u in odd,
            "YZ": u in p and u not in odd,
            "X": u in odd,
            "Y": (u in p) != (u in odd),
            "Z": u in p,
        }
        if not own[labels[u]]:
            return False
        for v in earlier:
            if v in p and labels[v] not in ("X", "Y"):
                return False
            if v in odd and labels[v] not in ("Y", "Z"):
                return False
            if labels[v] == "Y" and (v in p) != (v in odd):
                return False
        return True

    return any(
        all(
            any(corrects(u, p, odd, order[:k]) for p, odd in zip(subsets, odd_sets, strict=True))
            for k, u in enumerate(order)
        )
        for order in itertools.permutations(og.measured)
    )


def circuit_pattern(rng: np.random.Generator, wires: int, length: int, gadgets: int) -> QubitPattern:
    """A pattern shaped like a circuit, with a flow by construction and half of its angles Paulis.

    ``wires`` chains of ``length`` nodes run from an input to an output (the first wire starts in ``|+⟩``
    instead), with edges between wires at equal steps, and ``gadgets`` nodes measured in ``YZ``, each joined to
    one or two nodes of one step: such a node corrects itself (``p(u) = {u}``), after the nodes of the step before
    and before the nodes it is joined to.
    """

    def node(w: int, t: int) -> int:
        return w + wires * t

    edges = [(node(w, t), node(w, t + 1)) for w in range(wires) for t in range(length - 1)]
    for t in range(length):
        edges += [(node(a, t), node(b, t)) for a in range(wires) for b in range(a) if rng.random() < 0.5]
    chain_nodes = wires * length
    for g in range(chain_nodes, chain_nodes + gadgets):
        t, joined = int(rng.integers(length)), int(rng.integers(1, min(wires, 2) + 1))
        edges += [(node(int(w), t), g) for w in rng.choice(wires, joined, replace=False)]
    outputs = [node(w, length - 1) for w in range(wires)]
    og = OpenGraph(Graph.from_edges(chain_nodes + gadgets, edges), range(1, wires), outputs)
    labels = {u: "XY" if u < chain_nodes else "YZ" for u in og.measured}
    flow = find_qubit_flow(og, labels)
    assert flow is not None
    quarters = {u: float(rng.integers(4)) * math.pi / 2 for u in labels}
    return flow.to_pattern(
        {u: (p, quarters[u] if rng.random() < 0.5 else float(rng.uniform(0.1, 1.4))) for u, p in labels.items()}
    )
