"""Qubit flows: a causal flow and its pattern, a g-flow, a Pauli flow, the way back, and g-flow against CV flow."""

import itertools

import numpy as np

from qassian import backends
from qassian.core import gf2
from qassian.mbqc import (
    Graph,
    OpenGraph,
    QubitFlow,
    find_cv_flow,
    find_qubit_flow,
    flow_of_pattern,
    graphs,
    qubit_causal_flow,
)
from qassian.mbqc.qubit_patterns import to_program


def same_on_every_branch(pattern):
    """Whether every outcome gives the same output state, up to a global phase."""
    program, labels = to_program(pattern), [f"m{j}" for j in pattern.measured]
    states = [
        backends.run(program, outcomes=dict(zip(labels, bits))).state
        for bits in itertools.product((0, 1), repeat=len(labels))
    ]
    return all(s.isclose(states[0]) for s in states)


# the line 0-1-2: K_1 = X1 Z0 Z2 corrects node 0, K_2 = X2 Z1 corrects node 1
line = find_qubit_flow(OpenGraph(graphs.line(3), inputs=[0], outputs=[2]))
assert line.is_causal and line.corrections == {0: {1}, 1: {2}}
assert (line.x_corrections(0), line.z_corrections(0)) == ({1}, {2})
pattern = line.to_pattern({0: ("XY", 0.7), 1: ("XY", -0.4)})
assert str(pattern) == "N1 N2 E0,1 E1,2 M0(XY, 0.7) X1{0} Z2{0} M1(XY, -0.4) X2{1}"
assert same_on_every_branch(pattern)
assert flow_of_pattern(pattern) == line

# Fig. 2 of Browne et al.: no causal flow; their g-flow takes three rounds, the search finds one round
og = OpenGraph(Graph.from_edges(6, [(0, 3), (0, 5), (1, 3), (1, 4), (1, 5), (2, 4), (2, 5)]), [0, 1, 2], [3, 4, 5])
assert qubit_causal_flow(og) is None
published, found = QubitFlow(og, {0: {3}, 1: {4}, 2: {3, 5}}), find_qubit_flow(og)
assert (published.depth, found.depth) == (3, 1)
assert same_on_every_branch(found.to_pattern({0: ("XY", 0.3), 1: ("XY", -1.2), 2: ("XY", 0.8)}))

# the CNOT graph: two rounds for any angles, one when nodes 1 and 2 are measured along X
cnot = OpenGraph(Graph.from_edges(4, [(0, 2), (1, 2), (2, 3)]), inputs=[0, 1], outputs=[0, 3])
assert find_qubit_flow(cnot).depth == 2
pauli = find_qubit_flow(cnot, {1: "X", 2: "X"})
assert pauli.depth == 1 and pauli.corrections == {1: {2}, 2: {3}}
assert same_on_every_branch(pauli.to_pattern())

# one system over GF(2) and over the reals: the hexagon is singular modulo 2 only
hexagon = OpenGraph(graphs.ring(6), inputs=[], outputs=[1, 3, 5])
A = hexagon.graph.adjacency.real[np.ix_([0, 2, 4], [1, 3, 5])]
assert abs(abs(np.linalg.det(A)) - 2) < 1e-12 and gf2.rank(A) == 2
assert find_cv_flow(hexagon) is not None and find_qubit_flow(hexagon) is None
