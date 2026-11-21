"""Graph states: a square cluster, its nullifiers, its complex graph, a measurement and a witness."""

import math

import numpy as np

from qassian.gaussian import measure
from qassian.mbqc import graph_rules, graph_states, graphs, witnesses

A = graphs.grid(2, 2)  # a 2 x 2 square: 4 nodes, 4 edges
r = 1.0
state = graph_states.canonical_graph_state(A, r)  # S(r, pi) on each node, then CZ(A)

# nullifiers p - A q: uncorrelated, variance e^{-2r}/2 each
C = graph_states.nullifier_covariance(state, A)
assert np.allclose(C, math.exp(-2 * r) / 2 * np.eye(4), rtol=0, atol=1e-13)

# the complex graph: Z = A + i e^{-2r} I
Z = graph_states.gaussian_graph(state)
expected = A.adjacency + 1j * math.exp(-2 * r) * np.eye(4)
assert np.allclose(Z.adjacency, expected, rtol=0, atol=1e-12)

# measuring p on node 0 links its neighbours 1 and 2 (Schur complement), for any outcome
after = graph_rules.homodyne(Z, 0, math.pi / 2)
conditional = measure.homodyne(state, 0, math.pi / 2, outcome=-0.6).state
Z_conditional = graph_states.gaussian_graph(conditional).adjacency
assert np.allclose(Z_conditional, after.adjacency, rtol=0, atol=1e-11)

# every cut is crossed by neighbours whose nullifiers sum to e^{-2r} < 2: fully inseparable
assert witnesses.fully_inseparable(state, A)
