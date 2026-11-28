"""CV flow: the paper's example, the correction equation by hand, the pattern of a flow and its determinism."""

import numpy as np

from qassian import backends, ir
from qassian.mbqc import Graph, OpenGraph, find_cv_flow, graphs, to_program
from qassian.mbqc.flows import correction_matrix

# Fig. 2 of Booth and Markham (2023): inputs 0-2, middle nodes 3-5, outputs 6-8
edges = [
    (0, 3, 3),
    (0, 4, 1),
    (1, 4, 1),
    (1, 5, 1),
    (2, 3, 6),
    (2, 5, 4),
    (3, 6, 3),
    (3, 7, 1),
    (4, 6, 2),
    (4, 8, 4),
    (5, 7, 1),
    (5, 8, 1),
]
og = OpenGraph(Graph.from_edges(9, edges), inputs=[0, 1, 2], outputs=[6, 7, 8])
flow = find_cv_flow(og)
assert flow.layers == ((6, 7, 8), (3, 4, 5), (0, 1, 2))  # outputs first; layer 2 is measured first

# the equation of node 0 by hand: A[P, C] c = e_0 with the past P = {0, 1, 2}
A, rows, cols = correction_matrix(og, [0, 1, 2])
c = np.array([flow.corrections[0].get(k, 0.0) for k in cols])
assert np.allclose(A @ c, [1, 0, 0], rtol=0, atol=1e-12)
assert np.allclose(c[:3], [2 / 9, 1 / 3, -1 / 3], rtol=0, atol=1e-12)  # the paper's numbers

# the Z correction after M0 on output 7 sums two terms: A_73 c_3 + A_75 c_5 = 2/9 - 1/3
assert abs(flow.z_corrections(0)[7] - (2 / 9 - 1 / 3)) < 1e-12

# the pattern of the flow at r = 5: two very different sets of outcomes give nearly the same output
pattern = flow.to_pattern(5.0)
inputs = [ir.op("Squeezed", n, r=0.3) for n in (0, 1, 2)]
first = backends.run(to_program(pattern, inputs), outcomes={f"m{j}": 0.0 for j in range(6)}).state
second = backends.run(to_program(pattern, inputs), outcomes={f"m{j}": 1.5 * (-1) ** j for j in range(6)}).state
assert np.abs(first.mean - second.mean).max() < 0.005  # measured 9e-4: order e^(-2r)

# the hexagon: no causal flow, but one layer of CV flow with corrections +-1/2
hexagon = find_cv_flow(OpenGraph(graphs.ring(6), inputs=[], outputs=[1, 3, 5]))
assert hexagon.depth == 1 and not hexagon.is_causal
assert np.allclose([hexagon.corrections[0][k] for k in (1, 3, 5)], [0.5, -0.5, 0.5], rtol=0, atol=1e-12)
