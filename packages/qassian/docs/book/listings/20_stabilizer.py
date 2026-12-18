"""Stabiliser states: local complementation, many qubits, and a pattern without its Pauli measurements."""

import itertools
import math

import numpy as np

from qassian import backends
from qassian.ir import op
from qassian.mbqc import OpenGraph, QubitPattern, find_qubit_flow, graphs, remove_pauli_measurements
from qassian.mbqc.qubit_patterns import E, M, N, Z, to_program
from qassian.qubit import StabilizerState, gates

# the star and the complete graph are one state, up to a Clifford per qubit
star = StabilizerState(4, edges=[(0, 1), (0, 2), (0, 3)])
complete = star.local_complement(0)
assert complete.edges == tuple(itertools.combinations(range(4), 2))
assert complete.isclose(star) and complete.to_state_vector().isclose(star.to_state_vector())

# (|0...0> + |1...1>)/sqrt(2) on 500 qubits: one Z outcome is random, then all the others are certain
ghz = StabilizerState.zero(500).apply(gates.H, [0])
for k in range(499):
    ghz = ghz.apply(gates.CX, [k, k + 1])
assert ghz.expectation(dict.fromkeys(range(500), "X")) == 1 and ghz.expectation({0: "Z"}) == 0
probability, rest = ghz.project(0, [0, 1])
assert probability == 0.5 and rest.project(498, [0, 1])[0] == 1.0

# the triangle: K0 K1 K2 = -X0 X1 X2, so the third X outcome is 1 after two zeros
triangle = StabilizerState(3, edges=[(0, 1), (1, 2), (0, 2)])
assert triangle.expectation({0: "X", 1: "X", 2: "X"}) == -1
pattern = QubitPattern([N(k) for k in range(4)] + [E(0, 1), E(1, 2), E(0, 2), M(0), M(1), M(2), Z(3, {0, 1, 2})])
removal = remove_pauli_measurements(pattern)
assert removal.outcomes == {0: 0, 1: 0, 2: 1} and str(removal.pattern) == "N3 C3(Z)"

# a wire of 12 nodes with two angles that are not Paulis keeps its input, its output and these two nodes
angles = [math.pi / 2 * (k % 4) for k in range(11)]
angles[4], angles[8] = 0.7, -0.4
wire = find_qubit_flow(OpenGraph(graphs.line(12), [0], [11])).to_pattern({k: ("XY", a) for k, a in enumerate(angles)})
removal = remove_pauli_measurements(wire)
assert removal.pattern.nodes == (0, 4, 8, 11)

# every branch gives the gates of the wire, H RZ(-angle) for each node
psi = gates.ry(0.9) @ [1, 0]
for a in angles:
    psi = gates.H @ gates.rz(-a) @ psi
program = to_program(removal.pattern, [op("qZero", 0), op("qRY", 0, theta=0.9)])
for bits in itertools.product((0, 1), repeat=3):
    result = backends.run(program, outcomes=dict(zip(("m0", "m4", "m8"), bits)))
    assert abs(abs(np.vdot(psi, result.state.vector)) - 1) < 1e-12

# space: 12 nodes at once in standard form, 2 once reordered
assert wire.standardize().max_space() == 12 and wire.minimize_space().max_space() == 2
