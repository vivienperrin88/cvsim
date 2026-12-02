"""Qubits: plane bases, the Clifford table, one-bit teleportation with feed-forward, and a noisy measurement."""

import math

import numpy as np

from qassian import backends, ir
from qassian.ir import op, ref
from qassian.qubit import StateVector, clifford, gates

# the state of outcome 0 in plane YZ at angle a has Bloch vector (0, sin a, cos a)
a = 0.8
v0, v1 = gates.measurement_basis("YZ", a)
bloch = [StateVector(v0).expectation(p, [0]) for p in (gates.X, gates.Y, gates.Z)]
assert np.allclose(bloch, [0.0, math.sin(a), math.cos(a)], rtol=0, atol=1e-12)
assert abs(np.vdot(v0, v1)) < 1e-12

# Clifford 6 is H; H S H is Clifford MULTIPLY[6][MULTIPLY[4][6]] and maps Z to -Y
k = clifford.MULTIPLY[6][clifford.MULTIPLY[4][6]]
assert clifford.NAMES[6] == "H" and k == clifford.index_of(gates.H @ gates.S @ gates.H)
assert clifford.PAULI_IMAGE[k]["Z"] == (-1, "Y")

# one-bit teleportation corrected by the conditional Pauli X^m: qubit 1 ends in H psi exactly on both branches
psi = StateVector.zero(1).apply(gates.ry(0.7), [0])
program = ir.Program(
    2,
    [
        op("qRY", 0, theta=0.7),
        op("qPlus", 1),
        op("qCZ", (0, 1)),
        op("qMeasure", 0, plane="XY", angle=0.0, label="m"),
        op("qX", 1, power=ref("m")),
    ],
)
for m in (0, 1):
    result = backends.run(program, outcomes={"m": m})
    assert result.backend == "statevector" and abs(result.outcome("m").density - 0.5) < 1e-12
    assert np.allclose(result.state.vector, psi.apply(gates.H, [0]).vector, rtol=0, atol=1e-12)

# |+> dephased with p = 0.1 and measured along X: outcome 0 with probability 1 - p
noisy = ir.Program(1, [op("qPlus", 0), op("qDephasing", 0, p=0.1), op("qMeasure", 0, label="x")])
result = backends.run(noisy, outcomes={"x": 0})
assert result.backend == "density_matrix" and abs(result.outcome("x").density - 0.9) < 1e-12
