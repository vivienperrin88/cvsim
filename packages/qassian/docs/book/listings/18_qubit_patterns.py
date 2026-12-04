"""Qubit patterns: the wire, a chain in standard form with its signals shifted, and the CNOT on every branch."""

import itertools

import numpy as np

from qassian import backends
from qassian.errors import InputError
from qassian.ir import op
from qassian.mbqc.qubit_patterns import C, E, M, N, QubitPattern, X, Z, to_program
from qassian.qubit import StateVector, gates

# the wire: X^m0 J(theta) psi on node 1, corrected by X(1, {0}); J(theta) = H RZ(-theta)
theta = 0.4
wire = QubitPattern([N(1), E(0, 1), M(0, "XY", theta), X(1, {0})], inputs=[0])
program = to_program(wire, [op("qZero", 0), op("qRY", 0, theta=0.9)])
psi = StateVector.zero(1).apply(gates.ry(0.9), [0])
for m in (0, 1):
    result = backends.run(program, outcomes={"m0": m})
    assert abs(result.outcome("m0").density - 0.5) < 1e-12
    assert result.state.isclose(psi.apply(gates.H @ gates.rz(-theta), [0]))

# three wires corrected at once; the standard form moves the corrections into domains
commands = []
for k, t in enumerate((0.3, -1.1, 2.0)):
    commands += [N(k + 1), E(k, k + 1), M(k, "XY", t), X(k + 1, {k})]
std = QubitPattern(commands, inputs=[0]).standardize()
assert str(std) == "N1 N2 N3 E0,1 E1,2 E2,3 M0(XY, 0.3) M1(XY, -1.1)[s={0}] M2(XY, 2)[s={1}][t={0}] Z3{1} X3{2}"

# signal shifting: the t domain of M2 (XY plane) only flips m2; old m2 = new m2 + m0 (mod 2)
shifted, signals = std.shift_signals()
assert signals == {2: frozenset({0})}
assert str(shifted).endswith("M2(XY, 2)[s={1}] Z3{1} X3{0,2}")

# the CNOT of the measurement calculus: control 0, target 1 -> 3, every branch
cnot = QubitPattern([N(2), N(3), E(0, 2), E(1, 2), E(2, 3), M(1), M(2), X(3, {2}), Z(3, {1}), Z(0, {1})], [0, 1])
inputs = [op("qZero", 0), op("qZero", 1), op("qRY", 0, theta=0.9), op("qRY", 1, theta=-0.4)]
phi = StateVector.zero(2).apply(gates.ry(0.9), [0]).apply(gates.ry(-0.4), [1])
for bits in itertools.product((0, 1), repeat=2):
    result = backends.run(to_program(cnot, inputs), outcomes={"m1": bits[0], "m2": bits[1]})
    assert abs(np.exp(result.log_density) - 0.25) < 1e-12
    assert result.state.isclose(phi.apply(gates.CX, [0, 1]))

# a Hadamard before an E has no standard form
try:
    QubitPattern([N(1), C(0, 6), E(0, 1)], inputs=[0]).standardize()
except InputError as err:
    assert "does not keep Z" in str(err)
else:
    raise AssertionError("expected InputError")
