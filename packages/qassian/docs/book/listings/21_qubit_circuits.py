"""Qubit circuits: one pattern for every angle, the circuit of its flow, and the OpenQASM text."""

import itertools
import math

import numpy as np

from qassian import backends
from qassian.ir import Affine, Parameter, op
from qassian.mbqc import QubitCircuit, circuit_of_flow, flow_of_pattern, to_qasm3, transpile_qubits
from qassian.mbqc.qubit_patterns import to_program

# the phase of CCZ: 4abc from parities, the angles of the seven rotations of a CCX
for a, b, c in itertools.product((0, 1), repeat=3):
    assert 4 * a * b * c == a + b + c - (a ^ b) - (b ^ c) - (a ^ c) + (a ^ b ^ c)

# nodes measured by one gate
for gate, nodes in (("qH", 1), ("qRZ", 2), ("qRX", 2), ("qRY", 4), ("qCZ", 0), ("qCX", 2), ("qRZZ", 4), ("qCCX", 14)):
    qubits = range({"qCZ": 2, "qCX": 2, "qRZZ": 2, "qCCX": 3}.get(gate, 1))
    angle = {"theta": 0.7} if gate.startswith("qR") else {}
    single = QubitCircuit(3, [op(gate, tuple(qubits), **angle)])
    assert len(transpile_qubits(single).pattern.measured) == nodes

# RZ waits behind the CZ and merges with the next one
merged = QubitCircuit(2, [op("qRZ", 0, theta=0.3), op("qCZ", (0, 1)), op("qRZ", 0, theta=0.5)])
assert [m[1] for m in transpile_qubits(merged).pattern.measurements.values()] == [-0.8, 0.0]

# expressions of free parameters are kept in simplest form
t, u = Parameter("t"), Parameter("u")
assert isinstance(2 * t - u + 0.5, Affine) and (t + u) - u == t and t - t == 0.0

# one pattern, bound twice, against the circuit run gate by gate
circuit = QubitCircuit(3, [op("qRX", 0, theta=t), op("qCCX", (0, 1, 2)), op("qRZZ", (1, 2), theta=2 * t - math.pi / 4)])
pattern, outputs = transpile_qubits(circuit)
assert pattern.parameters == {"t"}
inputs = [op("qPlanar", k, plane="XZ", angle=0.4 + k) for k in range(3)]
order = [sorted(outputs).index(node) for node in outputs]
rng = np.random.default_rng(21)
for value in (0.3, -1.1):
    state = backends.run(to_program(pattern.bind(t=value), inputs), "statevector", rng=rng).state.vector
    expected = backends.run(circuit.bind(t=value).to_program(inputs), "statevector").state.vector
    found = state.reshape(2, 2, 2).transpose(order).reshape(-1)
    assert abs(abs(np.vdot(found, expected)) - 1) < 1e-12

# back from the flow: RZ, H and CZ only, the same matrix up to a phase
back = circuit_of_flow(flow_of_pattern(pattern), pattern.measurements)
assert back.ends == outputs and {g.name for g in back.circuit} == {"qRZ", "qH", "qCZ"}
overlap = np.trace(circuit.bind(t=0.3).unitary().conj().T @ back.circuit.bind(t=0.3).unitary()) / 8
assert abs(abs(overlap) - 1) < 1e-12

# OpenQASM 3; t is a gate there, so the parameter gets another name
text = to_qasm3(QubitCircuit(2, [op("qCX", (0, 1)), op("qRX", 0, theta=-t / 2)]).bind({"t": Parameter("angle_t")}))
assert text.splitlines()[2:] == ["input float[64] angle_t;", "qubit[2] q;", "cx q[0], q[1];", "rx(-0.5*angle_t) q[0];"]
